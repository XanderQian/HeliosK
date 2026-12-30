//---------------------------------------------------------------------------//
/*!
  \file advection.hpp
  \brief Photon enthalpy transport and radiation force on FEOS leaves.
*/
#ifndef HELIOSK_RADIATION_ADVECTION_HPP
#define HELIOSK_RADIATION_ADVECTION_HPP

#include <limits>
#include <vector>

#include "finite_volume/face_flux.hpp"
#include "radiation/transport.hpp"

namespace heliosk
{
namespace radiation
{
//---------------------------------------------------------------------------//
//! Piecewise constant prolongation is the adjoint of volume restriction.
//! Applying a nonlinear slope limiter to a Krylov direction would break PCG.
template <int Components>
struct ConstantProlongation
{
    KOKKOS_INLINE_FUNCTION bool operator()( const Scalar* ) const
    {
        return true;
    }

    template <class View>
    KOKKOS_INLINE_FUNCTION bool prolong( const View& v, int b, const int* cell,
                                         const Scalar*, Scalar* result ) const
    {
        for ( int m = 0; m < Components; ++m )
            result[m] = v( b, cell[0], cell[1], m );
        return true;
    }
};

//---------------------------------------------------------------------------//
struct Cell
{
    int b, i, j;

    KOKKOS_INLINE_FUNCTION Cell shift( int d, int side ) const
    {
        return { b, i + ( d == 0 ? side : 0 ), j + ( d == 1 ? side : 0 ) };
    }
};

struct Geometry
{
    int nx, ny, halo;
    Kokkos::View<Scalar**, Kokkos::LayoutRight> width;
    Kokkos::View<int**, Kokkos::LayoutRight> boundary;
    Kokkos::View<int*> radial;

    KOKKOS_INLINE_FUNCTION Cell cell( int index ) const
    {
        return { index / ( nx * ny ), halo + index / ny % nx,
                 halo + index % ny };
    }

    KOKKOS_INLINE_FUNCTION Scalar volume( Cell c ) const
    {
        Scalar v = width( c.b, 0 ) * width( c.b, 1 );
        if ( radial.data() )
            v *= 2 * physics::pi * ( radial( c.b ) + c.j + 0.5 ) *
                 width( c.b, 1 );
        return v;
    }

    KOKKOS_INLINE_FUNCTION bool last( Cell c, int d ) const
    {
        return d == 0 ? c.i + 1 == nx + halo : c.j + 1 == ny + halo;
    }

    KOKKOS_INLINE_FUNCTION bool physical( Cell face, int d ) const
    {
        const int index = ( d == 0 ? face.i : face.j ) - halo;
        return ( index == 0 && boundary( face.b, 2 * d ) ) ||
               ( index == ( d == 0 ? nx : ny ) &&
                 boundary( face.b, 2 * d + 1 ) );
    }

    KOKKOS_INLINE_FUNCTION Scalar area( Cell face, int d ) const
    {
        Scalar a = width( face.b, 1 - d );
        if ( radial.data() )
            a *= 2 * physics::pi *
                 ( radial( face.b ) + face.j + ( d == 1 ? 0. : 0.5 ) ) *
                 width( face.b, 1 );
        return a;
    }
};

//---------------------------------------------------------------------------//
struct Faces
{
    Transport::Band::FieldValues axial, lateral;

    template <class Field, int Extra>
    explicit Faces( const finite_volume::FaceFlux<Field, Extra>& flux )
        : axial( flux.template flux<0>().view() )
        , lateral( flux.template flux<1>().view() )
    {
    }

    KOKKOS_INLINE_FUNCTION Scalar& operator()( Cell c, int d,
                                               int component = 0 ) const
    {
        return d == 0 ? axial( c.b, c.i, c.j, component )
                      : lateral( c.b, c.i, c.j, component );
    }

    //! Apply a common fractional change to each face exactly once per block.
    KOKKOS_INLINE_FUNCTION void rescale( const Geometry& grid, Cell c,
                                         Scalar change ) const
    {
        for ( int d = 0; d < 2; ++d )
            for ( int s = 0; s <= grid.last( c, d ); ++s )
            {
                Scalar& current = ( *this )( c.shift( d, s ), d );
                current = Kokkos::fma( change, current, current );
            }
    }

    //! Net outward flux, or sum of incident conductances for Jacobi.
    KOKKOS_INLINE_FUNCTION Scalar integral( const Geometry& grid, Cell c,
                                            bool diagonal = false ) const
    {
        Scalar total = 0;
        for ( int d = 0; d < 2; ++d )
        {
            const Cell upper = c.shift( d, 1 );
            total +=
                grid.area( upper, d ) * ( *this )( upper, d ) +
                ( diagonal ? 1 : -1 ) * grid.area( c, d ) * ( *this )( c, d );
        }
        return total;
    }
};

//---------------------------------------------------------------------------//
//! Levermore-Pomraning closure. The reduced flux R lambda must approach
//! one in the streaming limit even when R itself overflows.
struct EddingtonFactors
{
    Scalar lambda, beta;
};

KOKKOS_INLINE_FUNCTION EddingtonFactors fldFactors( Scalar extinction,
                                                    Scalar energy,
                                                    Scalar gradient )
{
    if ( gradient == 0 )
        return { 1. / 3, 4. / 3 };
    const Scalar optical = extinction * energy;
    const Scalar ratio = optical > 0 ? gradient / optical
                                     : std::numeric_limits<Scalar>::infinity();
    const Scalar lambda = fluxLimiter( ratio );
    Scalar reduced = 1;
    if ( ratio < 1 )
        reduced = lambda * ratio;
    else
    {
        const Scalar s = optical / gradient;
        reduced = ( 1 + 2 * s ) / ( 1 + s * ( 3 + 6 * s ) );
    }
    return { lambda, 0.5 * ( 3 - lambda - reduced * reduced ) };
}

//---------------------------------------------------------------------------//
/*!
  \brief Explicit part of the multigroup radiation equations.

  The mass flux and gas ghosts must come from the same hydrodynamic
  stage. The first two stages leave the initial spectrum intact. The
  last stage writes the combined solution into those same group fields.
*/
class Advection
{
  public:
    using Band = Transport::Band;

    Advection( const FlowMesh& mesh, int groups );

    Scalar computeDt( const ConservedField& state, const FlowMesh& mesh,
                      const EOSParams& params, const std::vector<Band>& groups,
                      Scalar vacuum_density, Scalar cfl ) const;

    void stage( const ConservedField& state, ConservedField& rhs,
                const finite_volume::FaceFlux<ConservedField>& mass,
                const FlowMesh& mesh, const EOSParams& params,
                const OpacityTable& opacity, std::vector<Band>& groups,
                Scalar vacuum_density, int stage, Scalar dt, Scalar& stored,
                Scalar& advected );

  private:
    Geometry _geometry;
    int _owned;
    std::vector<Band> _stage;
    Band _enthalpy;
    finite_volume::FaceFlux<Band, 1> _volume_flux;
    finite_volume::FaceFlux<Band> _photon_flux;
    Kokkos::View<Scalar*> _temperature, _outflow, _work, _energy, _escape;
};

} // namespace radiation
} // namespace heliosk

#endif // end HELIOSK_RADIATION_ADVECTION_HPP
