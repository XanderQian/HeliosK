//---------------------------------------------------------------------------//
/*!
  \file mixture_fields.hpp
  \brief Conservative two-phase fields and impermeable slip-wall symmetry.
*/
#ifndef HELIOSK_VOF_MIXTURE_FIELDS_HPP
#define HELIOSK_VOF_MIXTURE_FIELDS_HPP

#include "finite_volume/face_flux.hpp"
#include "math/precision.hpp"
#include "mesh/mesh.hpp"

namespace heliosk
{
namespace vof
{
using Mesh = mesh::Mesh<Scalar, 3>;
template <int N>
using Cells = mesh::Field<Scalar, 3, N>;
template <int N>
using Faces = finite_volume::FaceFlux<Cells<N>>;
//! Liquid volume fraction, followed by three mixture momentum densities.
using MixtureState = Cells<4>;
using View = Cells<1>::FieldValues;

//! A geometric threshold only. Phase volume and transported flux stay exact.
KOKKOS_INLINE_FUNCTION bool resolvedCut( Scalar c )
{
    constexpr Scalar trace = 1.e-12;
    return c > trace && c < 1 - trace;
}

struct PhaseProperties
{
    Scalar rho_liquid, rho_gas, mu_liquid, mu_gas, sigma;

    KOKKOS_INLINE_FUNCTION Scalar density( Scalar c ) const
    {
        return c * rho_liquid + ( 1 - c ) * rho_gas;
    }

    KOKKOS_INLINE_FUNCTION Scalar viscosity( Scalar c ) const
    {
        return c * mu_liquid + ( 1 - c ) * mu_gas;
    }
};

//---------------------------------------------------------------------------//
template <int N>
inline Kokkos::Array<View, 3> faceViews( const Faces<N>& f )
{
    return { f.template flux<0>().view(), f.template flux<1>().view(),
             f.template flux<2>().view() };
}

//! Owned cells, optionally including the high faces of one coordinate axis.
inline auto cellRange( const Mesh& mesh, int axis = -1 )
{
    const int g = mesh.haloWidth();
    const auto n = mesh.blockCells();
    return Kokkos::MDRangePolicy<Kokkos::Rank<4>, Kokkos::IndexType<int>>(
        { 0, g, g, g },
        { mesh.numLocalBlocks(), g + n[0] + ( axis == 0 ),
          g + n[1] + ( axis == 1 ), g + n[2] + ( axis == 2 ) } );
}

//---------------------------------------------------------------------------//
/*!
  \brief Reflect physical ghosts after each halo level, including edges.
  Scalar fields and tangential momentum are even, normal momentum is odd.
*/
template <int N, class Prolongation>
void fillBoundary( Cells<N>& field, const Mesh& mesh, bool momentum,
                   const Prolongation& prolongation )
{
    const auto v = field.view();
    const auto masks = mesh.physicalBoundaryMasks();
    const auto levels = mesh.blockLevels();
    const auto n = mesh.blockCells();
    const int g = mesh.haloWidth();
    auto reflect = [&]( int level )
    {
        for ( int b = 0; b < mesh.numLocalBlocks(); ++b )
        {
            if ( levels( b ) != level )
                continue;
            for ( int d = 0; d < 3; ++d )
                for ( int side = 0; side < 2; ++side )
                {
                    if ( !masks( b, 2 * d + side ) )
                        continue;
                    const int wall = g + side * n[d];
                    int a = ( d + 1 ) % 3, t = ( d + 2 ) % 3;
                    // Defer edges adjoining a later physical direction
                    // until that direction has a valid reflected donor.
                    const int x0 = a > d && masks( b, 2 * a ) ? g : 0;
                    const int x1 =
                        n[a] + g + ( a > d && masks( b, 2 * a + 1 ) ? 0 : g );
                    const int y0 = t > d && masks( b, 2 * t ) ? g : 0;
                    const int y1 =
                        n[t] + g + ( t > d && masks( b, 2 * t + 1 ) ? 0 : g );
                    for ( int x = x0; x < x1; ++x )
                        for ( int y = y0; y < y1; ++y )
                            for ( int h = 0; h < g; ++h )
                            {
                                int p[3];
                                p[d] = side ? wall + h : wall - 1 - h;
                                p[a] = x;
                                p[t] = y;
                                int q[3] = { p[0], p[1], p[2] };
                                q[d] = 2 * wall - 1 - p[d];
                                for ( int m = 0; m < N; ++m )
                                    v( b, p[0], p[1], p[2], m ) =
                                        ( momentum && m == d + 1 ? -1 : 1 ) *
                                        v( b, q[0], q[1], q[2], m );
                            }
                }
        }
    };
    field.fillGhosts( prolongation, reflect );
}

//! Admissible linear prolongation for ordinary phase and scalar exchanges.
template <int N>
void fillBoundary( Cells<N>& field, const Mesh& mesh, bool momentum = false )
{
    fillBoundary(
        field, mesh, momentum, KOKKOS_LAMBDA( const Scalar* u ) {
            return !momentum || ( u[0] >= 0 && u[0] <= 1 );
        } );
}

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_MIXTURE_FIELDS_HPP
