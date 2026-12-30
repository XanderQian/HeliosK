//---------------------------------------------------------------------------//
/*!
  \file transport.hpp
  \brief Multigroup radiation and electron heat transport on FEOS leaves.
*/
#ifndef HELIOSK_RADIATION_TRANSPORT_HPP
#define HELIOSK_RADIATION_TRANSPORT_HPP

#include <memory>
#include <string>
#include <vector>

#include "finite_volume/face_flux.hpp"
#include "model/compressible_state.hpp"
#include "radiation/opacity.hpp"

namespace YAML
{
class Node;
}

namespace heliosk
{
namespace radiation
{
struct Config
{
    bool enabled = false;
    bool conduction = false;
    int groups = 0; //!< Infer from the table, or one for constant opacity.
    std::string opacity_table;
    Scalar gray_opacity = 100; //!< m^2/kg
    Scalar flux_limit = 0.1;
    Scalar vacuum_density = 1.e-5; //!< kg/m^3
    bool cuda_graph = true;        //!< Run radiation PCG in a CUDA graph.
};

Config parseInput( const YAML::Node& root );

//---------------------------------------------------------------------------//
//! Levermore-Pomraning limiter, Min et al. Eq. (6). The reciprocal form
//! also handles a formally infinite gradient-to-opacity ratio in vacuum.
KOKKOS_INLINE_FUNCTION Scalar fluxLimiter( Scalar ratio )
{
    if ( ratio < 1 )
        return ( 2 + ratio ) / ( 6 + ratio * ( 3 + ratio ) );
    const Scalar s = 1 / ratio;
    return s * ( 1 + 2 * s ) / ( 1 + s * ( 3 + 6 * s ) );
}

//! Decouple the numerical background, attaining full coupling at 2 rho_vac.
KOKKOS_INLINE_FUNCTION Scalar participation( Scalar rho, Scalar vacuum_density )
{
    if ( vacuum_density == 0 )
        return 1;
    const Scalar x = Kokkos::clamp( rho / vacuum_density - 1, 0., 1. );
    return x * x * ( 3 - 2 * x );
}

//---------------------------------------------------------------------------//
class Advection;
class Diffusion;
class SpectralPartition;
class Transport
{
  public:
    using Band = mesh::Field<Scalar, Dim, 1>;

    explicit Transport( const Config& config );
    ~Transport();

    //! Initialize in local thermodynamic equilibrium or transfer existing
    //! spectra.
    void regrid( const FlowMesh& mesh, const ConservedField& state,
                 const EOSParams& params );

    //! Acoustic CFL including radiation on the current leaves.
    Scalar computeDt( const ConservedField& state, const FlowMesh& mesh,
                      const EOSParams& params, Scalar cfl ) const;

    //! Add radiation force and work and advance the matching SSPRK3 stage.
    void stage( const ConservedField& state, ConservedField& rhs,
                const finite_volume::FaceFlux<ConservedField>& mass,
                const FlowMesh& mesh, const EOSParams& params, int stage,
                Scalar dt );

    //! Coupled backward-Euler multigroup exchange followed by conduction.
    void advance( ConservedField& state, const FlowMesh& mesh,
                  const EOSParams& params, Scalar dt );

    const std::vector<Band>& groups() const { return _groups; }
    Scalar storedEnergy() const { return _stored_energy; }
    Scalar advectedEnergy() const { return _advected_energy; }
    Scalar escapedEnergy() const { return _escaped_energy + _advected_energy; }

  private:
    Config _config;
    OpacityTable _opacity;
    std::vector<Band> _groups;
    std::unique_ptr<Advection> _advection;
    std::unique_ptr<Diffusion> _diffusion;
    std::unique_ptr<SpectralPartition> _spectrum;
    Scalar _stored_energy = 0;
    Scalar _escaped_energy = 0;
    Scalar _advected_energy = 0;
};
} // namespace radiation
} // namespace heliosk

#endif // end HELIOSK_RADIATION_TRANSPORT_HPP
