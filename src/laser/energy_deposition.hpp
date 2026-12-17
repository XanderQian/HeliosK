#ifndef HELIOSK_LASER_ENERGY_DEPOSITION_HPP
#define HELIOSK_LASER_ENERGY_DEPOSITION_HPP

#include "config.hpp"
#include "field/field.hpp"
#include "laser/diagnostics.hpp"
#include "laser/laser_config.hpp"
#include "laser/plasma_state.hpp"
#include "laser/ray.hpp"
#include "mesh/mesh.hpp"
#include <array>
#include <functional>
#include <memory>
#include <vector>

/*! \file energy_deposition.hpp
    \brief Frozen-medium Cell-AVG tracing, conservative source coupling and
   audits. */
namespace heliosk
{
namespace laser
{
struct PowerAudit
{
    Scalar input = 0.0;
    Scalar deposited = 0.0;
    Scalar escaped =
        0.0; //!< Includes light reflected by an opaque metal surface.
    Scalar cutoff = 0.0;
    Scalar missed = 0.0;
    Scalar relative_error = 0.0;
};

class EnergyDeposition
{
  public:
    using mesh_type = mesh::Mesh<Scalar, Dim>;
    using field_type =
        field::Field<Scalar, Dim, ModelType::CIdx::ncons, Cabana::Grid::Cell,
                     LayoutType, MemorySpace>;

    explicit EnergyDeposition( const LaserConfig& config );
    const LaserConfig& config() const { return _config; }
    bool enabled() const { return _config.enabled; }
    const DiagnosticView& diagnostics() const { return _diagnostics; }
    const PowerAudit& lastAudit() const { return _audit; }

    struct PathPoint
    {
        int id;
        int beam;
        std::array<Scalar, Dim> position;
    };
    const std::vector<PathPoint>& sampledPaths() const { return _paths; }

    //! No deposition; refresh material fields after regrid or before output.
    void refresh( const field_type& state, const mesh_type& mesh,
                  const EOSParams& params );
    //! Trace on a frozen medium without modifying the conservative state.
    PowerAudit trace( const field_type& state, const mesh_type& mesh,
                      const EOSParams& params, Scalar time, Scalar dt,
                      int step = 0 );
    //! Energy-limited source subcycling. A midpoint source integrator is used
    //! for strang_midpoint, since explicit Euler would spoil Strang accuracy.
    void deposit( field_type& state, const mesh_type& mesh,
                  const EOSParams& params, Scalar time, Scalar dt, int step,
                  const std::function<void( field_type& )>& synchronize );
    //! Private source state for a trial hydrodynamic step. Its diagnostics
    //! and path records remain unpublished until the full step succeeds.
    std::unique_ptr<EnergyDeposition> trialSource() const;
    void acceptStep( const mesh_type& mesh, int step, Scalar time, Scalar dt );
    Scalar limitDt( const field_type& state, const mesh_type& mesh, Scalar time,
                    Scalar proposed ) const;
    void markRefinement( const mesh_type& mesh,
                         std::vector<Cabana::Grid::RefineFlag>& flags ) const;

  private:
    LaserConfig _config;
    DiagnosticView _diagnostics;
    PlasmaField<MemorySpace> _plasma;
    LeafGeometry<MemorySpace> _geometry;
    std::shared_ptr<mesh_type::global_grid_type> _grid;
    PowerAudit _audit;
    std::vector<PathPoint> _paths;
    Scalar _source_dt = 0.0;
    struct RaySample
    {
        Scalar time;
        std::vector<PathPoint> paths;
    };
    std::vector<RaySample> _ray_samples;
    bool _defer_output = false;
    bool _summary_started = false;
    int _sample_step = 0;

    Rays<MemorySpace> generate( const mesh_type& mesh, Scalar time, Scalar dt );
    void writeSummary( const mesh_type& mesh, int step, Scalar time,
                       Scalar dt );
    void writePaths( const mesh_type& mesh, int step, Scalar time ) const;
};
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_ENERGY_DEPOSITION_HPP
