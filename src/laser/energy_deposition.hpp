//---------------------------------------------------------------------------//
/*! \file energy_deposition.hpp
    \brief Frozen-medium Cell-AVG tracing, conservative source coupling and
   audits. */
#ifndef HELIOSK_LASER_ENERGY_DEPOSITION_HPP
#define HELIOSK_LASER_ENERGY_DEPOSITION_HPP

#include "laser/diagnostics.hpp"
#include "laser/laser_config.hpp"
#include "laser/plasma_state.hpp"
#include "laser/ray.hpp"
#include "mesh/field.hpp"
#include "mesh/mesh.hpp"
#include "model/compressible_state.hpp"
#include <array>
#include <functional>
#include <memory>
#include <vector>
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
    //! Interface tallies in W. Reflected/transmitted light can subsequently
    //! heat the plasma and is therefore not a separate term in the balance.
    Scalar reflected = 0.0;
    Scalar wave_absorbed = 0.0;
    Scalar transmitted = 0.0;
};

class EnergyDeposition
{
  public:
    explicit EnergyDeposition( const LaserConfig& config );
    const LaserConfig& config() const { return _config; }
    bool enabled() const { return _config.enabled; }
    const DiagnosticView& diagnostics() const { return _diagnostics; }
    const PowerAudit& lastAudit() const { return _audit; }
    Scalar depositedEnergy() const { return _deposited_energy; }
    Scalar sourceDt( const FlowMesh& mesh ) const
    {
        return _grid == mesh.globalGrid() ? _source_dt : 0;
    }
    //! Allocate the saved heat source before reconstructing the plasma.
    void restoreSource( const FlowMesh& mesh, Scalar source_dt,
                        Scalar deposited_energy );

    struct PathPoint
    {
        int id;
        int beam;
        std::array<Scalar, Dim> position;
    };
    const std::vector<PathPoint>& sampledPaths() const { return _paths; }

    //! No deposition; refresh material fields after regrid or before output.
    void refresh( const ConservedField& state, const FlowMesh& mesh,
                  const EOSParams& params );
    //! Trace on a frozen medium without modifying the conservative state.
    PowerAudit trace( const ConservedField& state, const FlowMesh& mesh,
                      const EOSParams& params, Scalar time, Scalar dt,
                      int step = 0 );
    //! Energy-limited source subcycling. A midpoint source integrator is used
    //! for strang_midpoint, since explicit Euler would spoil Strang accuracy.
    void deposit( ConservedField& state, const FlowMesh& mesh,
                  const EOSParams& params, Scalar time, Scalar dt, int step,
                  const std::function<void( ConservedField& )>& synchronize,
                  bool defer_output = false );
    //! Write deferred ray paths and the power summary after the coupled step.
    void writeDiagnostics( const FlowMesh& mesh, int step, Scalar time,
                           Scalar dt );
    Scalar limitDt( const ConservedField& state, const FlowMesh& mesh,
                    const EOSParams& params, Scalar time,
                    Scalar proposed ) const;
    void markRefinement( const FlowMesh& mesh,
                         std::vector<Cabana::Grid::RefineFlag>& flags ) const;

  private:
    LaserConfig _config;
    DiagnosticView _diagnostics;
    PlasmaField<MemorySpace> _plasma;
    LeafGeometry<MemorySpace> _geometry;
    std::shared_ptr<FlowMesh::GlobalGrid> _grid;
    PowerAudit _audit;
    std::vector<PathPoint> _paths;
    Scalar _source_dt = 0.0;
    Scalar _deposited_energy = 0.0;
    struct RaySample
    {
        Scalar time;
        std::vector<PathPoint> paths;
    };
    std::vector<RaySample> _ray_samples;
    bool _summary_started = false;
    int _sample_step = 0;

    Rays<MemorySpace> generate( const FlowMesh& mesh, Scalar time, Scalar dt,
                                bool partition_by_ray );
    void writeSummary( const FlowMesh& mesh, int step, Scalar time, Scalar dt );
    void writePaths( const FlowMesh& mesh, int step, Scalar time ) const;
};
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_ENERGY_DEPOSITION_HPP
