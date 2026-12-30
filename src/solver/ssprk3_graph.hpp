//---------------------------------------------------------------------------//
/*!
  \file ssprk3_graph.hpp
  \brief Single-rank CUDA integration of a full compressible SSPRK(3,3) step.
*/
#ifndef HELIOSK_SOLVER_SSPRK3_GRAPH_HPP
#define HELIOSK_SOLVER_SSPRK3_GRAPH_HPP

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include <Kokkos_Core.hpp>
#include <cuda_runtime.h>

#include "hydro/positivity.hpp"
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
#include "multiphase/ghost_fluid.hpp"
#elif defined( HELIOSK_MODEL_SHARP_CUT_CELL )
#include "multiphase/level_set.hpp"
#endif
#include "solver/compressible_flow.hpp"
#include "time_integrator/cfl.hpp"
#include "time_integrator/time_step.hpp"

namespace heliosk
{
namespace solver
{
//---------------------------------------------------------------------------//
//! Time limits and the first rejected Euler trial or completed state.
struct SSPRK3Step
{
    Scalar time, stop, cfl, dt;
    int rejected;
    static constexpr int material = 5;
    static constexpr int accepted = 6;
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    int phase_error = 0;
    int phase_stage = 0;
    bool reinitialize = false;
#endif
};

//! Decide in the parent graph after all blocks finish the previous stage.
static __global__ void admitStage( SSPRK3Step* step, const Scalar* peak,
                                   int stage, cudaGraphConditionalHandle admit )
{
    if ( peak )
    {
        if ( !( *peak > 0 && isfinite( *peak ) ) )
            return;
        Scalar dt = step->cfl / *peak;
        if ( step->time + dt > step->stop )
            dt = step->stop - step->time;
        if ( !( dt > 0 && isfinite( dt ) && step->time + dt > step->time ) )
            return;
        step->dt = dt;
    }
    bool allowed = step->dt > 0 && step->rejected == SSPRK3Step::accepted;
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
    // Stage 4 is the optional signed-distance sweep after SSPRK3.
    allowed =
        allowed && !step->phase_error && ( stage != 4 || step->reinitialize );
    if ( allowed )
        step->phase_stage = stage;
#endif
    cudaGraphSetConditional( admit, allowed );
}

//! Each stage is conditional on acceptance of the preceding trial. Only
//! the time bounds and acceptance result cross the host boundary per step.
class SSPRK3Graph
{
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
    using SpatialRate =
        std::function<void( int, TimeStep, const Kokkos::Cuda&, int* )>;
#else
    using SpatialRate = std::function<void( ConservedField&, ConservedField&,
                                            TimeStep, const Kokkos::Cuda& )>;
#endif
    using Points = Kokkos::RangePolicy<
        Kokkos::Cuda, Kokkos::IndexType<int>,
        Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;

    using Step = SSPRK3Step;

  public:
    SSPRK3Graph() = default;
    SSPRK3Graph( const SSPRK3Graph& ) = delete;
    SSPRK3Graph& operator=( const SSPRK3Graph& ) = delete;

    ~SSPRK3Graph()
    {
        if ( _graph )
            cudaGraphExecDestroy( _graph );
    }

    //! A normal step populates both fields' halo plans, the cut-cell pools
    //! and the geometry tables before their addresses are recorded.
    bool ready( const ConservedField& state )
    {
        if ( _layout.lock() == state.layout() )
            return true;
        if ( _graph )
        {
            check( cudaGraphExecDestroy( _graph ) );
            _graph = nullptr;
        }
        _layout = state.layout();
        return false;
    }

    Scalar advance( CompressibleFlow& flow, ConservedField& stage,
                    ConservedField& rhs, const SpatialRate& rate, Scalar cfl,
                    Scalar stop )
    {
        _host() = { flow.time(), stop, cfl, 0, Step::accepted };
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
        const int interval = flow.params().reinitialization_interval;
        _host().reinitialize =
            interval > 0 && ( flow.stepCount() + 1 ) % interval == 0;
#endif
        if ( !_graph )
            capture( flow, stage, rhs, rate, cfl );

        const Kokkos::Cuda exec;
        check( cudaGraphLaunch( _graph, exec.cuda_stream() ) );
        exec.fence( "SSPRK3 acceptance" );
        const auto step = _host();
        if ( step.dt <= 0 )
            throw std::runtime_error(
                "invalid or unresolvable hydrodynamic time step" );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
        if ( step.phase_error & multiphase::sharp::invalid_extension )
            throw hydro::InadmissibleStep(
                "sharp_interface: invalid material extension or vacuum Riemann "
                "problem" );
        if ( step.phase_error & multiphase::sharp::invalid_material )
        {
            const bool intermediate =
                step.phase_stage == 2 || step.phase_stage == 3;
            flow.validateState( intermediate ? stage : flow.state(),
                                "material state", step.phase_stage );
            throw hydro::InadmissibleStep( "inadmissible ghost-fluid state" );
        }
#endif
        if ( step.rejected == Step::material )
        {
            flow.validateState( stage, "material state", 2 );
            throw hydro::InadmissibleStep( "inadmissible second SSPRK3 state" );
        }
        if ( step.rejected != Step::accepted )
        {
            // The failed trial remains in the destination field. Use the
            // ordinary diagnostic path only on failure, without advancing time.
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
            flow.validateState( step.rejected < 3 ? stage : flow.state(),
                                "material redistribution", step.rejected,
                                nullptr, step.dt );
#else
            flow.validateState(
                step.rejected < 3 ? stage : flow.state(),
                step.rejected == 4 ? "completed step" : "forward Euler",
                std::min( step.rejected, 3 ), nullptr, step.dt );
#endif
            throw hydro::InadmissibleStep( "inadmissible SSPRK3 stage" );
        }
        return step.dt;
    }

  private:
    static void check( cudaError_t result )
    {
        if ( result != cudaSuccess )
            throw std::runtime_error( std::string( "CUDA SSPRK3 graph: " ) +
                                      cudaGetErrorString( result ) );
    }

    //! The capture stream is dedicated to this mesh's CFL scratch storage.
    void maxRate( const CompressibleFlow& flow, Scalar cfl,
                  const Scalar* device_cfl = nullptr )
    {
        time_integrator::StabilityLimit<ModelType, SoundSpeedType>::maxRate(
            flow.state(), flow.mesh(), flow.params(), cfl, flow.cutCellMesh(),
            flow.ibmConfig().mix_threshold, _capture,
            Kokkos::Max<Scalar, MemorySpace>( _peak ), device_cfl );
    }

  public:
    // NVCC requires the enclosing methods of extended lambdas to be public.
    template <int Stage>
    void update( const CompressibleFlow& flow, const ConservedField& stage,
                 const ConservedField& rhs )
    {
        using Combination =
            time_integrator::ShuOsherStage<Stage, ConservedField::FieldValues>;
        const auto initial = flow.state().view();
        const auto current = Stage == 1 ? initial : stage.view();
        const auto destination = Stage == 3 ? initial : stage.view();
        const auto rate = rhs.view();
        const auto params = flow.params();
        const auto step = _device;
        const auto shape = flow.mesh().blockCells();
        const int nx = shape[0], ny = shape[1], ng = flow.mesh().haloWidth();
        const int blocks = flow.mesh().numLocalBlocks();
        int cells = nx * ny;
        if constexpr ( Dim == 3 )
            cells *= shape[Dim - 1];
        const bool cut = flow.hasIbm();
        Kokkos::View<int*, MemorySpace> classes, to_cut;
        ibm::CutCellMesh<Scalar, Dim, MemorySpace>::CellScalars alpha;
        if ( cut )
        {
            classes = flow.cutCellMesh()->blockClasses();
            to_cut = flow.cutCellMesh()->blockToCutIndex();
            alpha = flow.cutCellMesh()->volumeFraction();
        }
        Kokkos::parallel_for(
            "ssprk3_admissible_update", Points( _capture, 0, blocks * cells ),
            KOKKOS_LAMBDA( int index ) {
                // CUDA fields are contiguous along the block index.
                const int b = index % blocks, offset = index / blocks;
                const int i = ng + offset % nx, j = ng + offset / nx % ny,
                          k = Dim == 3 ? ng + offset / ( nx * ny ) : 0;
                const int cb = cut ? to_cut( b ) : -1;
                const bool fluid =
                    !cut ||
                    ( classes( b ) !=
                          static_cast<int>( ibm::BlockClass::PureSolid ) &&
                      ( cb < 0 ||
                        ibm::fluidVolume( alpha, cb, i, j, k ) > 0 ) );
                Scalar q[ModelType::ncons()];
                for ( int m = 0; m < ModelType::ncons(); ++m )
                    q[m] = mesh::component( current, b, i, j, k, m ) +
                           step().dt * mesh::component( rate, b, i, j, k, m );
                if ( fluid &&
                     !hydro::isAdmissibleState<ModelType>( q, params ) )
                    Kokkos::atomic_min( &step().rejected, Stage );
                else
                {
                    for ( int m = 0; m < ModelType::ncons(); ++m )
                        q[m] = Combination::combine(
                            mesh::component( initial, b, i, j, k, m ), q[m] );
                    // Allaire uses the combined state directly at the next
                    // stage. GFM checks both phases after ghost extension.
                    if constexpr ( Stage == 2 &&
                                   model::ConservativeLevelSet<ModelType> )
                        if ( !hydro::isAdmissibleState<ModelType>( q, params ) )
                            Kokkos::atomic_min( &step().rejected,
                                                Step::material );
                    if constexpr ( Stage == 3 )
                        if ( fluid &&
                             !hydro::isAdmissibleState<ModelType>( q, params ) )
                            Kokkos::atomic_min( &step().rejected, 4 );
                }
                for ( int m = 0; m < ModelType::ncons(); ++m )
                    mesh::component( destination, b, i, j, k, m ) = q[m];
            } );
    }

  private:
    //! Record one linear sequence, returning its final dependency.
    cudaGraphNode_t record( cudaGraph_t graph,
                            const std::function<void()>& sequence )
    {
        const auto stream = _capture.cuda_stream();
        check(
            cudaStreamBeginCaptureToGraph( stream, graph, nullptr, nullptr, 0,
                                           cudaStreamCaptureModeThreadLocal ) );
        cudaGraphNode_t last = nullptr;
        try
        {
            sequence();
            cudaStreamCaptureStatus status;
            const cudaGraphNode_t* tail = nullptr;
            std::size_t count = 0;
            check( cudaStreamGetCaptureInfo( stream, &status, nullptr, nullptr,
                                             &tail, &count ) );
            if ( count != 1 )
                throw std::runtime_error( "missing SSPRK3 stage dependency" );
            last = *tail;
        }
        catch ( ... )
        {
            cudaStreamEndCapture( stream, &graph );
            throw;
        }
        check( cudaStreamEndCapture( stream, &graph ) );
        return last;
    }

    //! The previous node must finish on every block before testing the
    //! stage status. A rejected step cannot launch later stencil kernels.
    cudaGraph_t admitStageBody( cudaGraph_t graph, cudaGraphNode_t& last,
                                int stage, Scalar* peak = nullptr )
    {
        cudaGraphConditionalHandle admit;
        check( cudaGraphConditionalHandleCreate( &admit, graph, 0,
                                                 cudaGraphCondAssignDefault ) );
        auto* step = _device.data();

        void* args[] = { &step, &peak, &stage, &admit };
        cudaKernelNodeParams test{};
        test.func = reinterpret_cast<void*>( admitStage );
        test.gridDim = test.blockDim = dim3( 1 );
        test.kernelParams = args;
        cudaGraphNode_t decision;
        check( cudaGraphAddKernelNode( &decision, graph, &last, 1, &test ) );
        cudaGraphNodeParams gate{};
        gate.type = cudaGraphNodeTypeConditional;
        gate.conditional.type = cudaGraphCondTypeIf;
        gate.conditional.handle = admit;
        gate.conditional.size = 1;
        check( cudaGraphAddNode( &last, graph, &decision, 1, &gate ) );
        return gate.conditional.phGraph_out[0];
    }

    void capture( CompressibleFlow& flow, ConservedField& stage,
                  ConservedField& rhs, const SpatialRate& rate, Scalar cfl )
    {
        // Reserve reduction storage outside capture, on this same stream.
        maxRate( flow, cfl );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
        const auto* band = &flow._distance_band;
        band->locate( flow.state(), flow.mesh(), _capture );
#else
        const multiphase::sharp::DistanceBand* band = nullptr;
#endif
        // A normal step need not run the distance kernels. Their first
        // launch may initialize Kokkos device symbols, which CUDA forbids
        // during capture. Warm them on the two disposable stage fields.
        if ( flow.params().reinitialization_interval > 0 &&
             flow.params().reinitialization_steps > 0 )
            multiphase::sharp::advanceDistance(
                stage, rhs, flow.mesh(), flow.params(), 0, _capture, band );
#endif
        _capture.fence();
        cudaGraph_t graph = nullptr;
        check( cudaGraphCreate( &graph, 0 ) );
        try
        {
            auto last = record( graph,
                                [&]
                                {
                                    check( cudaMemcpyAsync(
                                        _device.data(), _host.data(),
                                        sizeof( Step ), cudaMemcpyHostToDevice,
                                        _capture.cuda_stream() ) );
                                    maxRate( flow, cfl, &_device.data()->cfl );
                                } );
            const auto dt = TimeStep::fromDevice( &_device.data()->dt );
#if defined( HELIOSK_MODEL_SHARP_INTERFACE ) ||                                \
    defined( HELIOSK_MODEL_SHARP_CUT_CELL )
            const auto extend = [&]( ConservedField& field )
            {
                flow.exchangeGhosts( field, {}, _capture, band ? 1 : -1 );
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
                multiphase::sharp::extendPhaseStates<ReconstructorType>(
                    field, flow.mesh(), flow.params(), _capture,
                    &_device.data()->phase_error );
#endif
            };
#endif
            for ( int s = 1; s <= 3; ++s )
            {
                auto* peak = s == 1 ? _peak.data() : nullptr;
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
                record(
                    admitStageBody( graph, last, s, peak ), [&]
                    { rate( s, dt, _capture, &_device.data()->rejected ); } );
#else
                auto& current = s == 1 ? flow.state() : stage;
#ifdef HELIOSK_MODEL_SHARP_INTERFACE
                // Extension changes the ghost phase and geometric fraction.
                // Reject it before either can reach the Riemann stencils.
                record( admitStageBody( graph, last, s, peak ),
                        [&] { extend( current ); } );
                peak = nullptr;
#endif
                record( admitStageBody( graph, last, s, peak ),
                        [&]
                        {
#ifdef HELIOSK_MODEL_TWO_PHASE
                            // The initial state and every preceding update have
                            // already passed the owned-cell admissibility test.
                            flow.exchangeGhosts( current, {}, _capture );
#endif
                            rate( current, rhs, dt, _capture );
                            if ( s == 1 )
                                update<1>( flow, stage, rhs );
                            else if ( s == 2 )
                                update<2>( flow, stage, rhs );
                            else
                                update<3>( flow, stage, rhs );
                        } );
#endif
            }
#ifdef HELIOSK_MODEL_SHARP_CUT_CELL
            // Every accepted cut-cell step restores the distance. These
            // sweeps read only phi and cut fractions, so one gate suffices.
            record( admitStageBody( graph, last, 4 ),
                    [&]
                    {
                        multiphase::sharp::reinitialize(
                            flow.state(), stage, flow.mesh(), flow.params(),
                            extend, band, _capture );
                    } );
#elif defined( HELIOSK_MODEL_SHARP_INTERFACE )
            if ( flow.params().reinitialization_interval > 0 )
            {
                // Only visit the iteration gates on reinitialization steps.
                const auto distance = admitStageBody( graph, last, 4 );
                auto sweep =
                    record( distance, [&] { extend( flow.state() ); } );
                for ( int it = 0; it < flow.params().reinitialization_steps;
                      ++it )
                    record( admitStageBody( distance, sweep, 4 ),
                            [&]
                            {
                                multiphase::sharp::advanceDistance(
                                    flow.state(), stage, flow.mesh(),
                                    flow.params(), it, _capture, band );
                                extend( flow.state() );
                            } );
            }
#endif
            cudaGraphNode_t result;
            check( cudaGraphAddMemcpyNode1D(
                &result, graph, &last, 1, _host.data(), _device.data(),
                sizeof( Step ), cudaMemcpyDeviceToHost ) );
            check( cudaGraphInstantiate( &_graph, graph, 0 ) );
        }
        catch ( ... )
        {
            cudaGraphDestroy( graph );
            throw;
        }
        check( cudaGraphDestroy( graph ) );
    }

    Kokkos::Cuda _capture =
        Kokkos::Experimental::partition_space( Kokkos::Cuda(), 1 ).front();
    Kokkos::View<Scalar, MemorySpace> _peak{ "max_signal_rate" };
    Kokkos::View<Step, MemorySpace> _device{ "ssprk3_step" };
    Kokkos::View<Step, Kokkos::CudaHostPinnedSpace> _host{ "ssprk3_result" };
    std::weak_ptr<ConservedField::ArrayLayout> _layout;
    cudaGraphExec_t _graph = nullptr;
};
} // namespace solver
} // namespace heliosk

#endif // end HELIOSK_SOLVER_SSPRK3_GRAPH_HPP
