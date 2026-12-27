//---------------------------------------------------------------------------//
/*!
  \file pressure_cycle.hpp
  \brief Device-controlled multigrid-preconditioned pressure iterations.
*/
#ifndef HELIOSK_VOF_PRESSURE_CYCLE_HPP
#define HELIOSK_VOF_PRESSURE_CYCLE_HPP

#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "linear_solver/octree_multigrid.hpp"
#include "vof/pressure_multigrid.hpp"

namespace heliosk
{
namespace vof
{
//---------------------------------------------------------------------------//
struct PressureIteration
{
    Scalar dt, tolerance, previous;
    int limit, iterations;
};

#if CUDART_VERSION >= 12040
//! Decide after the global residual reduction, before the next iteration.
static __global__ void continueProjection( PressureIteration* step,
                                           const Scalar* norm,
                                           const Scalar* maximum,
                                           cudaGraphConditionalHandle again )
{
    step->previous = *norm;
    ++step->iterations;
    cudaGraphSetConditional( again, isfinite( *maximum ) &&
                                        *maximum > step->tolerance &&
                                        step->iterations < step->limit );
}
#endif

//---------------------------------------------------------------------------//
/*!
  \brief One pressure hierarchy and one conditional CUDA graph per mesh.

  Density changes refresh the Galerkin conductances in place. Time step,
  tolerance and iteration limit are data, not captured kernel arguments.
*/
class PressureCycle
{
  public:
    PressureMultigrid hierarchy;

    explicit PressureCycle( bool cuda_graph )
        : _cuda_graph( cuda_graph )
    {
    }
    PressureCycle( const PressureCycle& ) = delete;
    PressureCycle& operator=( const PressureCycle& ) = delete;

    ~PressureCycle()
    {
        if ( _graph )
            cudaGraphExecDestroy( _graph );
    }

    int advance( PressureProjection& projection, Scalar dt, Scalar tolerance,
                 int limit )
    {
        _host() = { dt, tolerance, 0, limit, 0 };
        const Kokkos::Cuda exec;
#if CUDART_VERSION >= 12040
        if ( _cuda_graph )
        {
            if ( !_graph )
                capture( projection );
            Kokkos::deep_copy( exec, _step, _host );
            check( cudaGraphLaunch( _graph, exec.cuda_stream() ) );
            Kokkos::deep_copy( exec, _host, _step );
            exec.fence( "VOF pressure convergence" );
            return _host().iterations;
        }
#endif
        // Older CUDA runtimes have no conditional graph nodes.
        while ( _host().iterations < limit )
        {
            Kokkos::deep_copy( _step, _host );
            iterate( exec, projection );
            Scalar maximum;
            Kokkos::deep_copy( maximum, _maximum );
            ++_host().iterations;
            if ( !std::isfinite( maximum ) || maximum <= tolerance )
                break;
            Kokkos::deep_copy( _host().previous, _norm );
        }
        return _host().iterations;
    }

    //! Apply the preconditioner and carry both inner products on device.
    void iterate( const Kokkos::Cuda& exec, PressureProjection& projection )
    {
        const auto r = projection._residual;
        const auto x = projection._impulse;
        const auto z = projection._z;
        const auto h = projection._h;
        const auto stencil = projection._stencil;
        const auto direction = projection._direction;
        const auto ap = projection._ap;
        const auto energy = projection._energy;
        const auto norm = _norm;
        const auto step = _step;
        const Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<int>> rows(
            exec, 0, projection._owned );
        if ( projection._multigrid )
            projection._multigrid->apply( exec, r, z, norm );
        else
            hierarchy.apply( exec, r, z, norm );
        Kokkos::parallel_for(
            "vof_pressure_direction", rows, KOKKOS_LAMBDA( int i ) {
                const Scalar previous = step().previous;
                direction( i ) = previous > 0 ? z( i ) + ( norm() / previous ) *
                                                             direction( i )
                                              : z( i );
            } );
        Kokkos::parallel_reduce(
            "vof_pressure_energy", rows,
            KOKKOS_LAMBDA( int i, Scalar& dot ) {
                ap( i ) = stencil.apply( i, direction );
                dot += direction( i ) * ap( i );
            },
            energy );
        Kokkos::parallel_reduce(
            "vof_pressure_update", rows,
            KOKKOS_LAMBDA( int i, Scalar& maximum ) {
                const Scalar denom = energy();
                const Scalar alpha =
                    denom > 0 && Kokkos::isfinite( denom ) && norm() > 0 &&
                            Kokkos::isfinite( norm() )
                        ? norm() / denom
                        : std::numeric_limits<Scalar>::infinity();
                x( i ) += alpha * direction( i );
                r( i ) -= alpha * ap( i );
                const Scalar value = step().dt * Kokkos::abs( r( i ) ) /
                                     ( h( i ) * h( i ) * h( i ) );
                maximum = Kokkos::isfinite( value )
                              ? Kokkos::max( maximum, value )
                              : std::numeric_limits<Scalar>::infinity();
            },
            Kokkos::Max<Scalar, Kokkos::CudaSpace>( _maximum ) );
    }

  private:
#if CUDART_VERSION >= 12040
    static void check( cudaError_t result )
    {
        if ( result != cudaSuccess )
            throw std::runtime_error( std::string( "CUDA pressure graph: " ) +
                                      cudaGetErrorString( result ) );
    }

    void capture( PressureProjection& projection )
    {
        // Reserve reduction storage on a private stream. Only the initial
        // capture uses this stream, subsequent launches use the solver stream.
        Kokkos::Cuda().fence( "VOF pressure coefficients" );
        if ( projection._multigrid )
            projection._multigrid->apply( _capture, projection._residual,
                                          projection._z, _norm );
        else
            hierarchy.apply( _capture, projection._residual, projection._z,
                             _norm );
        _capture.fence();
        cudaGraph_t graph = nullptr;
        check( cudaGraphCreate( &graph, 0 ) );
        const auto stream = _capture.cuda_stream();
        bool capturing = false;
        cudaGraph_t body = nullptr;
        try
        {
            cudaGraphConditionalHandle again;
            check( cudaGraphConditionalHandleCreate(
                &again, graph, 1, cudaGraphCondAssignDefault ) );
            cudaGraphNodeParams loop{};
            loop.type = cudaGraphNodeTypeConditional;
            loop.conditional.type = cudaGraphCondTypeWhile;
            loop.conditional.handle = again;
            loop.conditional.size = 1;
            cudaGraphNode_t node;
            check( cudaGraphAddNode( &node, graph, nullptr, 0, &loop ) );
            body = loop.conditional.phGraph_out[0];
            check( cudaStreamBeginCaptureToGraph(
                stream, body, nullptr, nullptr, 0,
                cudaStreamCaptureModeThreadLocal ) );
            capturing = true;
            iterate( _capture, projection );
            continueProjection<<<1, 1, 0, stream>>>( _step.data(), _norm.data(),
                                                     _maximum.data(), again );
            check( cudaGetLastError() );
            capturing = false;
            check( cudaStreamEndCapture( stream, &body ) );
            check( cudaGraphInstantiate( &_graph, graph, 0 ) );
        }
        catch ( ... )
        {
            if ( capturing )
                cudaStreamEndCapture( stream, &body );
            cudaGraphDestroy( graph );
            throw;
        }
        check( cudaGraphDestroy( graph ) );
    }
    Kokkos::Cuda _capture =
        Kokkos::Experimental::partition_space( Kokkos::Cuda(), 1 ).front();
#endif
    bool _cuda_graph;
    cudaGraphExec_t _graph = nullptr;
    Kokkos::View<PressureIteration> _step{ "pressure_iteration" };
    Kokkos::View<PressureIteration, Kokkos::CudaHostPinnedSpace> _host{
        "pressure_status" };
    Kokkos::View<Scalar> _norm{ "pressure_norm" },
        _maximum{ "pressure_divergence" };
};

} // namespace vof
} // namespace heliosk
#endif // end HELIOSK_VOF_PRESSURE_CYCLE_HPP
