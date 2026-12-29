//---------------------------------------------------------------------------//
/*!
  \file conjugate_gradient_graph.hpp
  \brief Device-controlled PCG iteration for a fixed single-GPU hierarchy.
*/
#ifndef HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_GRAPH_HPP
#define HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_GRAPH_HPP

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "linear_solver/conjugate_gradient.hpp"
#include "linear_solver/multigrid.hpp"

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
struct KrylovIteration
{
    Scalar previous, error, tolerance;
    int count, limit;
};

static __global__ void
continueKrylovIteration( KrylovIteration* step, const Scalar* norm,
                         const Scalar* maximum,
                         cudaGraphConditionalHandle again )
{
    step->previous = *norm;
    step->error = *maximum;
    ++step->count;
    cudaGraphSetConditional( again, isfinite( *maximum ) &&
                                        *maximum > step->tolerance &&
                                        step->count < step->limit );
}

//---------------------------------------------------------------------------//
/*!
  \brief Reuse the same device loop across right hand sides on one mesh.

  The hierarchy and the fine-grid operator update their coefficients in
  place. Only a candidate convergence or breakdown returns to the host.
  Each restart uses the true residual and the remaining iteration budget.
*/
class ConjugateGradientGraph
{
  public:
    ConjugateGradientGraph() = default;
    ConjugateGradientGraph( const ConjugateGradientGraph& ) = delete;
    ConjugateGradientGraph& operator=( const ConjugateGradientGraph& ) = delete;

    ~ConjugateGradientGraph()
    {
        if ( _graph )
            cudaGraphExecDestroy( _graph );
    }

    template <class Hierarchy, class Operator, class Measure, class Refresh>
    int solve( const Hierarchy& hierarchy, Operator matrix, Measure measure,
               const Values& x, const Values& r, const Values& z,
               const Values& p, const Values& ap, Scalar& error,
               Scalar tolerance, int limit, Refresh refresh )
    {
        if ( error <= tolerance )
            return 0;
        const Kokkos::Cuda exec;
        if ( !_graph )
        {
            exec.fence( "PCG initial coefficients" );
            // Reserve reduction storage before capture. Keep the execution
            // space alive for the lifetime of the captured scratch storage.
            innerProduct( _capture, r, r );
            _capture.fence();
            capture(
                [&]()
                {
                    hierarchy.apply( _capture, r, z );
                    innerProduct( _capture, r, z );
                    iterate( matrix, measure, x, r, z, p, ap );
                } );
        }
        _host() = { 0, error, tolerance, 0, limit };
        while ( _host().count < limit && std::isfinite( error ) )
        {
            _host().previous = 0;
            Kokkos::deep_copy( exec, _step, _host );
            check( cudaGraphLaunch( _graph, exec.cuda_stream() ) );
            Kokkos::deep_copy( exec, _host, _step );
            exec.fence( "PCG convergence" );
            error = _host().error;
            if ( !( error <= tolerance ) )
                break;
            error = refresh();
            if ( error <= tolerance )
                return _host().count;
        }
        return -1;
    }

    // NVCC requires public enclosing functions for extended device lambdas.
    using Range = Kokkos::RangePolicy<Kokkos::Cuda, Kokkos::IndexType<int>>;
    void innerProduct( const Kokkos::Cuda& exec, const Values& r,
                       const Values& z )
    {
        Kokkos::parallel_reduce(
            "pcg_preconditioned_norm", Range( exec, 0, r.extent_int( 0 ) ),
            KOKKOS_LAMBDA( int i, Scalar& dot ) { dot += r( i ) * z( i ); },
            _norm );
    }

    template <class Operator, class Measure>
    void iterate( Operator matrix, Measure measure, const Values& x,
                  const Values& r, const Values& z, const Values& p,
                  const Values& ap )
    {
        const Range rows( _capture, 0, r.extent_int( 0 ) );
        const auto step = _step;
        const auto norm = _norm, energy = _energy;
        Kokkos::parallel_for(
            "pcg_direction", rows, KOKKOS_LAMBDA( int i ) {
                const Scalar previous = step().previous;
                const Scalar beta = previous > 0 ? norm() / previous : 0;
                ConjugateDirection{ p, z, beta }( i );
            } );
        Kokkos::parallel_reduce(
            "pcg_energy", rows,
            KOKKOS_LAMBDA( int i, Scalar& dot ) {
                ap( i ) = matrix.apply( i, p );
                dot += p( i ) * ap( i );
            },
            energy );
        Kokkos::parallel_reduce(
            "pcg_update", rows,
            KOKKOS_LAMBDA( int i, Scalar& peak ) {
                const Scalar den = energy(), rz = norm();
                if ( !( den > 0 && rz > 0 && Kokkos::isfinite( den ) &&
                        Kokkos::isfinite( rz ) ) )
                {
                    peak = std::numeric_limits<Scalar>::infinity();
                    return;
                }
                ConjugateStep<Measure>{ x, r, p, ap, rz / den, measure }(
                    i, peak );
            },
            Kokkos::Max<Scalar, Kokkos::CudaSpace>( _maximum ) );
    }

  private:
    static void check( cudaError_t result )
    {
        if ( result != cudaSuccess )
            throw std::runtime_error( std::string( "CUDA PCG graph: " ) +
                                      cudaGetErrorString( result ) );
    }

    template <class Iterate>
    void capture( Iterate iterate )
    {
        const auto stream = _capture.cuda_stream();
        cudaGraph_t graph = nullptr, body = nullptr;
        check( cudaGraphCreate( &graph, 0 ) );
        bool capturing = false;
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
            iterate();
            continueKrylovIteration<<<1, 1, 0, stream>>>(
                _step.data(), _norm.data(), _maximum.data(), again );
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
    cudaGraphExec_t _graph = nullptr;
    Kokkos::View<KrylovIteration> _step{ "krylov_iteration" };
    Kokkos::View<KrylovIteration, Kokkos::CudaHostPinnedSpace> _host{
        "krylov_status" };
    Kokkos::View<Scalar> _norm{ "pcg_norm" }, _energy{ "pcg_energy" },
        _maximum{ "pcg_residual" };
};

} // namespace linear
} // namespace heliosk

#endif // end HELIOSK_LINEAR_SOLVER_CONJUGATE_GRADIENT_GRAPH_HPP
