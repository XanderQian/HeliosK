//---------------------------------------------------------------------------//
/*!
  \file hypre_solver.cpp
  \brief Assemble composite cell fluxes and solve with HYPRE PCG and BoomerAMG.
*/
#include "linear_solver/hypre_solver.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include <HYPRE_parcsr_mv.h>
#include <HYPRE_utilities.h>

namespace heliosk
{
namespace linear
{
//---------------------------------------------------------------------------//
static void checkHypre( HYPRE_Int status )
{
    if ( !status )
        return;
    char description[256]{};
    HYPRE_DescribeError( status, description );
    HYPRE_ClearAllErrors();
    throw std::runtime_error( std::string( "HYPRE " ) + description );
}

//---------------------------------------------------------------------------//
void HypreSolver::Vector::bind( MPI_Comm comm, HYPRE_BigInt first,
                                const Values& x )
{
    values = x;
    checkHypre( HYPRE_IJVectorCreate( comm, first,
                                      first + x.extent_int( 0 ) - 1, &ij ) );
    checkHypre( HYPRE_IJVectorSetObjectType( ij, HYPRE_PARCSR ) );
    checkHypre( HYPRE_IJVectorInitializeShell( ij ) );
    checkHypre( HYPRE_IJVectorSetData( ij, x.data() ) );
    void* object = nullptr;
    checkHypre( HYPRE_IJVectorGetObject( ij, &object ) );
    par = static_cast<HYPRE_ParVector>( object );
    // Initialize the local vector strides after attaching external storage.
    checkHypre( HYPRE_ParVectorInitialize( par ) );
}

//---------------------------------------------------------------------------//
HypreSolver::Vector::~Vector()
{
    if ( ij )
        HYPRE_IJVectorDestroy( ij );
}

//---------------------------------------------------------------------------//
HypreSolver::~HypreSolver()
{
    if ( _pcg )
        HYPRE_ParCSRPCGDestroy( _pcg );
    if ( _amg )
        HYPRE_BoomerAMGDestroy( _amg );
    if ( _matrix )
        HYPRE_IJMatrixDestroy( _matrix );
}

//---------------------------------------------------------------------------//
HypreSolver::HypreSolver( MPI_Comm comm, long long first, long long total,
                          const Neighbors::host_mirror_type& neighbor,
                          const std::vector<CoarseFace>& transitions,
                          const std::vector<long long>& remote_cells,
                          const Values& residual )
    : HypreSolver()
{
    if ( total > std::numeric_limits<HYPRE_BigInt>::max() )
        throw std::overflow_error(
            "Cell count exceeds HYPRE global index range" );
    if ( !HYPRE_Initialized() )
    {
        checkHypre( HYPRE_Initialize() );
        Kokkos::push_finalize_hook( [] { HYPRE_Finalize(); } );
#ifdef KOKKOS_ENABLE_CUDA
        checkHypre( HYPRE_DeviceInitialize() );
        checkHypre( HYPRE_SetMemoryLocation( HYPRE_MEMORY_DEVICE ) );
        checkHypre( HYPRE_SetExecutionPolicy( HYPRE_EXEC_DEVICE ) );
#endif
    }

    const int n = neighbor.extent_int( 0 );
    const HYPRE_BigInt last = first + n - 1;
    checkHypre(
        HYPRE_IJMatrixCreate( comm, first, last, first, last, &_matrix ) );
    checkHypre( HYPRE_IJMatrixSetObjectType( _matrix, HYPRE_PARCSR ) );
    _rows = Kokkos::View<HYPRE_BigInt*>( "global_cells", n );
    _counts = Kokkos::View<int*>( "row_sizes", n );
    _offsets = Kokkos::View<int*>( "row_offsets", n );
    auto rows = Kokkos::create_mirror_view( _rows );
    auto counts = Kokkos::create_mirror_view( _counts );
    auto offsets = Kokkos::create_mirror_view( _offsets );
    std::vector<int> cells;
    cells.reserve( 7 * static_cast<std::size_t>( n ) );
    for ( int i = 0; i < n; ++i )
    {
        rows( i ) = first + i;
        const auto begin = cells.size();
        cells.push_back( i );
        // Several coarse faces or periodic images can share a column.
        auto insert = [&]( int cell )
        {
            if ( std::find( cells.begin() + begin, cells.end(), cell ) ==
                 cells.end() )
                cells.push_back( cell );
        };
        for ( int f = 0; f < 6; ++f )
        {
            const int j = neighbor( i, f );
            if ( j > 0 )
                insert( j - 1 );
            else if ( j < 0 )
            {
                const auto& face = transitions[-j - 1];
                insert( face.a );
                for ( int b : face.b )
                    insert( b );
            }
        }
        if ( cells.size() > std::numeric_limits<int>::max() )
            throw std::overflow_error(
                "HYPRE local nonzero count exceeds index range" );
        offsets( i ) = begin;
        counts( i ) = cells.size() - begin;
    }
    _columns = Kokkos::View<HYPRE_BigInt*>( "global_columns", cells.size() );
    _remote_cells =
        Kokkos::View<HYPRE_BigInt*>( "remote_cells", remote_cells.size() );
    _coefficients = Values( "matrix_coefficients", cells.size() );
    auto columns = Kokkos::create_mirror_view( _columns );
    auto remote = Kokkos::create_mirror_view( _remote_cells );
    for ( std::size_t j = 0; j < remote_cells.size(); ++j )
        remote( j ) = remote_cells[j];
    for ( std::size_t k = 0; k < cells.size(); ++k )
    {
        const int j = cells[k];
        columns( k ) = j < n ? first + j : remote_cells[j - n];
    }
    Kokkos::deep_copy( _rows, rows );
    Kokkos::deep_copy( _counts, counts );
    Kokkos::deep_copy( _offsets, offsets );
    Kokkos::deep_copy( _columns, columns );
    Kokkos::deep_copy( _remote_cells, remote );
    if ( n )
        checkHypre( HYPRE_IJMatrixSetRowSizes( _matrix, counts.data() ) );
    _rhs.bind( comm, first, residual );
    _solution.bind( comm, first, Values( "elliptic_correction", n ) );

    checkHypre( HYPRE_BoomerAMGCreate( &_amg ) );
    checkHypre( HYPRE_BoomerAMGSetMaxIter( _amg, 1 ) );
    checkHypre( HYPRE_BoomerAMGSetTol( _amg, 0 ) );
    checkHypre( HYPRE_BoomerAMGSetCoarsenType( _amg, 8 ) ); // PMIS
    checkHypre( HYPRE_BoomerAMGSetInterpType( _amg, 6 ) );
    checkHypre( HYPRE_BoomerAMGSetRelaxType( _amg, 18 ) ); // l1-Jacobi
    checkHypre( HYPRE_BoomerAMGSetRelaxOrder( _amg, 0 ) );
    // The constant mode is free for periodic and pure Neumann problems.
    // A one-cell coarse operator is then zero up to roundoff, which can
    // even change its sign. Keep several rows and use coarse relaxation.
    checkHypre( HYPRE_BoomerAMGSetMinCoarseSize( _amg, 4 ) );
    checkHypre( HYPRE_BoomerAMGSetCycleRelaxType( _amg, 18, 3 ) );
    checkHypre( HYPRE_ParCSRPCGCreate( comm, &_pcg ) );
    checkHypre( HYPRE_ParCSRPCGSetTwoNorm( _pcg, 1 ) );
    checkHypre( HYPRE_ParCSRPCGSetTol( _pcg, 0 ) );
    checkHypre( HYPRE_ParCSRPCGSetPrecond( _pcg, HYPRE_BoomerAMGSolve,
                                           HYPRE_BoomerAMGSetup, _amg ) );
}

//---------------------------------------------------------------------------//
int HypreSolver::solve( const EllipticOperator& op, Scalar absolute_tolerance,
                        int max_iterations )
{
    const auto offsets = _offsets;
    const auto counts = _counts;
    const auto rows = _rows;
    const auto columns = _columns;
    const auto remote = _remote_cells;
    const auto a = _coefficients;
    const int n = _rows.extent_int( 0 );
    Kokkos::parallel_for(
        "composite_matrix", n, KOKKOS_LAMBDA( int i ) {
            const int begin = offsets( i );
            const int end = begin + counts( i );
            a( begin ) = op.reaction.data() ? op.reaction( i ) : 0;
            for ( int k = begin + 1; k < end; ++k )
                a( k ) = 0;
            auto add = [&]( int j, Scalar value )
            {
                const auto column = j < n ? rows( j ) : remote( j - n );
                for ( int k = begin; k < end; ++k )
                    if ( columns( k ) == column )
                    {
                        a( k ) += value;
                        return;
                    }
            };
            for ( int f = 0; f < 6; ++f )
            {
                const int other = op.adjacent( i, f );
                const Scalar w = op.weight( i, f );
                if ( other < 0 )
                {
                    const auto& face = op.transition( -other - 1 );
                    add( face.a, w );
                    for ( int b : face.b )
                        add( b, -0.25 * w );
                }
                else
                {
                    a( begin ) += w;
                    if ( other > 0 )
                        add( other - 1, -w );
                }
            }
        } );
    Kokkos::deep_copy( _solution.values, Scalar( 0 ) );
    Kokkos::fence( "HYPRE reads the composite matrix and residual" );
    checkHypre( HYPRE_IJMatrixInitialize( _matrix ) );
    if ( n )
        checkHypre( HYPRE_IJMatrixSetValues( _matrix, n, counts.data(),
                                             _rows.data(), _columns.data(),
                                             a.data() ) );
    checkHypre( HYPRE_IJMatrixAssemble( _matrix ) );
    void* object = nullptr;
    checkHypre( HYPRE_IJMatrixGetObject( _matrix, &object ) );
    const auto matrix = static_cast<HYPRE_ParCSRMatrix>( object );
    checkHypre( HYPRE_ParCSRPCGSetAbsoluteTol( _pcg, absolute_tolerance ) );
    checkHypre( HYPRE_ParCSRPCGSetMaxIter( _pcg, max_iterations ) );
    checkHypre( HYPRE_ParCSRPCGSetup( _pcg, matrix, _rhs.par, _solution.par ) );
    const auto status =
        HYPRE_ParCSRPCGSolve( _pcg, matrix, _rhs.par, _solution.par );
    // The projection checks the true divergence even at the iteration cap.
    if ( status & HYPRE_ERROR_CONV )
        HYPRE_ClearError( HYPRE_ERROR_CONV );
    checkHypre( status & ~HYPRE_ERROR_CONV );
    HYPRE_Int iterations = 0;
    checkHypre( HYPRE_ParCSRPCGGetNumIterations( _pcg, &iterations ) );
#ifdef KOKKOS_ENABLE_CUDA
    // HYPRE and Kokkos may use different CUDA streams.
    const auto result = cudaDeviceSynchronize();
    if ( result != cudaSuccess )
        throw std::runtime_error( std::string( "HYPRE CUDA " ) +
                                  cudaGetErrorString( result ) );
#endif
    return iterations;
}
} // namespace linear
} // namespace heliosk
