//---------------------------------------------------------------------------//
/*!
  \file pressure_projection.hpp
  \brief Distributed variable-density projection on a 3-D block octree.
*/
#ifndef HELIOSK_VOF_PRESSURE_PROJECTION_HPP
#define HELIOSK_VOF_PRESSURE_PROJECTION_HPP

#include <array>
#include <limits>
#include <memory>
#include <vector>

#include "linear_solver/elliptic_operator.hpp"
#include "vof/mixture_fields.hpp"

namespace heliosk
{
namespace linear
{
class DistributedMultigrid;
class OctreeMultigrid;
} // namespace linear
namespace vof
{

//---------------------------------------------------------------------------//
/*!
  \brief Choose curvature for the capillary pressure jump at a single face.

  A resolved cut takes precedence over roundoff traces. Keep the original
  jump in C, including on tiny cuts. If a face coincides with a phase jump
  the neighbouring pure cells carry one-sided height estimates. Zero is a
  valid curvature, in particular on a planar sheet.
*/
KOKKOS_INLINE_FUNCTION Scalar faceCurvature( Scalar a, Scalar b, Scalar ka,
                                             Scalar kb )
{
    const bool left = resolvedCut( a ), right = resolvedCut( b );
    if ( left != right )
        return left ? ka : kb;
    const bool cut_a = a > 0 && a < 1, cut_b = b > 0 && b < 1;
    if ( cut_a != cut_b )
        return cut_a ? ka : kb;
    return 0.5 * ( ka + kb );
}

//---------------------------------------------------------------------------//
/*!
  \brief Composite finite-volume projection for cubic cells on the leaf octree.

  A pressure degree of freedom resides on each leaf cell. An interior face
  couples its two cells. At a level change a single coarse face couples to
  the area mean of its four fine neighbours. The transpose distributes the
  integrated pressure force to these neighbours. This gives a symmetric
  operator, annihilates linear tangential pressure slopes and avoids applying
  a nonlinear AMR limiter to the iterates of the elliptic solver.

  Only adjacent off-rank cells are exchanged. Rebuild after each regrid.
*/
class PressureProjection
{
  public:
    // CUDA extended lambdas require publicly accessible captured types.
    using Values = linear::Values;
    using Index = std::array<int, 3>;
    using Neighbors = linear::Neighbors;
    using Weights = linear::Weights;
    using CoarseFace = linear::CoarseFace;
    using Stencil = linear::EllipticOperator;
    static constexpr bool host =
        Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                                   Kokkos::HostSpace>::accessible;

    struct Block
    {
        int size, ny, nz, ng;

        KOKKOS_INLINE_FUNCTION Kokkos::Array<int, 3> cellIndex( int i ) const
        {
            return { ng + ( i % size ) / ( ny * nz ), ng + i / nz % ny,
                     ng + i % nz };
        }
    };

    struct Mixture
    {
        Values c, rho, kappa;
        Kokkos::Array<Values, 3> u;

        KOKKOS_INLINE_FUNCTION Scalar jump( int a, int b, Scalar scale ) const
        {
            if ( scale == 0 || c( a ) == c( b ) )
                return 0;
            return scale *
                   faceCurvature( c( a ), c( b ), kappa( a ), kappa( b ) ) *
                   ( c( b ) - c( a ) );
        }
    };

    explicit PressureProjection( const Mesh& mesh,
                                 linear::MultigridOptions options = {} );
    ~PressureProjection();
    //-----------------------------------------------------------------------//
    /*!
      \brief Project the tentative momentum and form transport velocities.
      \param pressure Physical pressure, volume-mean gauge, also initial guess.
      \param curvature Initialized on all owned cells when sigma is nonzero.
      \param tolerance Upper bound on max(abs(dt * div(u_face))).
      \return Number of Krylov iterations. Throws before writing unconverged
      fields.
    */
    int project( MixtureState& state, Cells<1>& pressure, Cells<1>& curvature,
                 Faces<1>& velocity, const PhaseProperties& properties,
                 Scalar dt, Scalar tolerance, int max_iterations );

    // NVCC requires public enclosing methods for extended device lambdas.
    template <bool Correct>
    void projectFaces( MixtureState& state, Cells<1>& pressure,
                       Faces<1>& velocity, Scalar dt, Scalar capillary );

  private:
    int offset( const Index& s ) const
    {
        return ( s[0] * _n[1] + s[1] ) * _n[2] + s[2];
    }

    //-----------------------------------------------------------------------//
    //! Assemble shared faces from Cabana's replicated block topology only.
    void connectBlocks( Neighbors::host_mirror_type& neighbor,
                        std::vector<Scalar>& widths,
                        std::vector<CoarseFace>& transitions );

    void exchange( const Values& x );

    Scalar sum( Scalar local ) const;

    //! Preserve the symmetric block Gauss-Seidel preconditioner on the CPU.
    Scalar gaussSeidel() const;

  public:
    //! Maximum dimensionless divergence of the projected face field.
    struct Defect
    {
        Scalar maximum = 0;

        KOKKOS_INLINE_FUNCTION void operator+=( const Defect& other )
        {
            maximum = Kokkos::max( maximum, other.maximum );
        }

        KOKKOS_INLINE_FUNCTION void add( Scalar r, Scalar h, Scalar dt )
        {
            const Scalar value = dt * Kokkos::abs( r ) / ( h * h * h );
            maximum = Kokkos::isfinite( value )
                          ? Kokkos::max( maximum, value )
                          : std::numeric_limits<Scalar>::infinity();
        }
    };

  private:
    void globalMaximum( Defect& defect ) const;

  public:
    // NVCC requires public enclosing methods for extended device lambdas.
    //! Fix the volume-mean gauge and recompute the true residual before exit.
    Defect residual( Scalar dt );

    int solve( Scalar dt, Scalar tolerance, int max_iterations );

  private:
#ifdef KOKKOS_ENABLE_CUDA
    friend class PressureCycle;
    std::unique_ptr<class PressureCycle> _cycle;
#else
    std::unique_ptr<linear::DistributedMultigrid> _distributed;
#endif
    std::unique_ptr<linear::OctreeMultigrid> _multigrid;
    std::shared_ptr<Mesh::GlobalGrid> _grid;
    MPI_Comm _comm;
    Index _n;
    int _size, _owned;
    Block _block;
    Scalar _volume = 0;
    Stencil _stencil;
    Mixture _mixture;
    Values _h, _impulse, _rhs, _diagonal, _residual, _direction, _ap, _z;
    Kokkos::View<Scalar> _energy{ "pressure_energy" };
    std::vector<int> _imports, _exports, _begin_import, _begin_export, _ghost,
        _source;
    std::vector<Scalar> _outgoing, _incoming;
};

} // namespace vof
} // namespace heliosk

#endif // end HELIOSK_VOF_PRESSURE_PROJECTION_HPP
