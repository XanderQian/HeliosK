#ifndef HELIOSK_IO_WRITE_POLICY_HPP
#define HELIOSK_IO_WRITE_POLICY_HPP

#include <concepts>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "model/model.hpp"
#include "types.hpp"

namespace heliosk
{
namespace io
{

//---------------------------------------------------------------------------//
/*!
  \file write_policy.hpp
  \brief Compile-time plotfile variable-selection policies.

  Separates "which physical diagnostics are written" from both the solver and
  the file format:

    - Atomic diagnostic functors satisfy OutputField<F, Model>;
    - Policies (Conservative, Primitive, UserDefined<Model, Fields...>)
      satisfy OutputPolicy<Policy, Model> and evaluate Q_i = Policy( U_i )
      point-wise on owned cells without touching conservative evolution data
      or requiring ghost stencils.
*/
template <class S, class M>
concept SoundSpeedClosure =
    model::PhysicalModel<M> &&
    requires( const Scalar* P, const typename M::Params& params ) {
        { S::evaluate( P, params ) } -> std::same_as<Scalar>;
    };

namespace fields
{

template <model::PhysicalModel M, int Component>
    requires( Component >= 0 && Component < M::ncons() )
struct ConservativeComponent
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = false;

    static std::string name() { return M::conservativeVarNames()[Component]; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar* U, const Scalar*, const Params& ) noexcept
    {
        return U[Component];
    }
};

template <model::PhysicalModel M, int Component>
    requires( Component >= 0 && Component < M::nprim() )
struct PrimitiveComponent
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name() { return M::primitiveVarNames()[Component]; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& ) noexcept
    {
        return P[Component];
    }
};

template <model::PhysicalModel M>
struct Density
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name() { return "rho"; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& ) noexcept
    {
        return M::getDensity( P );
    }
};

template <model::PhysicalModel M, std::size_t Dir>
    requires( Dir < Dim )
struct Velocity
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name()
    {
        constexpr const char* labels[3] = { "u", "v", "w" };
        return labels[Dir];
    }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& ) noexcept
    {
        return P[M::PIdx::u + Dir];
    }
};

template <model::PhysicalModel M>
struct Pressure
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name() { return "p"; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& ) noexcept
    {
        return P[M::PIdx::p];
    }
};

template <model::PhysicalModel M, class S>
    requires SoundSpeedClosure<S, M>
struct SoundSpeed
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name() { return "sound_speed"; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& params ) noexcept
    {
        return S::evaluate( P, params );
    }
};

template <model::PhysicalModel M, class S>
    requires SoundSpeedClosure<S, M>
struct Mach
{
    using ModelType = M;
    using Params = typename M::Params;
    static constexpr bool needs_primitive = true;

    static std::string name() { return "Mach"; }

    KOKKOS_INLINE_FUNCTION static Scalar
    evaluate( const Scalar*, const Scalar* P, const Params& params ) noexcept
    {
        Scalar speed_sq = 0.0;
        for ( std::size_t d = 0; d < Dim; ++d )
            speed_sq += P[M::PIdx::u + d] * P[M::PIdx::u + d];
        return Kokkos::sqrt( speed_sq ) / S::evaluate( P, params );
    }
};

} // namespace fields

//---------------------------------------------------------------------------//
template <class F, class M>
concept OutputField = std::same_as<typename F::ModelType, M> &&
                      std::same_as<typename F::Params, typename M::Params> &&
                      requires( const Scalar* U, const Scalar* P,
                                const typename M::Params& params ) {
                          typename std::bool_constant<F::needs_primitive>;
                          { F::name() } -> std::same_as<std::string>;
                          {
                              F::evaluate( U, P, params )
                          } -> std::same_as<Scalar>;
                      };

//---------------------------------------------------------------------------//
//! Custom bundle of OutputField diagnostics sharing a single consToPrim call.
template <model::PhysicalModel M, class... Fields>
    requires( sizeof...( Fields ) > 0 && ( OutputField<Fields, M> && ... ) )
struct UserDefined
{
    using ModelType = M;
    using Params = typename M::Params;

    static constexpr bool needs_primitive = ( Fields::needs_primitive || ... );

    KOKKOS_INLINE_FUNCTION static constexpr int ncomp() noexcept
    {
        return static_cast<int>( sizeof...( Fields ) );
    }

    static std::vector<std::string> names() { return { Fields::name()... }; }

    template <std::size_t... I>
    KOKKOS_INLINE_FUNCTION static void
    evaluateFields( const Scalar* U, const Scalar* P, Scalar* out,
                    const Params& params, std::index_sequence<I...> ) noexcept
    {
        ( ( out[I] = Fields::evaluate( U, P, params ) ), ... );
    }

    KOKKOS_INLINE_FUNCTION static void evaluate( const Scalar* U, Scalar* out,
                                                 const Params& params ) noexcept
    {
        Scalar P[M::nprim()]{};
        if constexpr ( needs_primitive )
            M::consToPrim( U, P, params );
        evaluateFields( U, P, out, params,
                        std::index_sequence_for<Fields...>{} );
    }
};

//---------------------------------------------------------------------------//
//! Output all conservative state components verbatim.
template <model::PhysicalModel M>
struct Conservative
{
    using ModelType = M;
    using Params = typename M::Params;

    KOKKOS_INLINE_FUNCTION static constexpr int ncomp() noexcept
    {
        return M::ncons();
    }

    static std::vector<std::string> names()
    {
        return M::conservativeVarNames();
    }

    KOKKOS_INLINE_FUNCTION static void evaluate( const Scalar* U, Scalar* out,
                                                 const Params& ) noexcept
    {
        for ( int n = 0; n < ncomp(); ++n )
            out[n] = U[n];
    }
};

//---------------------------------------------------------------------------//
//! Output all primitive state components P(U).
template <model::PhysicalModel M>
struct Primitive
{
    using ModelType = M;
    using Params = typename M::Params;

    KOKKOS_INLINE_FUNCTION static constexpr int ncomp() noexcept
    {
        return M::nprim();
    }

    static std::vector<std::string> names() { return M::primitiveVarNames(); }

    KOKKOS_INLINE_FUNCTION static void evaluate( const Scalar* U, Scalar* out,
                                                 const Params& params ) noexcept
    {
        M::consToPrim( U, out, params );
    }
};

//---------------------------------------------------------------------------//
//! Preset diagnostic bundle: density, pressure, sound speed, and Mach number.
template <model::PhysicalModel M, class S>
    requires SoundSpeedClosure<S, M>
using Debug = UserDefined<M, fields::Density<M>, fields::Pressure<M>,
                          fields::SoundSpeed<M, S>, fields::Mach<M, S>>;

//---------------------------------------------------------------------------//
template <class W, class M>
concept OutputPolicy =
    model::PhysicalModel<M> && std::same_as<typename W::ModelType, M> &&
    std::same_as<typename W::Params, typename M::Params> &&
    requires( const Scalar* U, Scalar* out, const typename M::Params& params ) {
        typename std::integral_constant<int, W::ncomp()>;
        requires( W::ncomp() > 0 );
        { W::names() } -> std::same_as<std::vector<std::string>>;
        { W::evaluate( U, out, params ) } -> std::same_as<void>;
    };

//---------------------------------------------------------------------------//
/*!
  \brief Sample WritePolicy on owned cells into an unghosted LayoutLeft buffer.

  LayoutLeft places spatial index i fastest in memory for each block/component
  slice subview( ..., ALL, ALL, [ALL,] comp, block ), matching Silo's
  zone-centered Fortran-order array layout while stripping ghost layers in a
  single pass.
*/
template <class Policy, class FieldType>
    requires OutputPolicy<Policy, typename Policy::ModelType>
auto sampleOwnedOutput( const FieldType& state,
                        const typename Policy::Params& params )
    // nvcc forbids an extended device lambda inside a function with deduced
    // return type, so the view type is spelled out explicitly here.
    -> std::conditional_t<FieldType::num_space_dim == 3,
                          Kokkos::View<Scalar*****, Kokkos::LayoutLeft,
                                       typename FieldType::memory_space>,
                          Kokkos::View<Scalar****, Kokkos::LayoutLeft,
                                       typename FieldType::memory_space>>
{
    using M = typename Policy::ModelType;
    using exec_space = typename FieldType::execution_space;
    using mem_space = typename FieldType::memory_space;
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = M::ncons();
    constexpr int nout = Policy::ncomp();

    static_assert( FieldType::num_components == ncons,
                   "sampleOwnedOutput: state component count mismatch" );

    auto owned = state.layout()->localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto u_view = state.view();

    if constexpr ( NSD == 3 )
    {
        const long nblocks = owned.extent( 0 );
        const long nx = owned.extent( 1 );
        const long ny = owned.extent( 2 );
        const long nz = owned.extent( 3 );
        const long i0 = owned.min( 1 );
        const long j0 = owned.min( 2 );
        const long k0 = owned.min( 3 );

        Kokkos::View<Scalar*****, Kokkos::LayoutLeft, mem_space> out(
            Kokkos::ViewAllocateWithoutInitializing( "sampled_output" ), nx, ny,
            nz, nout, nblocks );

        if ( nblocks > 0 )
        {
            using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<4>,
                                                   Kokkos::IndexType<long>>;
            Kokkos::parallel_for(
                "io_sample_owned",
                policy_t( { 0, 0, 0, 0 }, { nblocks, nx, ny, nz } ),
                KOKKOS_LAMBDA( const long b, const long ii, const long jj,
                               const long kk ) {
                    Scalar U[ncons];
                    Scalar Q[nout];
                    for ( int m = 0; m < ncons; ++m )
                        U[m] = u_view( b, i0 + ii, j0 + jj, k0 + kk, m );
                    Policy::evaluate( U, Q, params );
                    for ( int n = 0; n < nout; ++n )
                        out( ii, jj, kk, n, b ) = Q[n];
                } );
            Kokkos::fence();
        }
        return out;
    }
    else
    {
        const long nblocks = owned.extent( 0 );
        const long nx = owned.extent( 1 );
        const long ny = owned.extent( 2 );
        const long i0 = owned.min( 1 );
        const long j0 = owned.min( 2 );

        Kokkos::View<Scalar****, Kokkos::LayoutLeft, mem_space> out(
            Kokkos::ViewAllocateWithoutInitializing( "sampled_output" ), nx, ny,
            nout, nblocks );

        if ( nblocks > 0 )
        {
            using policy_t = Kokkos::MDRangePolicy<exec_space, Kokkos::Rank<3>,
                                                   Kokkos::IndexType<long>>;
            Kokkos::parallel_for(
                "io_sample_owned", policy_t( { 0, 0, 0 }, { nblocks, nx, ny } ),
                KOKKOS_LAMBDA( const long b, const long ii, const long jj ) {
                    Scalar U[ncons];
                    Scalar Q[nout];
                    for ( int m = 0; m < ncons; ++m )
                        U[m] = u_view( b, i0 + ii, j0 + jj, m );
                    Policy::evaluate( U, Q, params );
                    for ( int n = 0; n < nout; ++n )
                        out( ii, jj, n, b ) = Q[n];
                } );
            Kokkos::fence();
        }
        return out;
    }
}

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_WRITE_POLICY_HPP
