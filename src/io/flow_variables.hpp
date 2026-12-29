//---------------------------------------------------------------------------//
/*!
  \file flow_variables.hpp
  \brief Compile-time plotfile variable-selection policies.

  Separates "which physical diagnostics are written" from both the solver and
  the file format:

    - Atomic diagnostic functors satisfy OutputField<F, Model>;
    - Policies (Conservative, Primitive, SelectedVariables<Model, Fields...>)
      satisfy OutputPolicy<Policy, Model> and evaluate Q_i = Policy( U_i )
      point-wise on owned cells without touching conservative evolution data
      or requiring ghost stencils.
*/
#ifndef HELIOSK_IO_FLOW_VARIABLES_HPP
#define HELIOSK_IO_FLOW_VARIABLES_HPP

#include <concepts>
#include <string>
#include <type_traits>
#include <vector>

#include <Cabana_Grid.hpp>
#include <Kokkos_Core.hpp>

#include "hydro/acoustics/sound_speed.hpp"
#include "math/precision.hpp"
#include "mesh/field.hpp"
#include "model/conservation_laws.hpp"

namespace heliosk
{
namespace io
{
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
        return P[M::PrimitiveIndex::u + Dir];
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
        return P[M::PrimitiveIndex::p];
    }
};

template <model::PhysicalModel M, class S>
    requires hydro::SoundSpeedClosure<S, M>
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
    requires hydro::SoundSpeedClosure<S, M>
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
            speed_sq +=
                P[M::PrimitiveIndex::u + d] * P[M::PrimitiveIndex::u + d];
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
struct SelectedVariables
{
    using ModelType = M;
    using Params = typename M::Params;

    static constexpr bool needs_primitive = ( Fields::needs_primitive || ... );

    KOKKOS_INLINE_FUNCTION static constexpr int ncomp() noexcept
    {
        return static_cast<int>( sizeof...( Fields ) );
    }

    static std::vector<std::string> names() { return { Fields::name()... }; }

    KOKKOS_INLINE_FUNCTION static void evaluate( const Scalar* U, Scalar* out,
                                                 const Params& params ) noexcept
    {
        Scalar P[M::nprim()]{};
        if constexpr ( needs_primitive )
            M::consToPrim( U, P, params );
        ( ( *out++ = Fields::evaluate( U, P, params ) ), ... );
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
//! Single-fluid equilibrium diagnostics. The vapor fraction is a result of
//! the Maxwell construction, never a transported volume fraction.
template <model::PhysicalModel M>
    requires model::eos::Tabulated<typename M::EOSType>
struct Equilibrium
{
    using ModelType = M;
    using Params = typename M::Params;
    using EOS = typename M::EOSType;

    KOKKOS_INLINE_FUNCTION static constexpr int ncomp() noexcept
    {
        return M::nprim() + 3;
    }

    static std::vector<std::string> names()
    {
        auto names = M::primitiveVarNames();
        names.insert( names.end(),
                      { "rho_e", "sound_speed", "vapor_mass_fraction" } );
        return names;
    }

    KOKKOS_INLINE_FUNCTION static void evaluate( const Scalar* U, Scalar* out,
                                                 const Params& params ) noexcept
    {
        M::consToPrim( U, out, params );
        using C = typename M::ConservedIndex;
        const Scalar rho = U[C::rho];
        Scalar internal = U[C::E];
        for ( std::size_t d = 0; d < Dim; ++d )
            internal -= 0.5 * U[C::rhou + d] * out[M::PrimitiveIndex::u + d];
        const Scalar t = EOS::temperature( rho, internal, params );
        out[M::nprim()] = internal;
        out[M::nprim() + 1] = Kokkos::sqrt(
            EOS::soundSpeedSquaredAtTemperature( rho, t, params ) );
        out[M::nprim() + 2] = EOS::vaporFraction( rho, t, params );
    }
};

//---------------------------------------------------------------------------//
//! Preset diagnostic bundle: density, pressure, sound speed, and Mach number.
template <model::PhysicalModel M, class S>
    requires hydro::SoundSpeedClosure<S, M>
using AcousticDiagnostics =
    SelectedVariables<M, fields::Density<M>, fields::Pressure<M>,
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
  \brief Sample WritePolicy on owned cells in Silo zone order without ghost
  cells.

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
                                       typename FieldType::FieldMemory>,
                          Kokkos::View<Scalar****, Kokkos::LayoutLeft,
                                       typename FieldType::FieldMemory>>
{
    using M = typename Policy::ModelType;
    using ExecutionSpace = typename FieldType::ExecutionSpace;
    using FieldMemory = typename FieldType::FieldMemory;
    constexpr std::size_t NSD = FieldType::num_space_dim;
    constexpr int ncons = M::ncons();
    constexpr int nout = Policy::ncomp();

    static_assert( FieldType::num_components == ncons,
                   "sampleOwnedOutput: state component count mismatch" );

    auto owned = state.layout()->localGrid()->indexSpace(
        Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
    auto u_view = state.view();

    using Samples = std::conditional_t<
        NSD == 3, Kokkos::View<Scalar*****, Kokkos::LayoutLeft, FieldMemory>,
        Kokkos::View<Scalar****, Kokkos::LayoutLeft, FieldMemory>>;
    Samples samples;
    const auto allocation =
        Kokkos::view_alloc( Kokkos::WithoutInitializing, "sampled_output" );
    if constexpr ( NSD == 3 )
        samples = Samples( allocation, owned.extent( 1 ), owned.extent( 2 ),
                           owned.extent( 3 ), nout, owned.extent( 0 ) );
    else
        samples = Samples( allocation, owned.extent( 1 ), owned.extent( 2 ),
                           nout, owned.extent( 0 ) );
    if ( owned.size() == 0 )
        return samples;
    const int ng = state.haloWidth();
    Kokkos::parallel_for(
        "sample_plot_variables",
        Cabana::Grid::createExecutionPolicy( owned, ExecutionSpace{} ),
        KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
            Scalar conserved[ncons], values[nout];
            for ( int m = 0; m < ncons; ++m )
                conserved[m] = mesh::component( u_view, b, i, j, k, m );
            Policy::evaluate( conserved, values, params );
            // Capture both names before the rank-dependent branch for NVCC.
            (void)samples;
            i -= ng;
            j -= ng;
            k -= ng;
            for ( int n = 0; n < nout; ++n )
            {
                if constexpr ( FieldType::num_space_dim == 3 )
                    samples( i, j, k, n, b ) = values[n];
                else
                    samples( i, j, n, b ) = values[n];
            }
        } );
    Kokkos::fence();
    return samples;
}

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_FLOW_VARIABLES_HPP
