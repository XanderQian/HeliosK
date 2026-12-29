//---------------------------------------------------------------------------//
/*!
  \file physical_boundary.hpp
  \brief Ghost states on physical faces of the Cartesian domain.

  Halo exchange supplies inter-block and periodic ghosts. Each physical face
  visits the blocks on that face at the requested refinement level. Applying
  faces in coordinate order propagates states into edges and corners.
*/
#ifndef HELIOSK_BOUNDARY_PHYSICAL_BOUNDARY_HPP
#define HELIOSK_BOUNDARY_PHYSICAL_BOUNDARY_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "math/precision.hpp"
#include "mesh/field.hpp"

namespace heliosk
{
namespace boundary
{
enum class Condition
{
    Periodic,
    Wall,
    ZeroGradient,
    FixedValue,
    Symmetry,
    NoSlipAdiabatic,
    NoSlipIsothermal,
    MovingWall,
    SupersonicInlet,
    CharacteristicFarfield,
    PressureOutlet,
    TotalInlet
};

//! Parse a boundary type name, tolerant of case and separators.
inline Condition parseCondition( std::string_view value )
{
    std::string key;
    for ( unsigned char c : value )
        if ( std::isalnum( c ) )
            key.push_back( static_cast<char>( std::toupper( c ) ) );
    if ( key == "PERIODIC" )
        return Condition::Periodic;
    if ( key == "WALL" )
        return Condition::Wall;
    if ( key == "NOSLIP" || key == "NOSLIPWALL" || key == "NOSLIPADIABATIC" )
        return Condition::NoSlipAdiabatic;
    if ( key == "NOSLIPISOTHERMAL" || key == "ISOTHERMALWALL" )
        return Condition::NoSlipIsothermal;
    if ( key == "MOVINGWALL" )
        return Condition::MovingWall;
    if ( key == "ZEROGRADIENT" || key == "OUTFLOW" || key == "NEUMANN" ||
         key == "SUPERSONICOUTLET" )
        return Condition::ZeroGradient;
    if ( key == "FIXEDVALUE" || key == "DIRICHLET" || key == "INFLOW" )
        return Condition::FixedValue;
    if ( key == "SYMMETRY" || key == "SLIPWALL" || key == "REFLECTIVE" )
        return Condition::Symmetry;
    if ( key == "SUPERSONICINLET" )
        return Condition::SupersonicInlet;
    if ( key == "CHARACTERISTICFARFIELD" || key == "FARFIELD" ||
         key == "NONREFLECTING" )
        return Condition::CharacteristicFarfield;
    if ( key == "PRESSUREOUTLET" || key == "SUBSONICOUTLET" )
        return Condition::PressureOutlet;
    if ( key == "TOTALINLET" || key == "SUBSONICINLET" )
        return Condition::TotalInlet;
    throw std::runtime_error( "unknown boundary type: " +
                              std::string( value ) );
}

//! Face index of direction dim, side 0 = low / 1 = high.
constexpr int faceIndex( int dim, int side ) { return 2 * dim + side; }

//! Mirror of a ghost index across the low owned face in one direction.
//! lo is the first owned cell index in the local ghosted coordinates.
//! The first ghost layer lo-1 maps onto the first owned cell lo.
KOKKOS_INLINE_FUNCTION constexpr int mirrorLow( int ghost, int owned_lo )
{
    return 2 * owned_lo - 1 - ghost;
}

//! Mirror of a ghost index across the high owned face in one direction.
//! hi is the last owned cell index in the local ghosted coordinates.
KOKKOS_INLINE_FUNCTION constexpr int mirrorHigh( int ghost, int owned_hi )
{
    return 2 * owned_hi + 1 - ghost;
}

//! Outward-normal, locally one-dimensional ideal-gas compatibility.
//! Exterior data are either primitive variables, outlet static pressure or
//! reservoir stagnation pressure, temperature and inward unit direction.
template <class Model>
KOKKOS_INLINE_FUNCTION void
characteristicState( Scalar* ghost, const Scalar* exterior, Condition condition,
                     int dir, int side, const typename Model::Params& params )
{
    using P = typename Model::PrimitiveIndex;
    Scalar p[Model::nprim()];
    Model::consToPrim( ghost, p, params );
    const Scalar gamma = params.gamma, sign = side == 0 ? -1 : 1;
    const Scalar c = Kokkos::sqrt( gamma * p[P::p] / p[P::rho] );
    const Scalar un = sign * p[P::u + dir];
    if ( un >= c )
        return;
    const Scalar beta = 2 / ( gamma - 1 );
    const Scalar outgoing = un + beta * c;
    if ( condition == Condition::TotalInlet )
    {
        // The positive root satisfies u_n + beta*c = outgoing and
        // c^2 + |u|^2/beta = gamma*T0, with the gas constant scaled to one.
        const Scalar mu = -sign * exterior[2 + dir];
        const Scalar c0_sq = gamma * exterior[1];
        const Scalar a = beta + mu * mu;
        const Scalar choked = Kokkos::sqrt( beta * c0_sq / ( beta + 1 ) );
        Scalar speed = 0;
        if ( outgoing <= ( beta - mu ) * choked )
            speed = choked;
        else if ( outgoing < beta * Kokkos::sqrt( c0_sq ) )
            speed = ( beta * Kokkos::sqrt( a * c0_sq -
                                           outgoing * outgoing / beta ) -
                      mu * outgoing ) /
                    a;
        const Scalar ratio = 1 - speed * speed / ( beta * c0_sq );
        p[P::p] = exterior[0] * Kokkos::pow( ratio, gamma / ( gamma - 1 ) );
        p[P::rho] = p[P::p] / ( exterior[1] * ratio );
        for ( int d = 0; d < static_cast<int>( Dim ); ++d )
            p[P::u + d] = speed * exterior[2 + d];
    }
    else
    {
        Scalar sound, velocity;
        if ( condition == Condition::PressureOutlet )
        {
            // Extrapolate entropy and tangential velocity from the fluid.
            sound = c * Kokkos::pow( exterior[0] / p[P::p],
                                     ( gamma - 1 ) / ( 2 * gamma ) );
            velocity = outgoing - beta * sound;
        }
        else
        {
            if ( un <= -c )
            {
                Model::primToCons( exterior, ghost, params );
                return;
            }
            const Scalar incoming =
                sign * exterior[P::u + dir] -
                beta *
                    Kokkos::sqrt( gamma * exterior[P::p] / exterior[P::rho] );
            velocity = 0.5 * ( outgoing + incoming );
            sound = 0.5 * ( outgoing - incoming ) / beta;
        }
        // Outward expansion cannot carry information inward past Mach one.
        if ( velocity > sound )
            velocity = sound = outgoing / ( beta + 1 );
        if ( velocity < 0 && condition == Condition::CharacteristicFarfield )
            for ( int m = 0; m < Model::nprim(); ++m )
                p[m] = exterior[m];
        const Scalar ratio = sound * sound * p[P::rho] / ( gamma * p[P::p] );
        p[P::rho] *= Kokkos::pow( ratio, 1 / ( gamma - 1 ) );
        p[P::p] = p[P::rho] * sound * sound / gamma;
        p[P::u + dir] = sign * velocity;
    }
    Model::primToCons( p, ghost, params );
}

//---------------------------------------------------------------------------//
//! Conditions and prescribed data on the low and high faces of each axis.
template <class ModelType, std::size_t NumDim = Dim>
struct DomainBoundary
{
    static constexpr std::size_t num_faces = 2 * NumDim;
    static constexpr int ncons = ModelType::ConservedIndex::ncons;

    std::array<Condition, num_faces> types;
    std::array<std::array<Scalar, ncons>, num_faces> fixed_states{};
    std::array<std::array<Scalar, NumDim>, num_faces> wall_velocities{};
    std::array<Scalar, num_faces> wall_temperatures{};
    using Exterior = std::array<Scalar, ModelType::PrimitiveIndex::nprim>;
    std::array<Exterior, num_faces> exterior{};
    //! Profiles contain time followed by primitive, wall or reservoir data.
    using Sample = std::array<Scalar, ModelType::PrimitiveIndex::nprim + 1>;
    std::array<std::vector<Sample>, num_faces> profiles;
    std::array<Scalar, num_faces> sponge_width{}, sponge_rate{};
    std::array<std::array<Scalar, ncons>, num_faces> sponge_states{};
    Scalar _time = 0;

    void setTime( const Scalar time ) { _time = time; }

    bool timeDependent() const
    {
        for ( const auto& profile : profiles )
            if ( !profile.empty() )
                return true;
        return false;
    }

    //! Linear interpolation in primitive variables at the actual stage time.
    //! Keep the first and last values outside the tabulated interval.
    Exterior faceData( int face ) const
    {
        Exterior values = exterior[face];
        const auto& data = profiles[face];
        if ( data.empty() )
            return values;
        const auto next = std::upper_bound( data.begin(), data.end(), _time,
                                            []( Scalar t, const Sample& entry )
                                            { return t < entry[0]; } );
        const auto& left = next == data.begin() ? data.front() : *( next - 1 );
        const auto& right = next == data.end() ? data.back() : *next;
        const Scalar s = left[0] == right[0]
                             ? 0
                             : ( _time - left[0] ) / ( right[0] - left[0] );
        const auto count =
            types[face] == Condition::TotalInlet ? 2u : values.size();
        for ( std::size_t m = 0; m < count; ++m )
            values[m] = std::lerp( left[m + 1], right[m + 1], s );
        return values;
    }

    //! Overlap at corners adds the damping rates.
    Scalar spongeRate() const
    {
        Scalar rate = 0;
        for ( Scalar face_rate : sponge_rate )
            rate += face_rate;
        return rate;
    }

    //! Relax the conserved state towards the exterior state. A quadratic
    //! rise gives zero slope at the interior edge on every refinement level.
    template <class MeshType, class FieldType>
    void addSponge( const MeshType& mesh, const FieldType& field,
                    FieldType& rhs,
                    const typename FieldType::ExecutionSpace& exec = {} ) const
    {
        if ( spongeRate() == 0 || mesh.numLocalBlocks() == 0 )
            return;
        using Space = typename FieldType::FieldMemory;
        const auto low = mesh.template blockLowCorners<Space>();
        const auto dx = mesh.template blockCellSizes<Space>();
        const int ng = mesh.haloWidth();
        const auto u = field.view(), r = rhs.view();
        const auto cells = mesh.localGrid()->indexSpace(
            Cabana::Grid::Own(), Cabana::Grid::Cell(), Cabana::Grid::Local() );
        using Range = Kokkos::MDRangePolicy<typename FieldType::ExecutionSpace,
                                            Kokkos::Rank<NumDim + 1>>;
        for ( int face = 0; face < static_cast<int>( num_faces ); ++face )
        {
            const Scalar rate = sponge_rate[face];
            if ( rate == 0 )
                continue;
            const int dir = face / 2;
            const Scalar wall = face % 2 ? mesh.globalMesh()->highCorner( dir )
                                         : mesh.globalMesh()->lowCorner( dir );
            const Scalar width = sponge_width[face];
            Kokkos::Array<Scalar, ncons> target;
            for ( int c = 0; c < ncons; ++c )
                target[c] = sponge_states[face][c];
            Kokkos::parallel_for(
                "boundary_sponge", Range( exec, cells.min(), cells.max() ),
                KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
                    const int cell[] = { i, j, k };
                    const Scalar x =
                        low( b, dir ) + ( cell[dir] - ng + 0.5 ) * dx( b, dir );
                    const Scalar s = 1 - Kokkos::abs( x - wall ) / width;
                    if ( s > 0 )
                        for ( int c = 0; c < ncons; ++c )
                            mesh::component( r, b, i, j, k, c ) +=
                                rate * s * s *
                                ( target[c] -
                                  mesh::component( u, b, i, j, k, c ) );
                } );
        }
    }

    DomainBoundary()
    {
        types.fill( Condition::Periodic );
        wall_temperatures.fill( Scalar( 1.0 ) );
    }

    void setFace( int dim, int side, Condition type )
    {
        types[faceIndex( dim, side )] = type;
    }

    void setFixedFace( int dim, int side,
                       const std::array<Scalar, ncons>& state )
    {
        const int f = faceIndex( dim, side );
        types[f] = Condition::FixedValue;
        fixed_states[f] = state;
    }

    void setWallVelocity( int dim, int side,
                          const std::array<Scalar, NumDim>& velocity )
    {
        wall_velocities[faceIndex( dim, side )] = velocity;
    }

    void setWallTemperature( int dim, int side, const Scalar temperature )
    {
        wall_temperatures[faceIndex( dim, side )] = temperature;
    }

    template <class MeshType, class FieldType>
    void fillPhysicalBoundaries(
        const MeshType& mesh, FieldType& field,
        const typename ModelType::Params& params, const int target_level = -1,
        const typename FieldType::ExecutionSpace& exec = {} ) const
    {
        static_assert( FieldType::num_components == ncons );
        static_assert( FieldType::num_space_dim == NumDim );
        if ( mesh.numLocalBlocks() == 0 || mesh.haloWidth() == 0 )
            return;

        using MemorySpace = typename FieldType::FieldMemory;
        using BoundaryRange = Kokkos::MDRangePolicy<
            typename FieldType::ExecutionSpace, Kokkos::Rank<NumDim + 1>,
            Kokkos::IndexType<long>,
            Kokkos::Experimental::WorkItemProperty::HintLightWeight_t>;
        using P = typename ModelType::PrimitiveIndex;
        const auto state = field.view();
        const auto owned =
            field.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        const auto ghosted =
            field.indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

        for ( int dir = 0; dir < static_cast<int>( NumDim ); ++dir )
        {
            const int lo_face = faceIndex( dir, 0 );
            const int hi_face = faceIndex( dir, 1 );
            if ( types[lo_face] == Condition::Periodic &&
                 types[hi_face] == Condition::Periodic )
                continue;
            const auto lo_blocks =
                mesh.template physicalBoundaryBlocks<MemorySpace>(
                    lo_face, target_level );
            const auto hi_blocks =
                mesh.template physicalBoundaryBlocks<MemorySpace>(
                    hi_face, target_level );
            const int first = owned.min( dir + 1 );
            const int last = owned.max( dir + 1 ) - 1;
            const int width = mesh.haloWidth();

            Kokkos::Array<long, NumDim + 1> low, high;
            for ( std::size_t axis = 1; axis <= NumDim; ++axis )
            {
                low[axis] = ghosted.min( axis );
                high[axis] = ghosted.max( axis );
            }
            low[0] = 0;
            low[dir + 1] = 0;

            Kokkos::Array<Condition, 2> conditions;
            Kokkos::Array<Kokkos::Array<Scalar, ncons>, 2> fixed;
            Kokkos::Array<
                Kokkos::Array<Scalar, ModelType::PrimitiveIndex::nprim>, 2>
                prescribed;
            Kokkos::Array<Kokkos::Array<Scalar, NumDim>, 2> wall_velocity;
            Kokkos::Array<Scalar, 2> wall_temperature;
            for ( int side = 0; side < 2; ++side )
            {
                const int face = faceIndex( dir, side );
                conditions[side] = types[face];
                const auto data = faceData( face );
                for ( int c = 0; c < ModelType::nprim(); ++c )
                    prescribed[side][c] = data[c];
                for ( int c = 0; c < ncons; ++c )
                    fixed[side][c] = fixed_states[face][c];
                if ( !profiles[face].empty() &&
                     ( types[face] == Condition::FixedValue ||
                       types[face] == Condition::SupersonicInlet ) )
                    ModelType::primToCons( data.data(), fixed[side].data(),
                                           params );
                for ( std::size_t d = 0; d < NumDim; ++d )
                    wall_velocity[side][d] = profiles[face].empty()
                                                 ? wall_velocities[face][d]
                                                 : data[d];
                wall_temperature[side] = wall_temperatures[face];
            }

            const int nlo = conditions[0] != Condition::Periodic
                                ? lo_blocks.extent_int( 0 )
                                : 0;
            const int nhi = conditions[1] != Condition::Periodic
                                ? hi_blocks.extent_int( 0 )
                                : 0;
            high[0] = nlo + nhi;
            if ( high[0] == 0 )
                continue;
            // A reflection on a thin axis can reach across the domain.
            // Advance both faces together, using only completed inner layers.
            const int extent = last - first + 1;
            for ( int depth = 0; depth < width; depth += extent )
            {
                const int layers = std::min( extent, width - depth );
                high[dir + 1] = layers;
                Kokkos::parallel_for(
                    "physical_boundary", BoundaryRange( exec, low, high ),
                    KOKKOS_LAMBDA( int n, int x, int y, int z = 0 ) {
                        const int side = n < nlo ? 0 : 1;
                        const int b =
                            side == 0 ? lo_blocks( n ) : hi_blocks( n - nlo );
                        int cell[3] = { x, y, z };
                        cell[dir] += side == 0 ? first - depth - layers
                                               : last + 1 + depth;
                        const int i = cell[0], j = cell[1], k = cell[2];
                        const auto condition = conditions[side];
                        if ( condition == Condition::FixedValue ||
                             condition == Condition::SupersonicInlet )
                        {
                            for ( int c = 0; c < ncons; ++c )
                                mesh::component( state, b, i, j, k, c ) =
                                    fixed[side][c];
                            return;
                        }

                        int donor[3] = { i, j, k };
                        const bool open =
                            condition == Condition::CharacteristicFarfield ||
                            condition == Condition::TotalInlet ||
                            condition == Condition::PressureOutlet;
                        if ( condition == Condition::ZeroGradient || open )
                            donor[dir] = side == 0 ? first : last;
                        else
                            donor[dir] = side == 0
                                             ? mirrorLow( donor[dir], first )
                                             : mirrorHigh( donor[dir], last );

                        Scalar ghost[ncons];
                        for ( int c = 0; c < ncons; ++c )
                            ghost[c] = mesh::component( state, b, donor[0],
                                                        donor[1], donor[2], c );
                        if ( open )
                        {
                            // NVCC requires first capture outside if constexpr.
                            const Scalar* farfield = prescribed[side].data();
                            const auto& gas = params;
                            if constexpr ( ncons == NumDim + 2 &&
                                           requires { gas.gamma; } )
                                characteristicState<ModelType>( ghost, farfield,
                                                                condition, dir,
                                                                side, gas );
                        }
                        else if ( condition == Condition::Wall ||
                                  condition == Condition::Symmetry )
                        {
                            // The sharp-interface model carries momentum for
                            // both phases.
                            if constexpr ( requires {
                                               ModelType::isNormalMomentum(
                                                   0, dir );
                                           } )
                            {
                                for ( int c = 0; c < ncons; ++c )
                                    if ( ModelType::isNormalMomentum( c, dir ) )
                                        ghost[c] = -ghost[c];
                            }
                            else
                                ghost[ModelType::ConservedIndex::rhou + dir] *=
                                    -1;
                        }
                        else if ( condition == Condition::MovingWall ||
                                  condition == Condition::NoSlipAdiabatic ||
                                  condition == Condition::NoSlipIsothermal )
                        {
                            // Mirror about the prescribed wall velocity and
                            // temperature. The ideal-gas normalization uses p =
                            // rho T.
                            Scalar primitive[ModelType::nprim()];
                            ModelType::consToPrim( ghost, primitive, params );
                            for ( std::size_t d = 0; d < NumDim; ++d )
                                primitive[P::u + d] =
                                    2 * wall_velocity[side][d] -
                                    primitive[P::u + d];
                            if ( condition == Condition::NoSlipIsothermal )
                            {
                                const Scalar temperature =
                                    primitive[P::p] / primitive[P::rho];
                                const Scalar wall = wall_temperature[side];
                                const Scalar mirrored = 2 * wall - temperature;
                                // For strong cooling linear extrapolation can
                                // cross absolute zero. Reflect log(T) there.
                                primitive[P::p] =
                                    primitive[P::rho] *
                                    ( mirrored > 0
                                          ? mirrored
                                          : wall * ( wall / temperature ) );
                            }
                            ModelType::primToCons( primitive, ghost, params );
                        }
                        for ( int c = 0; c < ncons; ++c )
                            mesh::component( state, b, i, j, k, c ) = ghost[c];
                    } );
            }
        }
    }
};

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_PHYSICAL_BOUNDARY_HPP
