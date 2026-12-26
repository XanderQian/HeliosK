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

#include <array>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>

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
    NoSlipIsothermal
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
    if ( key == "ZEROGRADIENT" || key == "OUTFLOW" || key == "NEUMANN" )
        return Condition::ZeroGradient;
    if ( key == "FIXEDVALUE" || key == "DIRICHLET" || key == "INFLOW" )
        return Condition::FixedValue;
    if ( key == "SYMMETRY" || key == "SLIPWALL" || key == "REFLECTIVE" )
        return Condition::Symmetry;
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
            high[dir + 1] = width;

            Kokkos::Array<Condition, 2> conditions;
            Kokkos::Array<Kokkos::Array<Scalar, ncons>, 2> fixed;
            Kokkos::Array<Kokkos::Array<Scalar, NumDim>, 2> wall_velocity;
            Kokkos::Array<Scalar, 2> wall_temperature;
            for ( int side = 0; side < 2; ++side )
            {
                const int face = faceIndex( dir, side );
                conditions[side] = types[face];
                for ( int c = 0; c < ncons; ++c )
                    fixed[side][c] = fixed_states[face][c];
                for ( std::size_t d = 0; d < NumDim; ++d )
                    wall_velocity[side][d] = wall_velocities[face][d];
                wall_temperature[side] = wall_temperatures[face];
            }

            // Opposite faces have disjoint donors except on a thin axis,
            // where reflection can reach into the other ghost slab.
            const int sides = last - first + 1 < width ? 1 : 2;
            for ( int start = 0; start < 2; start += sides )
            {
                const int nlo =
                    start == 0 && conditions[0] != Condition::Periodic
                        ? lo_blocks.extent_int( 0 )
                        : 0;
                const int nhi =
                    start + sides == 2 && conditions[1] != Condition::Periodic
                        ? hi_blocks.extent_int( 0 )
                        : 0;
                high[0] = nlo + nhi;
                if ( high[0] == 0 )
                    continue;
                Kokkos::parallel_for(
                    "physical_boundary", BoundaryRange( exec, low, high ),
                    KOKKOS_LAMBDA( int n, int x, int y, int z = 0 ) {
                        const int side = n < nlo ? 0 : 1;
                        const int b =
                            side == 0 ? lo_blocks( n ) : hi_blocks( n - nlo );
                        int cell[3] = { x, y, z };
                        cell[dir] += side == 0 ? first - width : last + 1;
                        const int i = cell[0], j = cell[1], k = cell[2];
                        const auto condition = conditions[side];
                        if ( condition == Condition::FixedValue )
                        {
                            for ( int c = 0; c < ncons; ++c )
                                mesh::component( state, b, i, j, k, c ) =
                                    fixed[side][c];
                            return;
                        }

                        int donor[3] = { i, j, k };
                        if ( condition == Condition::ZeroGradient )
                            donor[dir] = side == 0 ? first : last;
                        else
                            donor[dir] = side == 0
                                             ? mirrorLow( donor[dir], first )
                                             : mirrorHigh( donor[dir], last );

                        Scalar ghost[ncons];
                        for ( int c = 0; c < ncons; ++c )
                            ghost[c] = mesh::component( state, b, donor[0],
                                                        donor[1], donor[2], c );
                        if ( condition == Condition::Wall ||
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
                        else if ( condition == Condition::NoSlipAdiabatic ||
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
                                primitive[P::p] = primitive[P::rho] *
                                                  ( 2 * wall_temperature[side] -
                                                    temperature );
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
