//---------------------------------------------------------------------------//
/*!
  \file physical_boundary.hpp
  \brief Ghost states on physical faces of the Cartesian domain.

  Halo exchange supplies inter-block and periodic ghosts. Each physical face
  uses the same block masks and refinement levels as the mesh. Applying faces
  in coordinate order propagates states into edges and corners.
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
    void fillPhysicalBoundaries( const MeshType& mesh, FieldType& field,
                                 const typename ModelType::Params& params,
                                 const int target_level = -1 ) const
    {
        static_assert( FieldType::num_components == ncons );
        static_assert( FieldType::num_space_dim == NumDim );
        if ( mesh.numLocalBlocks() == 0 || mesh.haloWidth() == 0 )
            return;

        using MemorySpace = typename FieldType::FieldMemory;
        using BoundaryRange =
            Kokkos::MDRangePolicy<typename FieldType::ExecutionSpace,
                                  Kokkos::Rank<NumDim + 1>,
                                  Kokkos::IndexType<long>>;
        using P = typename ModelType::PrimitiveIndex;
        const auto masks = mesh.template physicalBoundaryMasks<MemorySpace>();
        const auto levels = mesh.template blockLevels<MemorySpace>();
        const auto state = field.view();
        const auto owned =
            field.indexSpace( Cabana::Grid::Own(), Cabana::Grid::Local() );
        const auto ghosted =
            field.indexSpace( Cabana::Grid::Ghost(), Cabana::Grid::Local() );

        for ( int face = 0; face < num_faces; ++face )
        {
            const int dir = face / 2;
            const int side = face % 2;
            const auto condition = types[face];
            if ( condition == Condition::Periodic ||
                 !mesh.hasPhysicalBoundary( dir, side ) )
                continue;

            Kokkos::Array<long, NumDim + 1> low, high;
            for ( std::size_t axis = 0; axis <= NumDim; ++axis )
            {
                low[axis] = ghosted.min( axis );
                high[axis] = ghosted.max( axis );
            }
            const int first = owned.min( dir + 1 );
            const int last = owned.max( dir + 1 ) - 1;
            if ( side == 0 )
                high[dir + 1] = first;
            else
                low[dir + 1] = last + 1;

            Kokkos::Array<Scalar, ncons> fixed;
            Kokkos::Array<Scalar, NumDim> wall_velocity;
            for ( int c = 0; c < ncons; ++c )
                fixed[c] = fixed_states[face][c];
            for ( std::size_t d = 0; d < NumDim; ++d )
                wall_velocity[d] = wall_velocities[face][d];
            const Scalar wall_temperature = wall_temperatures[face];

            Kokkos::parallel_for(
                "physical_boundary", BoundaryRange( low, high ),
                KOKKOS_LAMBDA( int b, int i, int j, int k = 0 ) {
                    if ( !masks( b, face ) ||
                         ( target_level >= 0 && levels( b ) != target_level ) )
                        return;
                    if ( condition == Condition::FixedValue )
                    {
                        for ( int c = 0; c < ncons; ++c )
                            mesh::component( state, b, i, j, k, c ) = fixed[c];
                        return;
                    }

                    int donor[3] = { i, j, k };
                    if ( condition == Condition::ZeroGradient )
                        donor[dir] = side == 0 ? first : last;
                    else
                        donor[dir] = side == 0 ? mirrorLow( donor[dir], first )
                                               : mirrorHigh( donor[dir], last );

                    Scalar ghost[ncons];
                    for ( int c = 0; c < ncons; ++c )
                        ghost[c] = mesh::component( state, b, donor[0],
                                                    donor[1], donor[2], c );
                    if ( condition == Condition::Wall ||
                         condition == Condition::Symmetry )
                    {
                        // The sharp-interface model carries momentum for both
                        // phases.
                        if constexpr ( requires {
                                           ModelType::isNormalMomentum( 0,
                                                                        dir );
                                       } )
                        {
                            for ( int c = 0; c < ncons; ++c )
                                if ( ModelType::isNormalMomentum( c, dir ) )
                                    ghost[c] = -ghost[c];
                        }
                        else
                            ghost[ModelType::ConservedIndex::rhou + dir] *= -1;
                    }
                    else if ( condition == Condition::NoSlipAdiabatic ||
                              condition == Condition::NoSlipIsothermal )
                    {
                        // Mirror about the prescribed wall velocity and
                        // temperature. The ideal-gas normalization uses p = rho
                        // T.
                        Scalar primitive[ModelType::nprim()];
                        ModelType::consToPrim( ghost, primitive, params );
                        for ( std::size_t d = 0; d < NumDim; ++d )
                            primitive[P::u + d] =
                                2 * wall_velocity[d] - primitive[P::u + d];
                        if ( condition == Condition::NoSlipIsothermal )
                        {
                            const Scalar temperature =
                                primitive[P::p] / primitive[P::rho];
                            primitive[P::p] =
                                primitive[P::rho] *
                                ( 2 * wall_temperature - temperature );
                        }
                        ModelType::primToCons( primitive, ghost, params );
                    }
                    for ( int c = 0; c < ncons; ++c )
                        mesh::component( state, b, i, j, k, c ) = ghost[c];
                } );
        }
    }
};

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_PHYSICAL_BOUNDARY_HPP
