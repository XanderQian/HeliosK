#ifndef HELIOSK_BOUNDARY_BOUNDARY_SET_HPP
#define HELIOSK_BOUNDARY_BOUNDARY_SET_HPP

#include <array>

#include "boundary/boundary.hpp"
#include "boundary/fixed_value.hpp"
#include "boundary/no_slip.hpp"
#include "boundary/reflective.hpp"
#include "boundary/zero_gradient.hpp"
#include "types.hpp"

namespace heliosk
{
namespace boundary
{

//---------------------------------------------------------------------------//
/*!
  \file boundary_set.hpp
  \brief Runtime boundary configuration for one simulation domain.

  Holds one boundary Type per domain face plus the fixed conservative state
  of FixedValue faces, and dispatches per-face physical boundary fills across
  all local adaptive blocks (optionally filtered to one refinement level).
*/
template <class ModelType, std::size_t NumDim = Dim>
struct BoundarySet
{
    static constexpr std::size_t num_faces = 2 * NumDim;
    static constexpr int ncons = ModelType::CIdx::ncons;

    std::array<Type, num_faces> types;
    std::array<std::array<Scalar, ncons>, num_faces> fixed_states{};
    std::array<std::array<Scalar, NumDim>, num_faces> wall_velocities{};
    std::array<Scalar, num_faces> wall_temperatures{};

    BoundarySet()
    {
        types.fill( Type::Periodic );
        wall_temperatures.fill( Scalar( 1.0 ) );
    }

    void setFace( int dim, int side, Type type )
    {
        types[faceIndex( dim, side )] = type;
    }

    void setFixedFace( int dim, int side,
                       const std::array<Scalar, ncons>& state )
    {
        const int f = faceIndex( dim, side );
        types[f] = Type::FixedValue;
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
        if ( mesh.numLocalBlocks() == 0 )
            return;

        using mem_space = typename FieldType::memory_space;
        const auto masks = mesh.template physicalBoundaryMasks<mem_space>();
        const auto levels = mesh.template blockLevels<mem_space>();

        for ( int d = 0; d < static_cast<int>( NumDim ); ++d )
        {
            for ( int side = 0; side < 2; ++side )
            {
                if ( !mesh.hasPhysicalBoundary( d, side ) )
                    continue;
                const int f = faceIndex( d, side );
                switch ( types[f] )
                {
                case Type::Periodic:
                    break;
                case Type::Wall:
                case Type::Symmetry:
                    fillReflective<ModelType>( field, d, side, masks, levels,
                                               target_level );
                    break;
                case Type::ZeroGradient:
                    fillZeroGradient<ModelType>( field, d, side, masks, levels,
                                                 target_level );
                    break;
                case Type::FixedValue:
                    fillFixedValue<ModelType>( field, d, side, fixed_states[f],
                                               masks, levels, target_level );
                    break;
                case Type::NoSlipAdiabatic:
                    fillNoSlip<ModelType, false>( field, d, side,
                                                  wall_velocities[f],
                                                  wall_temperatures[f], params,
                                                  masks, levels, target_level );
                    break;
                case Type::NoSlipIsothermal:
                    fillNoSlip<ModelType, true>( field, d, side,
                                                 wall_velocities[f],
                                                 wall_temperatures[f], params,
                                                 masks, levels, target_level );
                    break;
                }
            }
        }
    }
};

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_BOUNDARY_SET_HPP
