#ifndef HELIOSK_BOUNDARY_BOUNDARY_SET_HPP
#define HELIOSK_BOUNDARY_BOUNDARY_SET_HPP

#include <array>

#include "boundary/boundary.hpp"
#include "boundary/fixed_value.hpp"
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
  of FixedValue faces, and dispatches the per-face fill. Faces flagged
  Periodic and directions where this rank does not touch the physical domain
  boundary (MPI-interior or periodic) are skipped; cross-rank ghosts are the
  job of Field::fillGhosts(), which must run before this fill.
*/
template <class ModelType, std::size_t NumDim = Dim>
struct BoundarySet
{
    static constexpr std::size_t num_faces = 2 * NumDim;
    static constexpr int ncons = ModelType::CIdx::ncons;

    std::array<Type, num_faces> types;
    std::array<std::array<Scalar, ncons>, num_faces> fixed_states{};

    BoundarySet() { types.fill( Type::Periodic ); }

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

    template <class MeshType, class FieldType>
    void fillPhysicalBoundaries( const MeshType& mesh, FieldType& field ) const
    {
        for ( int d = 0; d < (int)NumDim; ++d )
        {
            for ( int side = 0; side < 2; ++side )
            {
                if ( !mesh.isPhysicalBoundary( d, side ) )
                    continue;
                const int f = faceIndex( d, side );
                switch ( types[f] )
                {
                case Type::Periodic:
                    break;
                case Type::Wall:
                case Type::Symmetry:
                    fillReflective<ModelType>( field, d, side );
                    break;
                case Type::ZeroGradient:
                    fillZeroGradient<ModelType>( field, d, side );
                    break;
                case Type::FixedValue:
                    fillFixedValue<ModelType>( field, d, side,
                                               fixed_states[f] );
                    break;
                }
            }
        }
    }
};

} // namespace boundary
} // namespace heliosk

#endif // end HELIOSK_BOUNDARY_BOUNDARY_SET_HPP
