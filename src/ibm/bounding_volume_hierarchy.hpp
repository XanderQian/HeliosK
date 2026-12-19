//---------------------------------------------------------------------------//
/*!
  \file bounding_volume_hierarchy.hpp
  \brief Spatial index for static immersed-boundary geometry.
*/
#ifndef HELIOSK_IBM_BOUNDING_VOLUME_HIERARCHY_HPP
#define HELIOSK_IBM_BOUNDING_VOLUME_HIERARCHY_HPP

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace ibm
{
namespace impl
{
//---------------------------------------------------------------------------//
//! Closed axis-aligned bounds shared by particle and triangle queries.
template <int NumDim>
struct BoundingBox
{
    using point_type = Kokkos::Array<Scalar, NumDim>;
    point_type low, high;

    KOKKOS_INLINE_FUNCTION bool intersects( const BoundingBox& other ) const
    {
        for ( int d = 0; d < NumDim; ++d )
            if ( high[d] < other.low[d] || low[d] > other.high[d] )
                return false;
        return true;
    }

    KOKKOS_INLINE_FUNCTION Scalar distanceSquared( const point_type& p ) const
    {
        Scalar sum = 0;
        for ( int d = 0; d < NumDim; ++d )
        {
            const Scalar gap = Kokkos::max(
                Scalar( 0 ), Kokkos::max( low[d] - p[d], p[d] - high[d] ) );
            sum += gap * gap;
        }
        return sum;
    }
};

//---------------------------------------------------------------------------//
/*!
  \brief Host-built, device-queryable binary hierarchy.

  Each leaf keeps its original primitive index. Nodes are stored in preorder
  so a rejected subtree can be skipped with one jump. Only the bounds and
  indices are copied to the device, independently of the primitive storage.
*/
template <int NumDim, class MemorySpace>
class BoundingVolumeHierarchy
{
  public:
    using box_type = BoundingBox<NumDim>;
    using point_type = typename box_type::point_type;

    void build( const std::vector<box_type>& boxes )
    {
        if ( boxes.empty() )
        {
            _nodes = node_view{};
            return;
        }
        if ( boxes.size() > std::numeric_limits<int>::max() / 2 )
            throw std::length_error(
                "Too many IBM primitives for int indices" );

        const int n = static_cast<int>( boxes.size() );
        std::vector<int> ids( n );
        std::iota( ids.begin(), ids.end(), 0 );
        _nodes = node_view(
            Kokkos::view_alloc( Kokkos::WithoutInitializing, "ibm_bvh" ),
            2 * n - 1 );
        auto host = Kokkos::create_mirror_view( _nodes );
        buildSubtree( host, boxes, ids, 0, n, 0 );
        Kokkos::deep_copy( _nodes, host );
    }

    //! Visit accepted leaves until the visitor reports a hit.
    template <class Accept, class Visitor>
    KOKKOS_INLINE_FUNCTION bool visit( const Accept& accept,
                                       const Visitor& visitor ) const
    {
        for ( int i = 0; i < _nodes.extent_int( 0 ); )
        {
            const auto& node = _nodes( i );
            if ( !accept( node.box ) )
                i = node.end;
            else
            {
                if ( node.primitive >= 0 && visitor( node.primitive ) )
                    return true;
                ++i;
            }
        }
        return false;
    }

    /*!
      \brief Find the minimum exact distance, breaking ties by input order.

      A particle's signed distance may be negative. In that case every box
      containing the point must still be searched for a deeper overlap.
    */
    template <class Distance>
    KOKKOS_INLINE_FUNCTION int
    nearest( const point_type& p, const Distance& distance, Scalar& best ) const
    {
        best = std::numeric_limits<Scalar>::max();
        int result = -1;
        if ( _nodes.extent( 0 ) == 0 )
            return result;

        // Median splits halve the leaf count at each depth. One deferred
        // sibling per depth fits in the number of bits of a node index.
        int pending[std::numeric_limits<int>::digits];
        int size = 0;
        int i = 0;
        while ( true )
        {
            const auto& node = _nodes( i );
            if ( node.primitive >= 0 )
            {
                const Scalar value = distance( node.primitive );
                if ( result < 0 || value < best ||
                     ( value == best && node.primitive < result ) )
                {
                    best = value;
                    result = node.primitive;
                }
            }
            else
            {
                const int left = i + 1;
                const int right = _nodes( left ).end;
                const Scalar dl = _nodes( left ).box.distanceSquared( p );
                const Scalar dr = _nodes( right ).box.distanceSquared( p );
                pending[size++] = dl <= dr ? right : left;
                i = dl <= dr ? left : right;
                continue;
            }

            // Recheck deferred subtrees against the improved upper bound.
            do
            {
                if ( size == 0 )
                    return result;
                i = pending[--size];
            } while ( Kokkos::sqrt( _nodes( i ).box.distanceSquared( p ) ) >
                      Kokkos::max( Scalar( 0 ), best ) );
        }
    }

    struct Node
    {
        box_type box;
        int primitive;
        int end; //!< One past the last node in this subtree.
    };

  private:
    using node_view = Kokkos::View<Node*, MemorySpace>;
    node_view _nodes;

    template <class HostView>
    static int buildSubtree( const HostView& nodes,
                             const std::vector<box_type>& boxes,
                             std::vector<int>& ids, int first, int last, int i )
    {
        auto& node = nodes( i );
        node.box = boxes[ids[first]];
        if ( last - first == 1 )
        {
            node.primitive = ids[first];
            node.end = i + 1;
            return node.end;
        }
        node.primitive = -1;
        for ( int j = first + 1; j < last; ++j )
        {
            const auto& box = boxes[ids[j]];
            for ( int d = 0; d < NumDim; ++d )
            {
                node.box.low[d] = std::min( node.box.low[d], box.low[d] );
                node.box.high[d] = std::max( node.box.high[d], box.high[d] );
            }
        }
        int axis = 0;
        for ( int d = 1; d < NumDim; ++d )
            if ( node.box.high[d] - node.box.low[d] >
                 node.box.high[axis] - node.box.low[axis] )
                axis = d;

        const int mid = first + ( last - first ) / 2;
        std::nth_element(
            ids.begin() + first, ids.begin() + mid, ids.begin() + last,
            [&]( int a, int b )
            {
                const auto ca = boxes[a].low[axis] + boxes[a].high[axis];
                const auto cb = boxes[b].low[axis] + boxes[b].high[axis];
                return ca == cb ? a < b : ca < cb;
            } );
        const int right = buildSubtree( nodes, boxes, ids, first, mid, i + 1 );
        node.end = buildSubtree( nodes, boxes, ids, mid, last, right );
        return node.end;
    }
};

} // namespace impl
} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_BOUNDING_VOLUME_HIERARCHY_HPP
