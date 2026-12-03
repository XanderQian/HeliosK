// Dimension-generic test helpers: let test code index cell views and index
// spaces with 3d-style expressions that collapse correctly in dim-2 builds.
#ifndef HELIOSK_TEST_INDEX_HPP
#define HELIOSK_TEST_INDEX_HPP

#include "types.hpp"

namespace heliosk
{
namespace test
{

//! Read/write access to a rank-(Dim+1) cell view with 3d-style indices.
inline constexpr auto at3 = []( auto&& v, const long i, const long j,
                                const long k, const int m ) -> decltype( auto )
{
    if constexpr ( std::decay_t<decltype( v )>::rank == 4 )
        return v( i, j, k, m );
    else
        return v( i, j, m );
};

//! Loop bounds of the third spatial index of an index space: a single
//! degenerate pass in dim-2 builds.
template <class Space>
long kmin3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.min( 2 );
    else
        return 0;
}

template <class Space>
long kmax3( const Space& space )
{
    if constexpr ( Dim == 3 )
        return space.max( 2 );
    else
        return 1;
}

} // namespace test
} // namespace heliosk

#endif // end HELIOSK_TEST_INDEX_HPP
