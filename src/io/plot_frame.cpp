//---------------------------------------------------------------------------//
/*!
  \file plot_frame.cpp
  \brief Coalesce AMR leaves into rectangular plot patches without resampling.
*/
#include "io/plot_frame.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
bool PlotFrame::validShape() const
{
    std::size_t count = 0;
    for ( const auto& patch : patches )
    {
        if ( patch.offset != count )
            return false;
        std::size_t size = 1;
        for ( int n : patch.cells )
        {
            if ( n <= 0 ||
                 size >
                     ( std::numeric_limits<std::size_t>::max() - count ) / n )
                return false;
            size *= n;
        }
        count += size;
    }
    return names.size() == values.size() &&
           ( cell_types.empty() || cell_types.size() == count ) &&
           std::ranges::all_of( values, [count]( const auto& field )
                                { return field.size() == count; } );
}

//---------------------------------------------------------------------------//
void PlotFrame::mergeBlocks()
{
    if ( patches.size() < 2 )
        return;

    // Join complete faces along x, then y, then z. The logical block indices
    // avoid comparing floating-point mesh coordinates. Track each leaf's
    // final patch so that the cell data only need to move once.
    const auto block_cells = patches.front().cells;
    if ( std::ranges::any_of( patches, [&]( const PlotPatch& p )
                              { return p.cells != block_cells; } ) )
        return;
    auto merged = patches;
    std::vector<std::size_t> owner( patches.size() );
    std::iota( owner.begin(), owner.end(), std::size_t{ 0 } );
    for ( std::size_t axis = 0; axis < Dim; ++axis )
    {
        const auto transverse = [axis]( const PlotPatch& p )
        {
            auto index = p.index;
            auto cells = p.cells;
            index[axis] = cells[axis] = 0;
            return std::tuple{ p.level, index, cells };
        };
        std::vector<std::size_t> order( merged.size() );
        std::iota( order.begin(), order.end(), std::size_t{ 0 } );
        std::ranges::sort( order, {},
                           [&]( std::size_t i )
                           {
                               return std::pair{ transverse( merged[i] ),
                                                 merged[i].index[axis] };
                           } );

        std::vector<PlotPatch> runs;
        runs.reserve( merged.size() );
        std::vector<std::size_t> run_index( merged.size() );
        for ( auto i : order )
        {
            const auto& p = merged[i];
            if ( !runs.empty() &&
                 transverse( runs.back() ) == transverse( p ) &&
                 p.index[axis] - runs.back().index[axis] ==
                     runs.back().cells[axis] / block_cells[axis] )
                runs.back().cells[axis] += p.cells[axis];
            else
                runs.push_back( p );
            run_index[i] = runs.size() - 1;
        }
        for ( auto& i : owner )
            i = run_index[i];
        merged.swap( runs );
    }
    if ( merged.size() == patches.size() )
        return;

    std::size_t count = 0;
    for ( auto& p : merged )
    {
        p.offset = count;
        count += std::accumulate( p.cells.begin(), p.cells.end(),
                                  std::size_t{ 1 }, std::multiplies<>{} );
    }

    // Every field has the same x-fastest order. Compute the destination
    // of each contiguous x row once, including offsets within 3D planes.
    const std::size_t nx = block_cells[0];
    const std::size_t ny = block_cells[1];
    const std::size_t nz = Dim == 3 ? block_cells[2] : 1;
    std::vector<std::size_t> rows( count / nx );
    for ( std::size_t i = 0; i < patches.size(); ++i )
    {
        const auto& block = patches[i];
        const auto& p = merged[owner[i]];
        std::size_t first = p.offset;
        std::size_t stride = 1;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            first += stride * ( block.index[d] - p.index[d] ) * block_cells[d];
            stride *= p.cells[d];
        }
        for ( std::size_t k = 0; k < nz; ++k )
            for ( std::size_t j = 0; j < ny; ++j )
                rows[block.offset / nx + j + k * ny] =
                    first + p.cells[0] * ( j + k * p.cells[1] );
    }

    const auto arrange = [&]( auto& field, auto& ordered )
    {
        for ( std::size_t r = 0; r < rows.size(); ++r )
            std::copy_n( field.data() + r * nx, nx, ordered.data() + rows[r] );
        field.swap( ordered );
    };
    std::vector<Scalar> ordered_values( count );
    for ( auto& field : values )
        arrange( field, ordered_values );
    if ( !cell_types.empty() )
    {
        std::vector<int> ordered_types( count );
        arrange( cell_types, ordered_types );
    }
    patches.swap( merged );
}

} // namespace io
} // namespace heliosk
