//---------------------------------------------------------------------------//
/*!
  \file silo_writer.hpp
  \brief Sample AMR cell fields for Silo and HDF5 output.
*/
#ifndef HELIOSK_IO_SILO_WRITER_HPP
#define HELIOSK_IO_SILO_WRITER_HPP

#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>

#include <Kokkos_Core.hpp>
#include <silo.h>

#include "ibm/cut_cell_mesh.hpp"
#include "io/flow_variables.hpp"
#include "io/plot_series.hpp"
#include "laser/diagnostics.hpp"

namespace heliosk
{
namespace io
{
namespace silo
{
inline void validateVarNames( const std::vector<std::string>& names,
                              const int expected_count,
                              const bool reserve_ibm = false )
{
    if ( static_cast<int>( names.size() ) != expected_count )
    {
        throw std::runtime_error(
            "writeSiloPlotfile: WritePolicy::names() size mismatch" );
    }
    std::set<std::string> unique;
    for ( const auto& name : names )
    {
        if ( name.empty() || !unique.insert( name ).second )
        {
            throw std::runtime_error(
                "writeSiloPlotfile: variable names must be non-empty and "
                "unique" );
        }
        if ( name == "mesh" || name == "amr_level" ||
             ( reserve_ibm &&
               ( name == "volume_fraction" || name == "signed_distance" ||
                 name == "ibm_cell_type" ) ) )
        {
            throw std::runtime_error( "writeSiloPlotfile: variable name '" +
                                      name +
                                      "' collides with reserved object" );
        }
    }
}

} // namespace silo

//---------------------------------------------------------------------------//
//! Freeze geometry, fields and cut cells before the solver can regrid.
template <class WritePolicy, class MeshType, class FieldType>
    requires OutputPolicy<WritePolicy, typename WritePolicy::ModelType> ||
             requires( const FieldType& field,
                       const typename WritePolicy::Params& params ) {
                 WritePolicy::sampleOwned( field, params );
             }
void samplePlotFrame(
    PlotFrame& frame, const MeshType& mesh, const FieldType& state,
    const typename WritePolicy::Params& params, const int step,
    const Scalar time,
    const ibm::CutCellMesh<Scalar, MeshType::num_space_dim,
                           typename FieldType::FieldMemory>* cut_mesh = nullptr,
    const laser::DiagnosticView* laser_fields = nullptr )
{
    constexpr std::size_t NSD = MeshType::num_space_dim;
    static_assert( NSD == Dim );
    constexpr int nout = WritePolicy::ncomp();
    const bool has_ibm = cut_mesh && cut_mesh->isActive();
    frame.cycle = step;
    frame.time = time;
    frame.names = WritePolicy::names();
    silo::validateVarNames( frame.names, nout, has_ibm );
    laser::DiagnosticView::host_mirror_type h_laser;
    if ( laser_fields )
    {
        h_laser = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(),
                                                       *laser_fields );
        frame.names.insert( frame.names.end(), laser::diagnostic_names.begin(),
                            laser::diagnostic_names.end() );
        silo::validateVarNames( frame.names, nout + laser::num_diagnostics,
                                has_ibm );
    }
    const auto fraction = frame.names.size();
    if ( has_ibm )
    {
        frame.names.emplace_back( "volume_fraction" );
        frame.names.emplace_back( "signed_distance" );
    }
    using CutCells =
        ibm::CutCellMesh<Scalar, NSD, typename FieldType::FieldMemory>;
    Kokkos::View<int*, Kokkos::HostSpace> h_blk_cls;
    Kokkos::View<int*, Kokkos::HostSpace> h_to_cut;
    typename CutCells::CellScalars::host_mirror_type h_alpha;
    typename CutCells::CellScalars::host_mirror_type h_phi;
    typename CutCells::CellLabels::host_mirror_type h_ccls;
    if ( has_ibm )
    {
        h_blk_cls = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh->blockClasses() );
        h_to_cut = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace(), cut_mesh->blockToCutIndex() );
        if ( cut_mesh->numCutBlocks() > 0 )
        {
            h_alpha = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->volumeFraction() );
            h_phi = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->signedDistance() );
            h_ccls = Kokkos::create_mirror_view_and_copy(
                Kokkos::HostSpace(), cut_mesh->cellClass() );
        }
    }

    // 1. Sample owned diagnostics on device and copy to host.
    // Projection schemes also need face and auxiliary cell fields. They
    // supply their own sampling pass with the same unghosted LayoutLeft.
    auto dev_sampled = [&]()
    {
        if constexpr ( requires { WritePolicy::sampleOwned( state, params ); } )
            return WritePolicy::sampleOwned( state, params );
        else
            return sampleOwnedOutput<WritePolicy>( state, params );
    }();
    auto host_sampled =
        Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace(), dev_sampled );

    const auto& grid = *mesh.globalGrid();
    const auto& cells = mesh.blockCells();
    const int ng = mesh.haloWidth();
    const auto count = std::accumulate( cells.begin(), cells.end(),
                                        std::size_t{ 1 }, std::multiplies<>() );
    const std::size_t size = count * grid.numLocalLeaves();
    frame.patches.resize( grid.numLocalLeaves() );
    frame.values.resize( frame.names.size() );
    for ( auto& field : frame.values )
        field.resize( size );
    frame.cell_types.resize( has_ibm ? size : 0 );

    for ( int b = 0; b < grid.numLocalLeaves(); ++b )
    {
        const auto& leaf = grid.localLeaf( b );
        auto& patch = frame.patches[b];
        patch.offset = b * count;
        patch.cells = cells;
        patch.level = leaf.level;
        patch.low = grid.blockLowCorner( leaf );
        for ( std::size_t d = 0; d < NSD; ++d )
        {
            patch.spacing[d] = grid.cellSize( leaf.level, d );
            patch.index[d] = static_cast<int>( leaf.coord[d] );
        }

        // LayoutLeft is contiguous within each owned block and component.
        for ( int c = 0; c < nout; ++c )
        {
            const auto* first = host_sampled.data() + ( b * nout + c ) * count;
            std::copy_n( first, count, frame.values[c].data() + patch.offset );
        }
        if ( laser_fields )
            for ( int c = 0; c < laser::num_diagnostics; ++c )
                for ( std::size_t n = 0; n < count; ++n )
                    frame.values[nout + c][patch.offset + n] =
                        h_laser( b, n, c );
        if ( !has_ibm )
            continue;

        auto* alpha = frame.values[fraction].data() + patch.offset;
        auto* phi = frame.values[fraction + 1].data() + patch.offset;
        auto* types = frame.cell_types.data() + patch.offset;
        const int cls = h_blk_cls( b );
        const bool fluid =
            cls == static_cast<int>( ibm::BlockClass::PureFluid );
        if ( fluid || cls == static_cast<int>( ibm::BlockClass::PureSolid ) )
        {
            std::fill_n( alpha, count, fluid ? 1 : 0 );
            std::fill_n( phi, count, fluid ? 1 : -1 );
            std::fill_n( types, count,
                         static_cast<int>( fluid ? ibm::CellClass::Fluid
                                                 : ibm::CellClass::Solid ) );
            continue;
        }
        const int cut = h_to_cut( b );
        for ( std::size_t n = 0; n < count; ++n )
        {
            const int i = ng + n % cells[0];
            const int j = ng + ( n / cells[0] ) % cells[1];
            if constexpr ( NSD == 3 )
            {
                const int k = ng + n / cells[0] / cells[1];
                alpha[n] = h_alpha( cut, i, j, k );
                phi[n] = h_phi( cut, i, j, k );
                types[n] = h_ccls( cut, i, j, k );
            }
            else
            {
                alpha[n] = h_alpha( cut, i, j );
                phi[n] = h_phi( cut, i, j );
                types[n] = h_ccls( cut, i, j );
            }
        }
    }
}

//---------------------------------------------------------------------------//
//! Direct plotfile calls return only after publishing the frame.
template <class WritePolicy, class MeshType, class FieldType>
    requires OutputPolicy<WritePolicy, typename WritePolicy::ModelType> ||
             requires( const FieldType& field,
                       const typename WritePolicy::Params& params ) {
                 WritePolicy::sampleOwned( field, params );
             }
std::string writeSiloPlotfile(
    const MeshType& mesh, const FieldType& state,
    const typename WritePolicy::Params& params, const int step,
    const Scalar time, const SiloConfig& cfg = {},
    const ibm::CutCellMesh<Scalar, MeshType::num_space_dim,
                           typename FieldType::FieldMemory>* cut_mesh = nullptr,
    const laser::DiagnosticView* laser_fields = nullptr )
{
    PlotFrame frame;
    samplePlotFrame<WritePolicy>( frame, mesh, state, params, step, time,
                                  cut_mesh, laser_fields );
    return writePlotFrame( frame, cfg, mesh.globalGrid()->comm() );
}

} // namespace io
} // namespace heliosk

#endif // end HELIOSK_IO_SILO_WRITER_HPP
