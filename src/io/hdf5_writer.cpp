//---------------------------------------------------------------------------//
/*!
  \file hdf5_writer.cpp
  \brief Contiguous HDF5 cell fields and an XDMF spatial patch collection.
*/
#include "io/plot_frame.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string_view>

#include <hdf5.h>

namespace heliosk
{
namespace io
{
namespace hdf5
{
//---------------------------------------------------------------------------//
//! Write one entire array. XDMF reads subranges of this contiguous dataset.
static haddr_t writeArray( hid_t file, const std::string& name, hid_t type,
                           const void* data,
                           std::initializer_list<hsize_t> shape )
{
    const hid_t space = H5Screate_simple( static_cast<int>( shape.size() ),
                                          shape.begin(), nullptr );
    if ( space < 0 )
        throw std::runtime_error( "Invalid HDF5 dimensions for " + name );
    const hid_t dataset = H5Dcreate2( file, name.c_str(), type, space,
                                      H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT );
    const bool closed = H5Sclose( space ) >= 0;
    if ( dataset < 0 )
        throw std::runtime_error( "Cannot create HDF5 dataset " + name );
    const bool written =
        H5Dwrite( dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data ) >= 0;
    const auto offset = H5Dget_offset( dataset );
    if ( H5Dclose( dataset ) < 0 || !closed || !written ||
         offset == HADDR_UNDEF )
        throw std::runtime_error( "Cannot write HDF5 dataset " + name );
    return offset;
}

//---------------------------------------------------------------------------//
static std::string xmlText( std::string_view name )
{
    std::string text;
    for ( char c : name )
        switch ( c )
        {
        case '&':
            text += "&amp;";
            break;
        case '<':
            text += "&lt;";
            break;
        case '>':
            text += "&gt;";
            break;
        case '"':
            text += "&quot;";
            break;
        default:
            text += c;
        }
    return text;
}

//---------------------------------------------------------------------------//
//! A byte address and type describe the entire cell field across all patches.
struct CellField
{
    std::string name;
    haddr_t start;
    bool integer;
};

//---------------------------------------------------------------------------//
static void writeXdmf( const PlotFrame& frame, std::filesystem::path path,
                       const std::vector<CellField>& fields )
{
    const auto file = xmlText( path.filename().string() );
    std::ofstream xml;
    xml.exceptions( std::ios::failbit | std::ios::badbit );
    xml.imbue( std::locale::classic() );
    xml.open( path.replace_extension( ".xdmf" ) );
    xml << std::setprecision( std::numeric_limits<Scalar>::max_digits10 )
        << "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\"><Domain>\n"
        << "<Grid Name=\"AMR\" GridType=\"Collection\" "
           "CollectionType=\"Spatial\">\n"
        << "<Time Value=\"" << frame.time << "\"/>\n"
        << "<Information Name=\"cycle\" Value=\"" << frame.cycle << "\"/>\n";
    const auto endian =
        H5Tget_order( H5T_NATIVE_DOUBLE ) == H5T_ORDER_LE ? "Little" : "Big";
    for ( std::size_t i = 0; i < frame.patches.size(); ++i )
    {
        const auto& patch = frame.patches[i];
        // Dimensions are in KJI order. Explicit axes keep a 2D mesh in XY.
        xml << "<Grid Name=\"patch_" << i << "\" GridType=\"Uniform\">\n"
            << "<Topology TopologyType=\"" << Dim
            << "DRectMesh\" Dimensions=\"";
        std::string shape;
        for ( std::size_t d = Dim; d-- > 0; )
        {
            xml << patch.cells[d] + 1 << ( d ? " " : "" );
            shape += std::to_string( patch.cells[d] ) + ( d ? " " : "" );
        }
        xml << "\"/>\n<Geometry GeometryType=\""
            << ( Dim == 2 ? "VXVY" : "VXVYVZ" ) << "\">\n";
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            xml << "<DataItem Format=\"XML\" NumberType=\"Float\" Precision=\""
                << sizeof( Scalar ) << "\" Dimensions=\"" << patch.cells[d] + 1
                << "\">";
            for ( int j = 0; j <= patch.cells[d]; ++j )
                xml << ' ' << patch.low[d] + j * patch.spacing[d];
            xml << "</DataItem>\n";
        }
        xml << "</Geometry>\n";
        // Binary + Seek avoids a reader-specific HyperSlab reshape and reads
        // only the selected patch, without duplicating the HDF5 field.
        for ( const auto& field : fields )
        {
            const auto bytes = field.integer ? sizeof( int ) : sizeof( Scalar );
            xml << "<Attribute Name=\"" << field.name
                << "\" AttributeType=\"Scalar\" Center=\"Cell\">\n"
                << "<DataItem Format=\"Binary\" NumberType=\""
                << ( field.integer ? "Int" : "Float" ) << "\" Precision=\""
                << bytes << "\" Dimensions=\"" << shape << "\" Endian=\""
                << endian << "\" Seek=\"" << field.start + patch.offset * bytes
                << "\">" << file << "</DataItem>\n</Attribute>\n";
        }
        xml << "</Grid>\n";
    }
    xml << "</Grid>\n</Domain></Xdmf>\n";
    xml.close();
}
} // namespace hdf5

//---------------------------------------------------------------------------//
void writeHdf5Frame( const PlotFrame& frame, const std::filesystem::path& path )
{
    using hdf5::writeArray;
    const std::size_t n = frame.patches.size();
    std::vector<std::uint64_t> offset( n );
    std::vector<int> level( n ), index( n * Dim ), cells( n * Dim );
    std::vector<Scalar> low( n * Dim ), spacing( n * Dim );
    std::size_t count = 0;
    for ( std::size_t i = 0; i < n; ++i )
    {
        const auto& p = frame.patches[i];
        offset[i] = p.offset;
        level[i] = p.level;
        std::size_t size = 1;
        for ( std::size_t d = 0; d < Dim; ++d )
        {
            index[i * Dim + d] = p.index[d];
            cells[i * Dim + d] = p.cells[d];
            low[i * Dim + d] = p.low[d];
            spacing[i * Dim + d] = p.spacing[d];
            size *= p.cells[d];
        }
        count += size;
    }
    if ( !count )
        throw std::invalid_argument( "Empty HDF5 frame" );

    std::vector<int> levels( count );
    for ( std::size_t i = 0; i < n; ++i )
        std::fill( levels.begin() + offset[i],
                   levels.begin() + ( i + 1 < n ? offset[i + 1] : count ),
                   level[i] );

    std::vector<hdf5::CellField> fields;
    const auto real = sizeof( Scalar ) == sizeof( double ) ? H5T_NATIVE_DOUBLE
                                                           : H5T_NATIVE_FLOAT;
    const hid_t file = H5Fcreate( path.string().c_str(), H5F_ACC_TRUNC,
                                  H5P_DEFAULT, H5P_DEFAULT );
    if ( file < 0 )
        throw std::runtime_error( "Cannot create " + path.string() );
    try
    {
        writeArray( file, "cycle", H5T_NATIVE_INT, &frame.cycle, { 1 } );
        writeArray( file, "time", real, &frame.time, { 1 } );
        writeArray( file, "offset", H5T_NATIVE_UINT64, offset.data(), { n } );
        writeArray( file, "level", H5T_NATIVE_INT, level.data(), { n } );
        writeArray( file, "index", H5T_NATIVE_INT, index.data(), { n, Dim } );
        writeArray( file, "cells", H5T_NATIVE_INT, cells.data(), { n, Dim } );
        writeArray( file, "low", real, low.data(), { n, Dim } );
        writeArray( file, "spacing", real, spacing.data(), { n, Dim } );
        const auto group =
            H5Gcreate2( file, "fields", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT );
        if ( group < 0 || H5Gclose( group ) < 0 )
            throw std::runtime_error( "Cannot create HDF5 field group" );
        const auto write_field =
            [&]( const std::string& name, hid_t type, const void* data )
        {
            const auto start =
                writeArray( file, "fields/" + name, type, data, { count } );
            fields.push_back(
                { hdf5::xmlText( name ), start, type == H5T_NATIVE_INT } );
        };
        for ( std::size_t c = 0; c < frame.names.size(); ++c )
            write_field( frame.names[c], real, frame.values[c].data() );
        write_field( "amr_level", H5T_NATIVE_INT, levels.data() );
        if ( !frame.cell_types.empty() )
            write_field( "ibm_cell_type", H5T_NATIVE_INT,
                         frame.cell_types.data() );
    }
    catch ( ... )
    {
        H5Fclose( file );
        throw;
    }
    if ( H5Fclose( file ) < 0 )
        throw std::runtime_error( "Cannot close " + path.string() );
    hdf5::writeXdmf( frame, path, fields );
}
} // namespace io
} // namespace heliosk
