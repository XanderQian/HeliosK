//---------------------------------------------------------------------------//
/*!
  \file test_hdf5_writer.cpp
  \brief Validate bulk cell fields and the XDMF addresses of individual patches.
*/
#ifdef HELIOSK_ENABLE_HDF5
#include "io/plot_series.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>

#include <catch2/catch_test_macros.hpp>
#include <hdf5.h>

namespace heliosk
{
namespace io
{
//---------------------------------------------------------------------------//
TEST_CASE( "HDF5 and XDMF expose identical AMR patch data", "[io][hdf5]" )
{
    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const auto dir =
        std::filesystem::temp_directory_path() /
        ( "heliosk_hdf5_" + std::to_string( rank ) + "_" +
          std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count() ) );
    SiloConfig cfg;
    cfg.format = PlotFormat::Hdf5;
    cfg.prefix = "a&b";
    cfg.output_dir = dir.string();
    cfg.asynchronous = true;
    PlotSeries series( cfg, MPI_COMM_NULL );

    PlotFrame frame;
    PlotPatch patch{};
    patch.cells.fill( 1 );
    patch.cells[0] = 3;
    patch.cells[1] = 2;
    patch.spacing.fill( 0.5 );
    patch.low[0] = -1;
    frame.patches.push_back( patch );
    patch.level = 1;
    patch.index[0] = 3;
    patch.cells[0] = 2;
    patch.cells[1] = 1;
    patch.spacing.fill( 0.25 );
    patch.low[0] = 0.5;
    patch.offset = 6;
    frame.patches.push_back( patch );
    frame.names = { "rho" };
    frame.values = { { 1, 2, 3, 4, 5, 6, 7, 8 } };
    frame.cell_types = { 0, 0, 1, 2, 0, 1, 0, 2 };
    series.nextFrame() = frame;
    series.publish();
    frame.cycle = 7;
    frame.time = 0.125;
    frame.values[0][6] = 17;
    series.nextFrame() = frame;
    series.publish();
    series.finish();

    const auto text = [&]( const char* name )
    {
        std::ifstream in( dir / name );
        REQUIRE( in.good() );
        return std::string( std::istreambuf_iterator<char>( in ), {} );
    };
    const auto manifest = text( "a&b.xdmf.series" );
    REQUIRE( manifest.find( "a&b00007.xdmf" ) != std::string::npos );
    CHECK( manifest.find( "a&b00000.xdmf" ) <
           manifest.find( "a&b00007.xdmf" ) );
    const auto xml = text( "a&b00007.xdmf" );
    CHECK( xml.find( "<Time Value=\"0.125\"/>" ) != std::string::npos );
    CHECK( xml.find( Dim == 2 ? "2DRectMesh\" Dimensions=\"3 4\""
                              : "3DRectMesh\" Dimensions=\"2 3 4\"" ) !=
           std::string::npos );
    CHECK( xml.find( "> -1 -0.5 0 0.5</DataItem>" ) != std::string::npos );

    const auto path = dir / "a&b00007.h5";
    const auto file =
        H5Fopen( path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT );
    REQUIRE( file >= 0 );
    const auto check = [&]( const char* name, hid_t type, const auto& expected )
    {
        const auto field = H5Dopen2( file, name, H5P_DEFAULT );
        REQUIRE( field >= 0 );
        const auto space = H5Dget_space( field );
        REQUIRE( H5Sget_simple_extent_npoints( space ) ==
                 static_cast<hssize_t>( expected.size() ) );
        auto values = expected;
        std::fill( values.begin(), values.end(), -1 );
        CHECK( H5Dread( field, type, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                        values.data() ) >= 0 );
        CHECK( values == expected );
        const auto offset = H5Dget_offset( field );
        CHECK( H5Sclose( space ) >= 0 );
        CHECK( H5Dclose( field ) >= 0 );
        return offset;
    };
    check( "cycle", H5T_NATIVE_INT, std::vector<int>{ 7 } );
    check( "time", H5T_NATIVE_DOUBLE, std::vector<double>{ 0.125 } );
    check( "offset", H5T_NATIVE_INT, std::vector<int>{ 0, 6 } );
    check( "level", H5T_NATIVE_INT, std::vector<int>{ 0, 1 } );
    const auto density =
        check( "fields/rho", H5T_NATIVE_DOUBLE, frame.values[0] );
    check( "fields/amr_level", H5T_NATIVE_INT,
           std::vector<int>{ 0, 0, 0, 0, 0, 0, 1, 1 } );
    const auto labels =
        check( "fields/ibm_cell_type", H5T_NATIVE_INT, frame.cell_types );
    CHECK( H5Fclose( file ) >= 0 );

    // The visualization reader must land on the second patch's first cell.
    const auto second = xml.find( "<Grid Name=\"patch_1\"" );
    REQUIRE( second != std::string::npos );
    for ( auto start :
          { density + 6 * sizeof( Scalar ), labels + 6 * sizeof( int ) } )
        CHECK( xml.find( "Seek=\"" + std::to_string( start ) +
                             "\">a&amp;b00007.h5</DataItem>",
                         second ) != std::string::npos );
    std::ifstream raw( path, std::ios::binary );
    raw.seekg( density + 6 * sizeof( Scalar ) );
    Scalar value = 0;
    raw.read( reinterpret_cast<char*>( &value ), sizeof( value ) );
    CHECK( value == 17 );
    raw.close();

    frame.cycle++;
    frame.values[0].pop_back();
    series.nextFrame() = frame;
    series.publish();
    CHECK_THROWS_AS( series.finish(), std::invalid_argument );
    CHECK( text( "a&b.xdmf.series" ) == manifest );
    std::filesystem::remove_all( dir );
}
} // namespace io
} // namespace heliosk
#endif // end HELIOSK_ENABLE_HDF5
