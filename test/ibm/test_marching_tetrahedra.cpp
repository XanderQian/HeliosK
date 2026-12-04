#include <cmath>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "ibm/marching_tetrahedra.hpp"

using heliosk::Dim;
using heliosk::Scalar;
using heliosk::ibm::clipCell2D;
using heliosk::ibm::clipCell3D;
using heliosk::ibm::clipLowFaces2D;
using heliosk::ibm::clipLowFaces3D;

TEST_CASE( "Marching Tetrahedra / Triangles converge at second order on "
           "circle/sphere",
           "[ibm][mt]" )
{
    const Scalar R = Scalar( 0.25 );
    const Scalar cx = Scalar( 0.5 ), cy = Scalar( 0.5 ), cz = Scalar( 0.5 );

    std::vector<int> resolutions = { 16, 32, 64 };
    std::vector<Scalar> errors;

    const Scalar exact_solid =
        ( Dim == 3 ) ? ( Scalar( 4.0 ) / Scalar( 3.0 ) * M_PI * R * R * R )
                     : ( M_PI * R * R );

    for ( const int N : resolutions )
    {
        const Scalar h = Scalar( 1.0 ) / static_cast<Scalar>( N );
        Scalar solid_vol = Scalar( 0.0 );

        if constexpr ( Dim == 3 )
        {
            const Scalar cell_vol = h * h * h;
            for ( int k = 0; k < N; ++k )
                for ( int j = 0; j < N; ++j )
                    for ( int i = 0; i < N; ++i )
                    {
                        Scalar phi[8];
                        for ( int oz = 0; oz < 2; ++oz )
                            for ( int oy = 0; oy < 2; ++oy )
                                for ( int ox = 0; ox < 2; ++ox )
                                {
                                    const Scalar x = ( i + ox ) * h - cx;
                                    const Scalar y = ( j + oy ) * h - cy;
                                    const Scalar z = ( k + oz ) * h - cz;
                                    phi[( oz << 2 ) | ( oy << 1 ) | ox] =
                                        std::sqrt( x * x + y * y + z * z ) - R;
                                }
                        Scalar alpha = 0.0, wall_area = 0.0;
                        Scalar beta[3]{}, wn[3]{};
                        clipCell3D( phi, h, h, h, alpha, beta, wall_area, wn );
                        REQUIRE( alpha >= Scalar( 0.0 ) );
                        REQUIRE( alpha <= Scalar( 1.0 ) );
                        for ( int d = 0; d < 3; ++d )
                        {
                            REQUIRE( beta[d] >= Scalar( 0.0 ) );
                            REQUIRE( beta[d] <= Scalar( 1.0 ) );
                        }
                        solid_vol += ( Scalar( 1.0 ) - alpha ) * cell_vol;
                    }
        }
        else
        {
            const Scalar cell_vol = h * h;
            for ( int j = 0; j < N; ++j )
                for ( int i = 0; i < N; ++i )
                {
                    Scalar phi[4];
                    for ( int oy = 0; oy < 2; ++oy )
                        for ( int ox = 0; ox < 2; ++ox )
                        {
                            const Scalar x = ( i + ox ) * h - cx;
                            const Scalar y = ( j + oy ) * h - cy;
                            phi[( oy << 1 ) | ox] =
                                std::sqrt( x * x + y * y ) - R;
                        }
                    Scalar alpha = 0.0, wall_area = 0.0;
                    Scalar beta[2]{}, wn[2]{};
                    clipCell2D( phi, h, h, alpha, beta, wall_area, wn );
                    REQUIRE( alpha >= Scalar( 0.0 ) );
                    REQUIRE( alpha <= Scalar( 1.0 ) );
                    for ( int d = 0; d < 2; ++d )
                    {
                        REQUIRE( beta[d] >= Scalar( 0.0 ) );
                        REQUIRE( beta[d] <= Scalar( 1.0 ) );
                    }
                    solid_vol += ( Scalar( 1.0 ) - alpha ) * cell_vol;
                }
        }
        errors.push_back( std::abs( solid_vol - exact_solid ) );
    }

    // Second-order volume convergence across O(h^2).
    const Scalar ratio = errors[1] / errors[2];
    REQUIRE( ratio > Scalar( 3.5 ) );
}

TEST_CASE( "Marching Tetrahedra face apertures match across shared faces and "
           "tolerate exact zero phi corners",
           "[ibm][mt]" )
{
    const Scalar h = Scalar( 0.1 );
    if constexpr ( Dim == 3 )
    {
        Scalar phi_left[8] = { -0.2, 0.0, -0.1, 0.2, -0.3, 0.1, -0.2, 0.3 };
        Scalar phi_right[8] = { phi_left[1], 0.5, phi_left[3], 0.6,
                                phi_left[5], 0.7, phi_left[7], 0.8 };
        Scalar aL, wL, bL[3], wnL[3];
        Scalar aR, wR, bR[3], wnR[3];
        clipCell3D( phi_left, h, h, h, aL, bL, wL, wnL );
        clipCell3D( phi_right, h, h, h, aR, bR, wR, wnR );
        REQUIRE( std::isfinite( aL ) );
        REQUIRE( std::isfinite( wL ) );

        Scalar b_high_left[3];
        // Shift left's high x face to right's low x face by calling
        // clipLowFaces3D.
        clipLowFaces3D( phi_right, h, b_high_left );
        REQUIRE( b_high_left[0] == Catch::Approx( bR[0] ).margin( 1.0e-15 ) );
    }
    else
    {
        Scalar phi_left[4] = { -0.2, 0.0, -0.1, 0.3 };
        Scalar phi_right[4] = { phi_left[1], 0.5, phi_left[3], 0.6 };
        Scalar aL, wL, bL[2], wnL[2];
        Scalar aR, wR, bR[2], wnR[2];
        clipCell2D( phi_left, h, h, aL, bL, wL, wnL );
        clipCell2D( phi_right, h, h, aR, bR, wR, wnR );
        REQUIRE( std::isfinite( aL ) );
        Scalar b_high_left[2];
        clipLowFaces2D( phi_right, h, b_high_left );
        REQUIRE( b_high_left[0] == Catch::Approx( bR[0] ).margin( 1.0e-15 ) );
    }
}
