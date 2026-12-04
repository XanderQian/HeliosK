#ifndef HELIOSK_IBM_IBM_CONFIG_HPP
#define HELIOSK_IBM_IBM_CONFIG_HPP

#include <array>
#include <string>
#include <vector>

#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file ibm_config.hpp
  \brief Runtime configuration structures for cut-cell immersed boundaries.
*/
enum class ExtrapolationOrder
{
    Constant,
    Linear
};

//---------------------------------------------------------------------------//
//! Configuration for an imported ASCII or Binary STL triangle surface mesh.
struct StlSurfaceConfig
{
    std::string path;
    Scalar scale = Scalar( 1.0 );
    std::array<Scalar, 3> translate = { Scalar( 0.0 ), Scalar( 0.0 ),
                                        Scalar( 0.0 ) };
    bool invert = false;
    Scalar slice_z = Scalar( 0.0 );
    bool ray_sign_fallback = true;
};

//---------------------------------------------------------------------------//
//! Configuration for an analytical N-sphere (circle in 2D, sphere in 3D).
struct SphereConfig
{
    std::array<Scalar, Dim> center{};
    Scalar radius = Scalar( 0.0 );
    bool invert = false;

    SphereConfig() { center.fill( Scalar( 0.0 ) ); }
};

//---------------------------------------------------------------------------//
//! Configuration for an axis-aligned rectangular box solid or cavity.
struct BoxConfig
{
    std::array<Scalar, Dim> low{};
    std::array<Scalar, Dim> high{};
    bool invert = false;

    BoxConfig()
    {
        low.fill( Scalar( 0.0 ) );
        high.fill( Scalar( 0.0 ) );
    }
};

//---------------------------------------------------------------------------//
//! Configuration for an analytical circular cylinder along coordinate axis.
struct CylinderConfig
{
    std::array<Scalar, 3> center = { Scalar( 0.0 ), Scalar( 0.0 ),
                                     Scalar( 0.0 ) };
    int axis = 2;
    Scalar radius = Scalar( 0.0 );
    Scalar half_height = Scalar( 0.0 );
    bool invert = false;
};

//---------------------------------------------------------------------------//
//! Master cut-cell immersed boundary configuration.
struct IbmConfig
{
    bool enable = false;
    Scalar mix_threshold = Scalar( 0.5 );
    ExtrapolationOrder extrapolation_order = ExtrapolationOrder::Constant;
    std::vector<StlSurfaceConfig> stl_surfaces;
    std::vector<SphereConfig> spheres;
    std::vector<BoxConfig> boxes;
    std::vector<CylinderConfig> cylinders;

    bool hasGeometry() const noexcept
    {
        return enable && ( !stl_surfaces.empty() || !spheres.empty() ||
                           !boxes.empty() || !cylinders.empty() );
    }
};

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_IBM_CONFIG_HPP
