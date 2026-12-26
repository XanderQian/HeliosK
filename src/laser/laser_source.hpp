//---------------------------------------------------------------------------//
/*!
  \file laser_source.hpp
  \brief Incident light shared by volume heating and surface recoil.

  Powers are in W in 3D and W/m of omitted depth in planar 2D. Pulse
  integrals use the same convention for energy (J and J/m respectively).
*/
#ifndef HELIOSK_LASER_LASER_SOURCE_HPP
#define HELIOSK_LASER_LASER_SOURCE_HPP

#include "math/precision.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace heliosk
{
namespace laser
{
//---------------------------------------------------------------------------//
struct Pulse
{
    int id = 0;
    std::string type = "piecewise_linear";
    std::vector<std::array<Scalar, 2>> points;
    Scalar peak_power = 0.0;
    Scalar start = 0.0;
    Scalar end = 0.0;
    Scalar center = 0.0;
    Scalar sigma = 1.0;

    Scalar integral( Scalar a, Scalar b ) const;
    Scalar nextEvent( Scalar t ) const;
};

//---------------------------------------------------------------------------//
//! Relative modulation A cos(m phi - phase), with phase in radians.
struct AzimuthalMode
{
    int m;
    Scalar amplitude, phase;
};

//! Right-handed transverse basis. The input axis must be normalized.
struct TransverseFrame
{
    std::array<Scalar, 3> first{}, second{};

    explicit TransverseFrame( const std::array<Scalar, 3>& axis );
};

//! Unit background plus the prescribed modes, unchanged on the axis.
Scalar azimuthalFactor( const std::vector<AzimuthalMode>& modes, Scalar x,
                        Scalar y );

struct Beam
{
    int id = 0;
    int pulse_id = 0;
    Scalar wavelength = 0.351e-6;
    int num_rays = 1024;
    std::string grid_type = "uniform_1d";
    std::string profile = "uniform";
    Scalar super_gaussian_exp = 4.0;
    std::array<Scalar, Dim> lens_position{};
    std::array<Scalar, Dim> target_position{};
    std::array<Scalar, Dim - 1> lens_semi_axes{};
    std::array<Scalar, Dim - 1> target_semi_axes{};
    std::array<Scalar, Dim - 1> decay_radii{};
    std::vector<AzimuthalMode> azimuthal_modes;
};

//---------------------------------------------------------------------------//
//! One aperture sample in SI coordinates, before clipping to the mesh.
struct IncidentRay
{
    std::array<Scalar, Dim> origin{};    //! Point on the lens.
    std::array<Scalar, Dim> direction{}; //! Unit vector toward the target.
    Scalar weight = 0;                   //! Fraction of the beam power.
};

/*!
  \brief Sample a beam with total weight one.
  \param random_seed Common random seed for statistical aperture sampling.
  \param sample_step Step index used to reproduce the sampled directions.
  \param axisymmetric Sample equal-area annuli of a coaxial circular beam.
  \return An empty vector for a degenerate beam or unresolvable profile.
*/
std::vector<IncidentRay> incidentRays( const Beam& beam,
                                       std::uint64_t random_seed,
                                       int sample_step,
                                       bool axisymmetric = false );

//---------------------------------------------------------------------------//
//! Aperture, timing and sampling settings independent of the target material.
struct LaserSource
{
    bool enabled = false;
    std::uint64_t random_seed = 179424673;
    std::vector<Pulse> pulses;
    std::vector<Beam> beams;
};

/*!
  \brief Read the pulse and beam definitions for an enabled light source.
  \param node The laser mapping, with times in seconds and lengths in metres.
  \param source Destination. The calling model controls source activation.
*/
void parseBeams( const YAML::Node& node, LaserSource& source );

} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_LASER_SOURCE_HPP
