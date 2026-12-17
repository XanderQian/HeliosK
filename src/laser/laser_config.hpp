#ifndef HELIOSK_LASER_LASER_CONFIG_HPP
#define HELIOSK_LASER_LASER_CONFIG_HPP

#include "laser/metal_optics.hpp"
#include "types.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

/*! \file laser_config.hpp
    \brief SI plasma, pulse, beam, deposition and diagnostic parameters. */
namespace heliosk
{
namespace laser
{
enum class CoulombLog
{
    Spitzer,
    QuantumLaser
};

struct PlasmaConfig
{
    Scalar atomic_mass_A = 12.0;
    Scalar ionization_Z = 6.0;
    Scalar temperature_floor = 300.0;
};

//! Smooth circular/spherical fluid target; this does not select a liquid EOS.
struct DropletConfig
{
    bool enabled = false;
    std::array<Scalar, Dim> center{};
    Scalar radius = 0.0;
    Scalar interface_width = 0.0;
    Scalar density = 0.0;
    Scalar ambient_density = 0.0;
    Scalar temperature = 0.0;
};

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
  \return An empty vector for a degenerate beam or unresolvable profile.
*/
std::vector<IncidentRay>
incidentRays( const Beam& beam, std::uint64_t random_seed, int sample_step );

//---------------------------------------------------------------------------//
struct LaserConfig
{
    bool enabled = false;
    PlasmaConfig plasma;
    DropletConfig droplet;
    MetalOptics metal_optics;
    CoulombLog coulomb_log_model = CoulombLog::QuantumLaser;
    Scalar coulomb_log_min = 2.0;
    Scalar cell_wall_thickness_frac = 1.0e-8;
    Scalar power_cutoff_fraction = 1.0e-10;
    int max_steps_per_launch = 128;
    int max_steps_per_ray = 100000;
    int max_global_hops = 4096;
    Scalar dt_heating_cfl = 0.2;
    int max_source_substeps = 4096;
    std::string coupling = "lie";
    std::string hydro_scheme = "configured";
    bool track_critical_surface = false;
    Scalar refine_low = 0.1;
    Scalar refine_high = 2.0;
    Scalar deposition_refine_threshold = 0.0;
    bool write_silo_fields = true;
    bool device_aware_mpi = false;
    std::uint64_t random_seed = 179424673;
    int write_ray_paths_every = 0;
    int max_path_points = 128;
    std::string summary_csv;
    std::vector<Pulse> pulses;
    std::vector<Beam> beams;
};

/*!
  \brief Read pulses, beams and the sampling seed without plasma assumptions.
  \param node The laser mapping, with times in seconds and lengths in metres.
  \param config Destination. Other laser settings are preserved.
*/
void parseBeams( const YAML::Node& node, LaserConfig& config );

//! Parse SI pulse, beam and single-temperature optical settings.
LaserConfig parseLaserInput( const YAML::Node& root, Scalar eos_gamma );
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_LASER_CONFIG_HPP
