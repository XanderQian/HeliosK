//---------------------------------------------------------------------------//
/*!
  \file laser_config.hpp
  \brief Plasma, material and energy deposition settings for compressible flow.
*/
#ifndef HELIOSK_LASER_LASER_CONFIG_HPP
#define HELIOSK_LASER_LASER_CONFIG_HPP

#include "laser/laser_source.hpp"
#include "laser/metal_optics.hpp"
#include "physics/physical_constants.hpp"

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
#ifdef HELIOSK_MODEL_FEOS
    Scalar atomic_mass_A = physics::tin_atomic_weight;
#else
    Scalar atomic_mass_A = 12.0;
#endif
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
    Scalar ambient_temperature = 0.0;
};

//---------------------------------------------------------------------------//
//! Compressible energy deposition extends the shared incident light settings.
struct LaserConfig : LaserSource
{
    PlasmaConfig plasma;
    DropletConfig droplet;
    MetalOptics metal_optics;
    bool hybrid_helmholtz = false;
    Scalar critical_fraction = 0.9; //!< Switch from rays to waves at ne/nc.
    Scalar p_fraction = 0.5;        //!< Incoherent p-polarized power fraction.
    Scalar kds = 1.0; //!< Drude-Sommerfeld constant, zero for hot Spitzer.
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
    int write_ray_paths_every = 0;
    int max_path_points = 128;
    std::string summary_csv;
};

//! Parse SI pulse, beam and single-temperature optical settings.
LaserConfig parseLaserInput( const YAML::Node& root, Scalar eos_gamma );
} // namespace laser
} // namespace heliosk

#endif // end HELIOSK_LASER_LASER_CONFIG_HPP
