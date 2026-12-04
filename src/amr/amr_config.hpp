#ifndef HELIOSK_AMR_AMR_CONFIG_HPP
#define HELIOSK_AMR_AMR_CONFIG_HPP

#include <array>

#include "types.hpp"

namespace heliosk
{
namespace amr
{

//---------------------------------------------------------------------------//
/*!
  \file amr_config.hpp
  \brief Runtime configuration for multi-level octree/quadtree AMR.
*/
struct AmrConfig
{
    //! Master switch: false runs single-level multi-block mode (max_level = 0).
    bool enabled = false;
    //! Finest refinement level above the root grid (0 = uniform multi-block).
    int max_level = 0;
    //! Logical cell count per block along each axis (0 = infer from ncells).
    std::array<int, Dim> block_cells{};
    //! Permission to refine each spatial axis by 2x per level.
    std::array<bool, Dim> refine_dim{};
    //! Steps between dynamic regrids (0 = static refinement at t = 0 only).
    int regrid_interval = 5;
    //! Dimensionless Lohner indicator threshold above which blocks refine.
    Scalar refine_threshold = Scalar( 0.2 );
    //! Dimensionless Lohner indicator threshold below which siblings coarsen.
    Scalar derefine_threshold = Scalar( 0.05 );
    //! Noise filter constant in the Lohner second-derivative denominator.
    Scalar lohner_eps = Scalar( 0.01 );
    //! Extra layers of neighbor blocks protected/refined around flagged blocks.
    int safety_zone = 1;

    AmrConfig()
    {
        block_cells.fill( 0 );
        refine_dim.fill( true );
    }

    int effectiveMaxLevel() const noexcept { return enabled ? max_level : 0; }
};

} // namespace amr
} // namespace heliosk

#endif // end HELIOSK_AMR_AMR_CONFIG_HPP
