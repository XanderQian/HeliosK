#ifndef HELIOSK_IBM_MARCHING_TETRAHEDRA_HPP
#define HELIOSK_IBM_MARCHING_TETRAHEDRA_HPP

#include <Kokkos_Core.hpp>

#include "types.hpp"

namespace heliosk
{
namespace ibm
{

//---------------------------------------------------------------------------//
/*!
  \file marching_tetrahedra.hpp
  \brief Register-only Kuhn-Freudenthal simplicial cut-cell geometry kernel.

  Splits each 3D hexahedral cell into 6 Kuhn-Freudenthal tetrahedra sharing the
  main diagonal (0,0,0)-(1,1,1), or each 2D cell into 2 Kuhn triangles along
  (0,0)-(1,1), using identical shared-face diagonal triangulations across all
  cells and MPI blocks. Zero lookup tables and zero dynamic memory allocation
  ensure full GPU friendliness.
*/
namespace impl
{

KOKKOS_INLINE_FUNCTION Scalar perturbZeroPhi( const Scalar phi,
                                              const Scalar eps ) noexcept
{
    return ( Kokkos::fabs( phi ) < eps ) ? eps : phi;
}

//! Fluid area fraction of a reference triangle with vertex SDFs (f0, f1, f2).
KOKKOS_INLINE_FUNCTION Scalar triangleFluidFraction( const Scalar f0,
                                                     const Scalar f1,
                                                     const Scalar f2 ) noexcept
{
    const int p0 = ( f0 > Scalar( 0.0 ) ) ? 1 : 0;
    const int p1 = ( f1 > Scalar( 0.0 ) ) ? 1 : 0;
    const int p2 = ( f2 > Scalar( 0.0 ) ) ? 1 : 0;
    const int npos = p0 + p1 + p2;
    if ( npos == 0 )
        return Scalar( 0.0 );
    if ( npos == 3 )
        return Scalar( 1.0 );

    Scalar a = Scalar( 0.0 ), b = Scalar( 0.0 ), c = Scalar( 0.0 );
    if ( npos == 1 )
    {
        if ( p0 )
        {
            a = f0;
            b = f1;
            c = f2;
        }
        else if ( p1 )
        {
            a = f1;
            b = f2;
            c = f0;
        }
        else
        {
            a = f2;
            b = f0;
            c = f1;
        }
        const Scalar t1 = a / ( a - b );
        const Scalar t2 = a / ( a - c );
        return t1 * t2;
    }
    else // npos == 2 (one solid vertex)
    {
        if ( !p0 )
        {
            a = f0;
            b = f1;
            c = f2;
        }
        else if ( !p1 )
        {
            a = f1;
            b = f2;
            c = f0;
        }
        else
        {
            a = f2;
            b = f0;
            c = f1;
        }
        const Scalar t1 = a / ( a - b );
        const Scalar t2 = a / ( a - c );
        return Scalar( 1.0 ) - t1 * t2;
    }
}

//! Fluid length fraction of an edge with endpoint SDFs (fa, fb).
KOKKOS_INLINE_FUNCTION Scalar segmentFluidFraction( const Scalar fa,
                                                    const Scalar fb ) noexcept
{
    const bool pa = ( fa > Scalar( 0.0 ) );
    const bool pb = ( fb > Scalar( 0.0 ) );
    if ( pa && pb )
        return Scalar( 1.0 );
    if ( !pa && !pb )
        return Scalar( 0.0 );
    const Scalar t = fa / ( fa - fb );
    return pa ? t : ( Scalar( 1.0 ) - t );
}

//! Accumulate fluid volume fraction, wall triangle area, and oriented wall
//! area-normal from one 3D Kuhn tetrahedron.
KOKKOS_INLINE_FUNCTION void clipTetrahedron( const Scalar p[4][3],
                                             const Scalar f[4], const Scalar dx,
                                             const Scalar dy, const Scalar dz,
                                             Scalar& vf_accum,
                                             Scalar& wall_area, Scalar& wnx,
                                             Scalar& wny, Scalar& wnz ) noexcept
{
    const int p0 = ( f[0] > Scalar( 0.0 ) ) ? 1 : 0;
    const int p1 = ( f[1] > Scalar( 0.0 ) ) ? 1 : 0;
    const int p2 = ( f[2] > Scalar( 0.0 ) ) ? 1 : 0;
    const int p3 = ( f[3] > Scalar( 0.0 ) ) ? 1 : 0;
    const int npos = p0 + p1 + p2 + p3;
    if ( npos == 0 )
        return;
    if ( npos == 4 )
    {
        vf_accum += Scalar( 1.0 );
        return;
    }

    auto accumulateTri = [&]( const Scalar q0[3], const Scalar q1[3],
                              const Scalar q2[3], const Scalar ref_fluid[3] )
    {
        const Scalar ux = ( q1[0] - q0[0] ) * dx;
        const Scalar uy = ( q1[1] - q0[1] ) * dy;
        const Scalar uz = ( q1[2] - q0[2] ) * dz;
        const Scalar vx = ( q2[0] - q0[0] ) * dx;
        const Scalar vy = ( q2[1] - q0[1] ) * dy;
        const Scalar vz = ( q2[2] - q0[2] ) * dz;

        Scalar cx = uy * vz - uz * vy;
        Scalar cy = uz * vx - ux * vz;
        Scalar cz = ux * vy - uy * vx;

        const Scalar rx = ( ref_fluid[0] - q0[0] ) * dx;
        const Scalar ry = ( ref_fluid[1] - q0[1] ) * dy;
        const Scalar rz = ( ref_fluid[2] - q0[2] ) * dz;
        if ( cx * rx + cy * ry + cz * rz < Scalar( 0.0 ) )
        {
            cx = -cx;
            cy = -cy;
            cz = -cz;
        }
        const Scalar mag = Kokkos::sqrt( cx * cx + cy * cy + cz * cz );
        wall_area += Scalar( 0.5 ) * mag;
        wnx += Scalar( 0.5 ) * cx;
        wny += Scalar( 0.5 ) * cy;
        wnz += Scalar( 0.5 ) * cz;
    };

    if ( npos == 1 || npos == 3 )
    {
        const bool single_pos = ( npos == 1 );
        int idx[4] = { 0, 1, 2, 3 };
        const int flags[4] = { p0, p1, p2, p3 };
        const int target = single_pos ? 1 : 0;
        if ( flags[1] == target )
        {
            idx[0] = 1;
            idx[1] = 0;
        }
        else if ( flags[2] == target )
        {
            idx[0] = 2;
            idx[2] = 0;
        }
        else if ( flags[3] == target )
        {
            idx[0] = 3;
            idx[3] = 0;
        }

        const Scalar fa = f[idx[0]];
        const Scalar tab = fa / ( fa - f[idx[1]] );
        const Scalar tac = fa / ( fa - f[idx[2]] );
        const Scalar tad = fa / ( fa - f[idx[3]] );

        vf_accum += single_pos ? ( tab * tac * tad )
                               : ( Scalar( 1.0 ) - tab * tac * tad );

        Scalar q1[3], q2[3], q3[3], ref_fluid[3];
        for ( int d = 0; d < 3; ++d )
        {
            q1[d] = p[idx[0]][d] + tab * ( p[idx[1]][d] - p[idx[0]][d] );
            q2[d] = p[idx[0]][d] + tac * ( p[idx[2]][d] - p[idx[0]][d] );
            q3[d] = p[idx[0]][d] + tad * ( p[idx[3]][d] - p[idx[0]][d] );
            ref_fluid[d] = single_pos ? p[idx[0]][d] : p[idx[1]][d];
        }
        accumulateTri( q1, q2, q3, ref_fluid );
    }
    else // npos == 2 (two fluid, two solid vertices)
    {
        int pos_idx[2], neg_idx[2];
        int np = 0, nn = 0;
        for ( int v = 0; v < 4; ++v )
        {
            if ( f[v] > Scalar( 0.0 ) )
                pos_idx[np++] = v;
            else
                neg_idx[nn++] = v;
        }
        const int a = pos_idx[0], b = pos_idx[1];
        const int c = neg_idx[0], d = neg_idx[1];

        const Scalar tac = f[a] / ( f[a] - f[c] );
        const Scalar tad = f[a] / ( f[a] - f[d] );
        const Scalar tbc = f[b] / ( f[b] - f[c] );
        const Scalar tbd = f[b] / ( f[b] - f[d] );

        vf_accum += tac * tad + ( Scalar( 1.0 ) - tac ) * tbc * tbd +
                    tac * tbd * ( Scalar( 1.0 ) - tad );

        Scalar qac[3], qad[3], qbc[3], qbd[3];
        for ( int k = 0; k < 3; ++k )
        {
            qac[k] = p[a][k] + tac * ( p[c][k] - p[a][k] );
            qad[k] = p[a][k] + tad * ( p[d][k] - p[a][k] );
            qbc[k] = p[b][k] + tbc * ( p[c][k] - p[b][k] );
            qbd[k] = p[b][k] + tbd * ( p[d][k] - p[b][k] );
        }
        accumulateTri( qac, qad, qbd, p[a] );
        accumulateTri( qac, qbd, qbc, p[a] );
    }
}

} // namespace impl

//---------------------------------------------------------------------------//
//! Clip a 3D hexahedral cell using Kuhn-Freudenthal 6-tetrahedra splitting.
//! Corner ordering: corner[(iz << 2) | (iy << 1) | ix] for ix,iy,iz in {0,1}.
KOKKOS_INLINE_FUNCTION void clipCell3D( const Scalar phi_raw[8],
                                        const Scalar dx, const Scalar dy,
                                        const Scalar dz, Scalar& alpha,
                                        Scalar beta_low[3], Scalar& wall_area,
                                        Scalar wall_normal[3] ) noexcept
{
    const Scalar min_dx = Kokkos::fmin( dx, Kokkos::fmin( dy, dz ) );
    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;

    Scalar phi[8];
    int npos = 0;
    for ( int c = 0; c < 8; ++c )
    {
        phi[c] = impl::perturbZeroPhi( phi_raw[c], eps );
        if ( phi[c] > Scalar( 0.0 ) )
            ++npos;
    }

    if ( npos == 8 )
    {
        alpha = Scalar( 1.0 );
        beta_low[0] = Scalar( 1.0 );
        beta_low[1] = Scalar( 1.0 );
        beta_low[2] = Scalar( 1.0 );
        wall_area = Scalar( 0.0 );
        wall_normal[0] = Scalar( 1.0 );
        wall_normal[1] = Scalar( 0.0 );
        wall_normal[2] = Scalar( 0.0 );
        return;
    }
    if ( npos == 0 )
    {
        alpha = Scalar( 0.0 );
        beta_low[0] = Scalar( 0.0 );
        beta_low[1] = Scalar( 0.0 );
        beta_low[2] = Scalar( 0.0 );
        wall_area = Scalar( 0.0 );
        wall_normal[0] = Scalar( 1.0 );
        wall_normal[1] = Scalar( 0.0 );
        wall_normal[2] = Scalar( 0.0 );
        return;
    }

    // Low faces (d = 0, 1, 2) using identical Kuhn diagonals.
    beta_low[0] = Scalar( 0.5 ) *
                  ( impl::triangleFluidFraction( phi[0], phi[2], phi[6] ) +
                    impl::triangleFluidFraction( phi[0], phi[6], phi[4] ) );
    beta_low[1] = Scalar( 0.5 ) *
                  ( impl::triangleFluidFraction( phi[0], phi[4], phi[5] ) +
                    impl::triangleFluidFraction( phi[0], phi[5], phi[1] ) );
    beta_low[2] = Scalar( 0.5 ) *
                  ( impl::triangleFluidFraction( phi[0], phi[1], phi[3] ) +
                    impl::triangleFluidFraction( phi[0], phi[3], phi[2] ) );

    constexpr Scalar coords[8][3] = {
        { Scalar( 0.0 ), Scalar( 0.0 ), Scalar( 0.0 ) },
        { Scalar( 1.0 ), Scalar( 0.0 ), Scalar( 0.0 ) },
        { Scalar( 0.0 ), Scalar( 1.0 ), Scalar( 0.0 ) },
        { Scalar( 1.0 ), Scalar( 1.0 ), Scalar( 0.0 ) },
        { Scalar( 0.0 ), Scalar( 0.0 ), Scalar( 1.0 ) },
        { Scalar( 1.0 ), Scalar( 0.0 ), Scalar( 1.0 ) },
        { Scalar( 0.0 ), Scalar( 1.0 ), Scalar( 1.0 ) },
        { Scalar( 1.0 ), Scalar( 1.0 ), Scalar( 1.0 ) } };

    constexpr int tets[6][4] = { { 0, 1, 3, 7 }, { 0, 1, 5, 7 },
                                 { 0, 2, 3, 7 }, { 0, 2, 6, 7 },
                                 { 0, 4, 5, 7 }, { 0, 4, 6, 7 } };

    Scalar vf_accum = Scalar( 0.0 );
    Scalar area_accum = Scalar( 0.0 );
    Scalar wnx = Scalar( 0.0 ), wny = Scalar( 0.0 ), wnz = Scalar( 0.0 );

    for ( int t = 0; t < 6; ++t )
    {
        Scalar tp[4][3];
        Scalar tf[4];
        for ( int v = 0; v < 4; ++v )
        {
            const int cid = tets[t][v];
            tf[v] = phi[cid];
            tp[v][0] = coords[cid][0];
            tp[v][1] = coords[cid][1];
            tp[v][2] = coords[cid][2];
        }
        impl::clipTetrahedron( tp, tf, dx, dy, dz, vf_accum, area_accum, wnx,
                               wny, wnz );
    }

    alpha = vf_accum / Scalar( 6.0 );
    (void)area_accum;

    const Scalar wmag = Kokkos::sqrt( wnx * wnx + wny * wny + wnz * wnz );
    if ( wmag > Scalar( 1.0e-24 ) )
    {
        wall_area = wmag;
        wall_normal[0] = wnx / wmag;
        wall_normal[1] = wny / wmag;
        wall_normal[2] = wnz / wmag;
    }
    else
    {
        wall_area = Scalar( 0.0 );
        const Scalar gx = Scalar( 0.25 ) *
                          ( ( phi[1] - phi[0] ) + ( phi[3] - phi[2] ) +
                            ( phi[5] - phi[4] ) + ( phi[7] - phi[6] ) ) /
                          dx;
        const Scalar gy = Scalar( 0.25 ) *
                          ( ( phi[2] - phi[0] ) + ( phi[3] - phi[1] ) +
                            ( phi[6] - phi[4] ) + ( phi[7] - phi[5] ) ) /
                          dy;
        const Scalar gz = Scalar( 0.25 ) *
                          ( ( phi[4] - phi[0] ) + ( phi[5] - phi[1] ) +
                            ( phi[6] - phi[2] ) + ( phi[7] - phi[3] ) ) /
                          dz;
        const Scalar gmag = Kokkos::sqrt( gx * gx + gy * gy + gz * gz );
        if ( gmag > Scalar( 1.0e-12 ) )
        {
            wall_normal[0] = gx / gmag;
            wall_normal[1] = gy / gmag;
            wall_normal[2] = gz / gmag;
        }
        else
        {
            wall_normal[0] = Scalar( 1.0 );
            wall_normal[1] = Scalar( 0.0 );
            wall_normal[2] = Scalar( 0.0 );
        }
    }
}

//---------------------------------------------------------------------------//
//! Compute only the three low-face apertures in 3D (for outer slice faces).
KOKKOS_INLINE_FUNCTION void clipLowFaces3D( const Scalar phi_raw[8],
                                            const Scalar min_dx,
                                            Scalar beta_low[3] ) noexcept
{
    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;
    const Scalar p0 = impl::perturbZeroPhi( phi_raw[0], eps );
    const Scalar p1 = impl::perturbZeroPhi( phi_raw[1], eps );
    const Scalar p2 = impl::perturbZeroPhi( phi_raw[2], eps );
    const Scalar p3 = impl::perturbZeroPhi( phi_raw[3], eps );
    const Scalar p4 = impl::perturbZeroPhi( phi_raw[4], eps );
    const Scalar p5 = impl::perturbZeroPhi( phi_raw[5], eps );
    const Scalar p6 = impl::perturbZeroPhi( phi_raw[6], eps );

    beta_low[0] = Scalar( 0.5 ) * ( impl::triangleFluidFraction( p0, p2, p6 ) +
                                    impl::triangleFluidFraction( p0, p6, p4 ) );
    beta_low[1] = Scalar( 0.5 ) * ( impl::triangleFluidFraction( p0, p4, p5 ) +
                                    impl::triangleFluidFraction( p0, p5, p1 ) );
    beta_low[2] = Scalar( 0.5 ) * ( impl::triangleFluidFraction( p0, p1, p3 ) +
                                    impl::triangleFluidFraction( p0, p3, p2 ) );
}

//---------------------------------------------------------------------------//
//! Clip a 2D quadrilateral cell using Kuhn 2-triangle splitting along
//! (0,0)-(1,1). Corner ordering: corner[(iy << 1) | ix] for ix,iy in {0,1}.
KOKKOS_INLINE_FUNCTION void clipCell2D( const Scalar phi_raw[4],
                                        const Scalar dx, const Scalar dy,
                                        Scalar& alpha, Scalar beta_low[2],
                                        Scalar& wall_area,
                                        Scalar wall_normal[2] ) noexcept
{
    const Scalar eps = Scalar( 1.0e-14 ) * Kokkos::fmin( dx, dy );
    Scalar phi[4];
    int npos = 0;
    for ( int c = 0; c < 4; ++c )
    {
        phi[c] = impl::perturbZeroPhi( phi_raw[c], eps );
        if ( phi[c] > Scalar( 0.0 ) )
            ++npos;
    }

    if ( npos == 4 )
    {
        alpha = Scalar( 1.0 );
        beta_low[0] = Scalar( 1.0 );
        beta_low[1] = Scalar( 1.0 );
        wall_area = Scalar( 0.0 );
        wall_normal[0] = Scalar( 1.0 );
        wall_normal[1] = Scalar( 0.0 );
        return;
    }
    if ( npos == 0 )
    {
        alpha = Scalar( 0.0 );
        beta_low[0] = Scalar( 0.0 );
        beta_low[1] = Scalar( 0.0 );
        wall_area = Scalar( 0.0 );
        wall_normal[0] = Scalar( 1.0 );
        wall_normal[1] = Scalar( 0.0 );
        return;
    }

    beta_low[0] = impl::segmentFluidFraction( phi[0], phi[2] );
    beta_low[1] = impl::segmentFluidFraction( phi[0], phi[1] );

    alpha = Scalar( 0.5 ) *
            ( impl::triangleFluidFraction( phi[0], phi[1], phi[3] ) +
              impl::triangleFluidFraction( phi[0], phi[3], phi[2] ) );

    constexpr Scalar coords[4][2] = { { Scalar( 0.0 ), Scalar( 0.0 ) },
                                      { Scalar( 1.0 ), Scalar( 0.0 ) },
                                      { Scalar( 0.0 ), Scalar( 1.0 ) },
                                      { Scalar( 1.0 ), Scalar( 1.0 ) } };
    constexpr int tris[2][3] = { { 0, 1, 3 }, { 0, 3, 2 } };

    Scalar len_accum = Scalar( 0.0 );
    Scalar wnx = Scalar( 0.0 ), wny = Scalar( 0.0 );

    for ( int t = 0; t < 2; ++t )
    {
        const int* ids = tris[t];
        const int p0 = ( phi[ids[0]] > Scalar( 0.0 ) ) ? 1 : 0;
        const int p1 = ( phi[ids[1]] > Scalar( 0.0 ) ) ? 1 : 0;
        const int p2 = ( phi[ids[2]] > Scalar( 0.0 ) ) ? 1 : 0;
        const int tp = p0 + p1 + p2;
        if ( tp == 0 || tp == 3 )
            continue;

        const int target = ( tp == 1 ) ? 1 : 0;
        int a = ids[0], b = ids[1], c = ids[2];
        if ( p1 == target )
        {
            a = ids[1];
            b = ids[2];
            c = ids[0];
        }
        else if ( p2 == target )
        {
            a = ids[2];
            b = ids[0];
            c = ids[1];
        }
        const Scalar t1 = phi[a] / ( phi[a] - phi[b] );
        const Scalar t2 = phi[a] / ( phi[a] - phi[c] );
        const Scalar q1x =
            ( coords[a][0] + t1 * ( coords[b][0] - coords[a][0] ) ) * dx;
        const Scalar q1y =
            ( coords[a][1] + t1 * ( coords[b][1] - coords[a][1] ) ) * dy;
        const Scalar q2x =
            ( coords[a][0] + t2 * ( coords[c][0] - coords[a][0] ) ) * dx;
        const Scalar q2y =
            ( coords[a][1] + t2 * ( coords[c][1] - coords[a][1] ) ) * dy;

        const Scalar sx = q2x - q1x;
        const Scalar sy = q2y - q1y;
        const Scalar seg_len = Kokkos::sqrt( sx * sx + sy * sy );
        len_accum += seg_len;

        // Candidate normal (-sy, sx) oriented toward fluid side.
        Scalar nx = -sy;
        Scalar ny = sx;
        const Scalar rfx =
            ( ( tp == 1 ? coords[a][0] : coords[b][0] ) ) * dx - q1x;
        const Scalar rfy =
            ( ( tp == 1 ? coords[a][1] : coords[b][1] ) ) * dy - q1y;
        if ( nx * rfx + ny * rfy < Scalar( 0.0 ) )
        {
            nx = -nx;
            ny = -ny;
        }
        wnx += nx;
        wny += ny;
    }

    (void)len_accum;
    const Scalar wmag = Kokkos::sqrt( wnx * wnx + wny * wny );
    if ( wmag > Scalar( 1.0e-24 ) )
    {
        wall_area = wmag;
        wall_normal[0] = wnx / wmag;
        wall_normal[1] = wny / wmag;
    }
    else
    {
        wall_area = Scalar( 0.0 );
        const Scalar gx =
            Scalar( 0.5 ) * ( ( phi[1] - phi[0] ) + ( phi[3] - phi[2] ) ) / dx;
        const Scalar gy =
            Scalar( 0.5 ) * ( ( phi[2] - phi[0] ) + ( phi[3] - phi[1] ) ) / dy;
        const Scalar gmag = Kokkos::sqrt( gx * gx + gy * gy );
        if ( gmag > Scalar( 1.0e-12 ) )
        {
            wall_normal[0] = gx / gmag;
            wall_normal[1] = gy / gmag;
        }
        else
        {
            wall_normal[0] = Scalar( 1.0 );
            wall_normal[1] = Scalar( 0.0 );
        }
    }
}

//---------------------------------------------------------------------------//
//! Compute only the two low-face apertures in 2D (for outer slice faces).
KOKKOS_INLINE_FUNCTION void clipLowFaces2D( const Scalar phi_raw[4],
                                            const Scalar min_dx,
                                            Scalar beta_low[2] ) noexcept
{
    const Scalar eps = Scalar( 1.0e-14 ) * min_dx;
    const Scalar p0 = impl::perturbZeroPhi( phi_raw[0], eps );
    const Scalar p1 = impl::perturbZeroPhi( phi_raw[1], eps );
    const Scalar p2 = impl::perturbZeroPhi( phi_raw[2], eps );
    beta_low[0] = impl::segmentFluidFraction( p0, p2 );
    beta_low[1] = impl::segmentFluidFraction( p0, p1 );
}

} // namespace ibm
} // namespace heliosk

#endif // end HELIOSK_IBM_MARCHING_TETRAHEDRA_HPP
