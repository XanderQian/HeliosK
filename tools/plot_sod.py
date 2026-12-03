#!/usr/bin/env python3
"""Plot the quasi-1d Sod profile against the exact Riemann solution.

Usage: plot_sod.py <csv> <t_end> <output_png>
The CSV carries x,rho,u,p columns as produced by extract_silo_1d.
"""

import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sod_exact(x, t, x0=0.5, gamma=1.4,
              state_l=(1.0, 0.0, 1.0), state_r=(0.125, 0.0, 0.1)):
    """Exact solution of the Sod shock tube at time t (Toro's formulas)."""
    rho_l, u_l, p_l = state_l
    rho_r, u_r, p_r = state_r
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    g1 = (gamma - 1.0) / (2.0 * gamma)
    g2 = (gamma + 1.0) / (2.0 * gamma)
    gm1 = gamma - 1.0

    def prefun(p, pk, rhok, ak):
        if p > pk:  # shock branch
            A = 2.0 / ((gamma + 1.0) * rhok)
            B = gm1 / (gamma + 1.0) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        # rarefaction branch
        return 2.0 * ak / gm1 * ((p / pk) ** g1 - 1.0)

    def dprefun(p, pk, rhok, ak):
        if p > pk:
            A = 2.0 / ((gamma + 1.0) * rhok)
            B = gm1 / (gamma + 1.0) * pk
            return np.sqrt(A / (p + B)) * (1.0 - 0.5 * (p - pk) / (p + B))
        return (1.0 / (rhok * ak)) * (p / pk) ** (-g2)

    # Newton iteration for the star pressure.
    p_star = 0.5 * (p_l + p_r)
    for _ in range(50):
        f = (prefun(p_star, p_l, rho_l, a_l)
             + prefun(p_star, p_r, rho_r, a_r) + (u_r - u_l))
        df = (dprefun(p_star, p_l, rho_l, a_l)
              + dprefun(p_star, p_r, rho_r, a_r))
        dp = f / df
        p_star -= dp
        if abs(dp) < 1e-12 * p_star:
            break

    f_l = prefun(p_star, p_l, rho_l, a_l)
    f_r = prefun(p_star, p_r, rho_r, a_r)
    u_star = 0.5 * (u_l + u_r) + 0.5 * (f_r - f_l)
    rho_star_l = rho_l * (p_star / p_l) ** (1.0 / gamma)
    rho_star_r = rho_r * ((p_star / p_r + gm1 / (gamma + 1.0))
                          / (gm1 / (gamma + 1.0) * p_star / p_r + 1.0))

    # Characteristic speeds of the three waves.
    a_star_l = a_l * (p_star / p_l) ** g1
    s_fan_head = u_l - a_l
    s_fan_tail = u_star - a_star_l
    s_contact = u_star
    s_shock = u_r + a_r * np.sqrt(g2 * p_star / p_r + gm1 / (2.0 * gamma))

    xi = (x - x0) / t
    rho = np.empty_like(x)
    u = np.empty_like(x)
    p = np.empty_like(x)
    for idx, s in enumerate(xi):
        if s < s_fan_head:
            rho[idx], u[idx], p[idx] = rho_l, u_l, p_l
        elif s < s_fan_tail:
            # Inside the left rarefaction fan.
            u[idx] = 2.0 / (gamma + 1.0) * (a_l + 0.5 * gm1 * u_l + s)
            a = a_l + 0.5 * gm1 * (u_l - u[idx])
            rho[idx] = rho_l * (a / a_l) ** (2.0 / gm1)
            p[idx] = p_l * (a / a_l) ** (2.0 * gamma / gm1)
        elif s < s_contact:
            rho[idx], u[idx], p[idx] = rho_star_l, u_star, p_star
        elif s < s_shock:
            rho[idx], u[idx], p[idx] = rho_star_r, u_star, p_star
        else:
            rho[idx], u[idx], p[idx] = rho_r, u_r, p_r
    return rho, u, p


def main():
    csv_path, t_end, out_png = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    x = data["x"]

    xe = np.linspace(x.min(), x.max(), 2000)
    rho_e, u_e, p_e = sod_exact(xe, t_end)

    fig, axes = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
    fields = [("rho", data["rho"], rho_e, r"$\rho$"),
              ("u", data["u"], u_e, r"$u$"),
              ("p", data["p"], p_e, r"$p$")]
    for ax, (name, num, exact, label) in zip(axes, fields):
        ax.plot(xe, exact, "k-", lw=1.2, label="exact")
        ax.plot(x, num, "ro", ms=3.5, mfc="none", label="WENO5/HLLC 128 cells")
        ax.set_ylabel(label, fontsize=13)
        ax.legend()
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("x", fontsize=13)
    axes[0].set_title(
        f"Sod shock tube, t = {t_end:g}, 4 MPI ranks, quasi-1d 128x1x1")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
