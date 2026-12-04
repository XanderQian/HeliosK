#!/usr/bin/env python3
"""Plot the quasi-1d Sod profile against the exact Riemann solution.

Usage: plot_sod.py <csv> <t_end> <output_png>
Supports both uniform CSVs (x,rho,u,p) and AMR CSVs (x,dx,amr_level,rho,u,p).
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
        if p > pk:
            A = 2.0 / ((gamma + 1.0) * rhok)
            B = gm1 / (gamma + 1.0) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2.0 * ak / gm1 * ((p / pk) ** g1 - 1.0)

    def dprefun(p, pk, rhok, ak):
        if p > pk:
            A = 2.0 / ((gamma + 1.0) * rhok)
            B = gm1 / (gamma + 1.0) * pk
            return np.sqrt(A / (p + B)) * (1.0 - 0.5 * (p - pk) / (p + B))
        return (1.0 / (rhok * ak)) * (p / pk) ** (-g2)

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
    has_amr = ("amr_level" in data.dtype.names) and (np.max(data["amr_level"]) > 0)

    xe = np.linspace(0.0, 1.0, 2500)
    rho_e, u_e, p_e = sod_exact(xe, t_end)

    nrows = 4 if has_amr else 3
    height_ratios = [3, 3, 3, 1.6] if has_amr else [1, 1, 1]
    fig, axes = plt.subplots(
        nrows, 1, figsize=(9, 12 if has_amr else 10.5),
        sharex=True, gridspec_kw={"height_ratios": height_ratios}
    )

    fields = [
        ("rho", data["rho"], rho_e, r"$\rho$"),
        ("u", data["u"], u_e, r"$u$"),
        ("p", data["p"], p_e, r"$p$"),
    ]
    level_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    for ax, (name, num, exact, label) in zip(axes[:3], fields):
        ax.plot(xe, exact, "k-", lw=1.3, label="Exact")
        if has_amr:
            lvls = data["amr_level"].astype(int)
            for lv in sorted(np.unique(lvls)):
                mask = lvls == lv
                c = level_colors[lv % len(level_colors)]
                ax.plot(
                    x[mask], num[mask], "o", color=c, ms=3.2, mfc="none",
                    mew=1.0, label=f"Level {lv} (N_eff={int(round(1.0 / data['dx'][mask][0]))})"
                )
        else:
            ax.plot(x, num, "ro", ms=3.5, mfc="none",
                    label=f"WENO5-JS / HLLC ({len(x)} cells)")
        ax.set_ylabel(label, fontsize=13)
        ax.legend(fontsize=9, loc="best")
        ax.grid(alpha=0.3)

    if has_amr:
        lvls = data["amr_level"].astype(int)
        max_lv = int(np.max(lvls))
        axes[3].step(x, lvls, where="mid", color="#333333", lw=1.5)
        for lv in sorted(np.unique(lvls)):
            mask = lvls == lv
            axes[3].plot(x[mask], lvls[mask], "s",
                         color=level_colors[lv % len(level_colors)], ms=3.0)
        axes[3].set_ylabel("AMR level", fontsize=12)
        axes[3].set_yticks(range(0, max_lv + 1))
        axes[3].set_ylim(-0.3, max_lv + 0.4)
        axes[3].grid(alpha=0.3)
        title = (f"Sod shock tube (AMR max_level={max_lv}, {len(x)} active cells "
                 f"vs {int(round(1.0 / np.min(data['dx'])))} uniform), t = {t_end:g}")
    else:
        title = f"Sod shock tube, t = {t_end:g}, {len(x)} cells"

    axes[-1].set_xlabel("x", fontsize=13)
    axes[0].set_title(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
