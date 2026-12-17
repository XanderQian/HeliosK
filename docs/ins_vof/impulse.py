"""Reproduce the scale estimates and pressure-impulse expansion in main.tex.

Uses SI units internally. Only the Python standard library is required.
The default inputs are the 67 micrometre, 7 mJ row of Liu et al. (M09).
W is an illustrative angular width in radians, not a fit to that experiment.
"""
import argparse
import math


def coefficients(width, degree, panels):
    """Integrate the raised cosine against P_l(cos theta) by midpoint rule."""
    moments = [0.0] * (degree + 1)
    step = width / panels
    for i in range(panels):
        theta = step * (i + 0.5)
        weight = step * math.sin(theta) * (1 + math.cos(math.pi * theta / width)) / 2
        x = math.cos(theta)
        prev, this = 0.0, 1.0
        for n in range(degree + 1):
            moments[n] += weight * this
            prev, this = this, ((2*n + 1)*x*this - n*prev)/(n + 1)
    return [a*(2*n + 1)/2 for n, a in enumerate(moments)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diameter-um', type=float, default=67.)
    parser.add_argument('--speed', type=float, default=19.7, help='propulsion speed, m/s')
    parser.add_argument('--expansion', type=float, default=37.9, help='radial speed, m/s')
    parser.add_argument('--rho', type=float, default=7000.)
    parser.add_argument('--mu', type=float, default=1.8e-3)
    parser.add_argument('--sigma', type=float, default=0.54)
    parser.add_argument('--sound', type=float, default=2467.)
    parser.add_argument('--width', type=float, default=1.5)
    parser.add_argument('--degree', type=int, default=32)
    parser.add_argument('--panels', type=int, default=16384)
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in vars(args).values()):
        parser.error('Use positive, finite parameters.')
    if args.width > math.pi or args.degree < 2 or args.panels < 4 * args.degree:
        parser.error('Require width <= pi, degree >= 2 and panels >= 4*degree.')
    d = args.diameter_um * 1e-6
    r = d / 2
    rho, mu, sigma = args.rho, args.mu, args.sigma
    u, v = args.speed, args.expansion
    a = coefficients(args.width, args.degree, args.panels)
    j = rho * r * u / a[1]
    ratio = 3*sum(n*b*b/(2*n+1) for n, b in enumerate(a) if n > 1)/a[1]**2
    print('We_U,D, We_e,D, Re_e,D, Oh_D:', rho*d*u*u/sigma, rho*d*v*v/sigma,
          rho*d*v/mu, mu/math.sqrt(rho*sigma*d))
    print('t_a, t_i, t_R, t_L (us):', *(s*1e6 for s in (
        r/args.sound, r/v, math.sqrt(rho*r**3/sigma), math.sqrt(rho*d**3/(6*sigma)))))
    print('J0 (Pa s), K_def/K_cm, observed V/U:', j, ratio, v/u)
    print('l   a_l             J_l (Pa s)')
    for n, b in enumerate(a):
        print(f'{n:2d}  {b: .9e}  {j*b: .9e}')


if __name__ == '__main__':
    main()
