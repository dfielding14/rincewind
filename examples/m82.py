"""Compare M82 aperture ratios with a source-free wind. See docs/m82.md."""
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.special import gamma

from rincewind.geometry import Tabulated

# Nguyen & Thompson (2021), Fig. 9, effective areas in kpc^2, rounded.
A68 = {"N": [0.195, 0.755, 1.247, 2.206, 3.331, 3.221],
       "S": [0.195, 0.349, 1.111, 1.314, 1.247, 1.942]}
# Lopez et al. (2020), Table 3, 99% radii in 10^21 cm, ordered D, 1, ..., 5.
R99 = {"N": [3.7, 4.4, 4.7, 4.8, 4.8, 4.8], "S": [3.7, 3.8, 4.5, 4.5, 4.7, 4.8]}
# Tables 2 and 3. Ratios of kT1 (keV) and norm1 (10^-4), region 5 to 2.
DATA = {"N": [0.37/0.42, 2.3/6.3], "S": [0.38/0.48, 5.4/6.8]}

ARCMIN = 3600*np.pi/(180*60)            # kpc at 3.6 Mpc
Z = ARCMIN*np.r_[0., 0.35 + .5*np.arange(5)]
HEIGHT = .5*ARCMIN
WIDTH = 3*ARCMIN


def nozzle(m):
    """A/A_sonic for an isentropic gas with gamma=5/3."""
    return (3 + m*m)**2/(16*m)


def sphere_bounds():
    """Upper limits using an infinite line of sight through both rectangles."""
    x, w = np.polynomial.legendre.leggauss(32)

    def integral(j, q):
        # Integrate r^(-q) along the sightline analytically, then over the sky.
        b2 = (Z[j] + x[:, None]*HEIGHT/2)**2 + (x*WIDTH/2)**2
        factor = np.sqrt(np.pi)*gamma((q-1)/2)/gamma(q/2)
        return HEIGHT*WIDTH/4 * factor * (w @ b2**((1-q)/2) @ w)

    growth = ((Z[5]-HEIGHT/2)/(Z[2]-HEIGHT/2))**2
    m = brentq(lambda m: nozzle(m)-growth, 1., 20.)
    f = np.sqrt(1+3/m**2)
    em = integral(5, 4)/integral(2, 4)
    temp = integral(5, 16/3)/integral(2, 16/3)/em
    return f**(8/3)*temp, f*f*em


def tube_ratios(areas, mach, inclination):
    """Project circular, transversely uniform sections onto the two sky boxes."""
    si, co = np.sin(np.deg2rad(inclination)), np.cos(np.deg2rad(inclination))
    # Hold area flat beyond the final data point, with a smooth join.
    g = Tabulated(.35, np.r_[Z/si, 4.5], np.r_[areas, areas[-1]])
    s = g.R + (np.arange(12000)+.5)*(3.6-g.R)/12000
    area = g.area(s)
    target = nozzle(mach)*area/g.area(g.R)
    # Invert the monotone supersonic branch by bisection.
    lo, hi = np.ones_like(s), (16*target)**(1/3)
    for _ in range(45):
        m = .5*(lo+hi)
        lower = nozzle(m) < target
        lo, hi = np.where(lower, m, lo), np.where(lower, hi, m)
    temp = (3+mach**2)/(3+m*m)            # relative to inlet
    em_weight = area*temp**3              # n_e^2 proportional to T^3
    width = np.sqrt(area/np.pi)*co        # projected half-height of a section

    def below(edge):
        if inclination == 90:
            return (s < edge).astype(float)
        u = np.clip((edge - s*si)/width, -1., 1.)
        return .5 + (np.arcsin(u) + u*np.sqrt(1-u*u))/np.pi

    def aperture(j):
        w = em_weight*(below(Z[j]+HEIGHT/2) - below(Z[j]-HEIGHT/2))
        return np.array([np.sum(temp*w)/w.sum(), w.sum()])

    return aperture(5)/aperture(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mach', type=float, default=2., help='inlet Mach number at 0.35 kpc')
    p.add_argument('--inclination', type=float, default=80., help='degrees, 90 is edge-on')
    args = p.parse_args()
    if not (1 < args.mach <= 100 and 80 <= args.inclination <= 90):
        p.error('Choose 1 < Mach <= 100 and 80 <= inclination <= 90 degrees.')
    print('Region 5 / region 2       kT        EM')
    print('Sphere upper limits   %7.3f   %7.3f' % sphere_bounds())
    for side in 'NS':
        a99 = np.pi*(np.asarray(R99[side])/3.085678)**2
        for label, a in [('68% tube', A68[side]), ('99% tube', a99)]:
            t, em = tube_ratios(a, args.mach, args.inclination)
            print(f'{side} {label:19s} {t:7.3f}   {em:7.3f}')
        print(f'{side} Chandra component 1 {DATA[side][0]:7.3f}   {DATA[side][1]:7.3f}')


if __name__ == '__main__':
    main()
