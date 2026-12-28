"""Compare neutral and ionized hydrogen in clouds along the axis of one lobe."""

import argparse

import numpy as np

from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds, Sizes
from rincewind.geometry import Flared


def lobe(bins=16, photons=1.e46, selective=True, *, nodes=None, span=200.):
    """Seed slow clouds inside an ionized expanding flow. Use cgs units."""
    R, speed = 1.e19, 2.e7
    edges = np.arange(1, bins)*1.e5*span/bins
    sizes = Sizes([1.e29], [1.]).resolve_velocity(edges)
    clouds = Clouds(0., 0., sizes, 8.e11, population="sectional",
                    law=CloudTail(cooling_fraction=.98))
    rule = rh.SelectiveCapture(fraction=.15, variance=.005) if selective else None
    if nodes is not None:
        rule = rh.SelectiveCapture.cooling(nodes)
    model = rh.Medium(clouds=clouds, selective_capture=rule, slip_heat=1.,
                      interface_light="path", implicit=True, cloud_trace=1.e-8)
    net = rh.hydrogen([13.6, 26., 55.])
    wind = rh.Wind(np.linspace(0., 3.*R, 4), R, net, medium=model,
                   geometry=Flared(R, 2.*R, 1.), tube=4, photons=[photons, 0.],
                   mass=1.e20, power=1.e35, max_step=1.e9)
    density = np.zeros((bins, 1))
    density[0] = 1.e-25
    start = wind.initial(.2, 1.e6, speed, ions=[0., 1.], clouds=rh.CloudSeed(density))
    return wind, wind.advance(start, 5.e10, limit=500)


def lines(wind, state):
    """Mean column [cm^-2] and outward velocities [km/s] of cloud H I and H II."""
    g, net = wind.grid(state), wind.inputs.plasma
    q = wind.phases(state)
    length = np.diff(g.edge)
    column = (length/g.volume)[:, None, None]*q["ions"][:, 1:]*net.weight
    speed = q["velocity"][:, 1:]*1.e-5
    for weights in np.moveaxis(column, -1, 0):
        mean = np.average(speed, weights=weights)
        width = np.sqrt(np.average((speed-mean)**2, weights=weights))
        yield float(weights.sum()), mean, width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--span", type=float, default=200., help="velocity range in km/s")
    parser.add_argument("--photons", type=float, default=1.e46, help="stellar photons/s")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shared", action="store_true", help="share capture uniformly")
    mode.add_argument("--nodes", type=int, help="infer the moments from this many cooling paths")
    args = parser.parse_args()
    w, s = lobe(args.bins, args.photons, not args.shared, nodes=args.nodes, span=args.span)
    t = w.transfers(s)
    for name, (column, speed, width) in zip(("H I", "H II"), lines(w, s)):
        print(f"{name:4s} column {column:.4g} cm^-2, speed {speed:.3f}, dispersion {width:.3f} km/s")
    print(f'Capture spread   {t["capture_spread"]:.5g} erg')
    print(f'Projection loss  {t["projection_loss"]:.5g} erg')
    print(f'Transport loss   {t["stream_loss"]:.5g} erg')
    if args.nodes is not None:
        print(f'Capture without a supported path / total gain {t["capture_unsampled"]/t["growth"]:.5g}')
    print(f'Energy residual / initial energy {w.residuals(s)["energy"]/s.initial[2]:+.2g}')


if __name__ == "__main__":
    main()
