"""Evolve a steady flow and a 1% isobaric overdensity for two advection times."""

import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from rincewind.bubble import R_in, R_star, R_t, halo_cooling, v_circ
from rincewind.inflow import sonic_flow
from rincewind.physics import GAMMA
from rincewind.radial import centers
from rincewind.wind import simulate


def pulse(r, q):
    q[:, 0] *= 1 + .01*np.exp(-.5*(np.log(r/20)/.16)**2)
    return q


def check(sonic, n, crossings, alpha=0., inflow_cells=0.):
    curve = halo_cooling(alpha)
    flow, mdot = sonic_flow(R_in, R_t, v_circ, sonic, curve)
    r = np.geomspace(R_in, R_t, 50001)
    end = crossings*trapezoid(-1/flow(r)[:, 1], r)
    radii = np.array([R_in, sonic, R_t])
    rho, v, p = flow(radii).T
    b = .5*v*v + GAMMA/(GAMMA-1)*p/rho + v_circ**2*(np.log(radii/R_t)-1)
    np.testing.assert_allclose(v[1]**2, GAMMA*p[1]/rho[1], rtol=1.e-10)
    assert abs(b[-1]) < 1.e-6
    out = Path("output/steady" if alpha == 0 else f"output/steady{alpha:g}")
    if inflow_cells:
        out = out/f"inflow-{inflow_cells:g}"
    out.mkdir(parents=True, exist_ok=True)
    for name, perturb in (("hold", None), ("pulse", pulse)):
        run = simulate(0., 0., 0., sonic=sonic, vc=v_circ, rin=R_in, rsrc=R_star, rout=R_t,
                       cooling=curve, n=n, end=end, frames=200, perturb=perturb, inflow_cells=inflow_cells)
        radii = np.asarray(centers(run["edges"][0]))
        rho, v, p, _ = run["q"].transpose(2, 0, 1)
        d0, _, p0 = flow(radii).T
        flux = abs(-4*np.pi*radii**2*rho*v/mdot-1)
        temp = abs((p/rho)/(p0/d0)-1)
        energy = end*mdot*(b[-1]-b[0])
        print(f"{name} S={sonic:g} N={n} t={end:.2f}  final max fractional change"
              f"  Mdot {flux[-1].max():.3g}  T {temp[-1].max():.3g}", flush=True)
        if perturb is None:
            assert max(flux.max(), temp.max(), abs(rho/d0-1).max()) < 1.e-9
            np.testing.assert_allclose(run["radiated"][-1], energy, rtol=1.e-8)
        else:
            np.testing.assert_allclose(p[0], p0, rtol=1.e-12)
            assert flux[0].max() > .008
            if alpha == 0.:
                assert flux[-1].max() < flux[0].max()
        assert run["thermal_peak"].max() <= .05 and abs(run["residual"][-1, 2]) < 1.e-8*energy
        np.savez(out/f"{name}-s{sonic:g}-n{n}.npz", **run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sonic", type=float, default=1.)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--crossings", type=float, default=2.)
    parser.add_argument("--alpha", type=float, default=0., help="Cooling slope, normalized to unity at Tvir")
    parser.add_argument("--inflow-cells", type=float, default=0., help="Cells per cooling length at the cutoff")
    check(**vars(parser.parse_args()))
