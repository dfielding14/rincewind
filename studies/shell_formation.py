"""Compare global and two-level stepping from wind launch through shell formation."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh.physics import GAMMA, Cooling, conduct
from movingmesh.radial import volumes
from movingmesh.wind import evolve, simulate
from studies.field_length import fronts, split
from studies.subcycle import subcycle


def rkl2(t, velocity, mass, edges, centers, dt, conductivity):
    """Constant-kappa RKL2, using the same spherical conductances as SDIRK2."""
    g = 4*jnp.pi*conductivity*edges[1:-1]**2/jnp.diff(centers)
    cv = mass/(GAMMA-1)
    rate = jnp.max((jnp.pad(g, (1, 0))+jnp.pad(g, (0, 1)))/cv)
    # Odd stage count with dt*rate <= 0.9 (s^2+s-2)/4.
    s = 1+2*jnp.maximum(1, jnp.ceil((jnp.sqrt(9+16*dt*rate/.9)-3)/4).astype(jnp.int32))
    w = 4./(s*s+s-2)
    b = (s*s+s-2)/(2.*s*(s+1))

    def apply(x):
        flux = g*jnp.diff(x)
        return x+w*dt*jnp.diff(jnp.pad(flux, (1, 1)))/cv

    def stage(j, state):
        prev, now = state
        return now, ((2*j-1)*apply(now)-(j-1)*prev)/j

    # For linear diffusion L, evaluate (1-b)I + b P_s(I+w dt L).
    y = jax.lax.fori_loop(2, s+1, stage, (t, apply(t)))[1]
    return t+b*(y-t)


def cold_fraction(data):
    """Ambient mass in compressed, cooled shells relative to swept-up mass."""
    q = data['q']
    rho, temp = q[:, :, 0], q[:, :, 2]/q[:, :, 0]
    cutoff = data['cooling'][0, 0]
    _, shock = fronts(q, cutoff)
    radius = data['edges'][np.arange(len(q)), shock+1]
    swept = 4*np.pi/3*(radius**3-data['edges'][0, 0]**3)
    cold = (rho > 4.1) & (temp < 1.2*cutoff)
    ambient = data['U'][:, :, 0]-data['U'][:, :, 3]
    return (ambient*cold).sum(1)/np.where(swept > 0., swept, np.inf)


def track(x, q, k, cutoff):
    """Follow the nearest descending 1.5 T_cut crossing in the local gas frame."""
    temp = q[:, 2]/q[:, 0]
    r = .5*(x[1:]+x[:-1])
    warm = temp > 1.5*cutoff
    crossing = warm[:-1] & ~warm[1:]
    j = jnp.argmin(jnp.where(crossing, abs(jnp.arange(len(temp)-1)+1-k), len(temp)))
    frac = (temp[j]-1.5*cutoff)/(temp[j]-temp[j+1])
    target = r[j]+frac*(r[j+1]-r[j])
    correction = .02*(target-x[k])/(x[k+1]-x[k])
    return jnp.where(crossing[j], q[j+1, 1]+jnp.clip(correction, -.08, .08), jnp.nan)


def follow(data, times, clock, diffusion, ratio):
    """Split once when the shell has formed. All clocks use the same mesh law."""
    x, q, U = (data[key][-1] for key in ('edges', 'q', 'U'))
    cutoff, amplitude = data['cooling'][0]
    kappa, cfl = float(data['conductivity']), float(data['cfl'])
    hot, _ = fronts(q, cutoff)
    i = hot+1
    length = np.sqrt(kappa*cutoff**3/amplitude)/q[hot, 2]
    y, k = split(x, i, length/4, .075)
    # Eight children per parent in the forward-shock band.
    band = x[i+1:i+20]
    extra = np.linspace(band[:-1], band[1:], 8, endpoint=False)[1:]
    y = np.sort(np.r_[y, extra.ravel()])
    parent = np.searchsorted(x, .5*(y[1:]+y[:-1]))-1
    vol = volumes(jnp.asarray(y))
    initial = U[parent]*(vol/volumes(jnp.asarray(x))[parent])[:, None]
    np.testing.assert_allclose(initial.sum(0), U.sum(0), rtol=1.e-12)
    src = jnp.where(y[1:] <= data['rsrc'], vol, 0.)
    src = (src/src.sum())[:, None]*data['source']

    # Expand the hot interior and fine core together. Anchor both outer boundaries.
    a, b = np.searchsorted(y, [x[i-1], x[i+1]])
    rsrc = data['rsrc']
    scale = jnp.asarray(np.interp(y, [rsrc, x[i+1], x[-1]], [0., (x[i+1]-rsrc)/(x[i]-rsrc), 0.]))

    def drift(edges, state):
        return scale*track(edges[a-1:b+2], state[a-1:b+1], k-a+1, cutoff)

    cooling = Cooling.power_law(amplitude, 0., cutoff)
    if clock == 'global':
        def grid(t):
            return jnp.asarray(y), 0.
        mdot, _, power = data['injection']
        result = evolve(times, initial, src, grid, np.sqrt(2*power/mdot), 0., None,
                        cooling, kappa, cfl, drift, diffusion)
    else:
        # Either stop just outside the core or carry the shock band on the fine clock.
        buffer = {'contact': 8, 'shell': 8*(len(band)-1)+6}[clock]
        result = subcycle(times, initial, src, y, drift, (a, b), cooling, kappa, cfl, diffusion, ratio, buffer)
    return dict(**result, k=k, a=a, b=b, length=length, cutoff=cutoff)


def run(case, clock, diffusion, ratio, cfl):
    # First outputs with 90% of swept-up ambient mass cold, calibrated on global runs.
    amp, cutoff, frame, end = {'fast': (3., .0025, 70, .7), 'slow': (1., .005, 136, 1.)}[case]
    start = .002*frame
    initial = simulate(n=512, p0=cutoff, conductivity=1.e-5, cooling=Cooling.power_law(amp, 0., cutoff),
                       frames=frame, end=start, cfl=cfl, diffusion=diffusion)
    if cold_fraction(initial)[-1] < .9:
        raise ValueError("Shell formation is later than the calibrated refinement time")
    times = np.linspace(start, end, round((end-start)/.002)+1)
    final = follow(initial, times, clock, diffusion, ratio)
    return initial, final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['fast', 'slow'])
    parser.add_argument('--clock', choices=['global', 'contact', 'shell'], default='shell')
    parser.add_argument('--diffusion', choices=['sdirk', 'rkl'], default='rkl')
    parser.add_argument('--ratio', type=int, default=16)
    parser.add_argument('--cfl', type=float, default=.175)
    parser.add_argument('--out', type=Path, required=True, help='Archive prefix for the two mesh sizes')
    args = parser.parse_args()
    solver = {'sdirk': conduct, 'rkl': rkl2}[args.diffusion]
    initial, final = run(args.case, args.clock, solver, args.ratio, args.cfl)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(str(args.out)+'-start.npz', **initial)
    np.savez_compressed(str(args.out)+'.npz', **final, clock=args.clock, diffusion=args.diffusion, ratio=args.ratio)
    print('seconds', initial['seconds']+final['seconds'], 'radiated', initial['radiated'][-1]+final['radiated'][-1],
          'momentum', final['U'][-1, :, 1].sum(), 'peak residual', np.max(abs(final['residual'])))
