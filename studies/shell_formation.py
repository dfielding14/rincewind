"""Compare global and two-level stepping from wind launch through shell formation."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh.history import history_file
from movingmesh.physics import GAMMA, Cooling, conduct, conductance
from movingmesh.wind import evolve, simulate
from studies.field_length import analytic_grid, fronts, remap, split, subdivide
from studies.subcycle import subcycle


def rkl2(t, velocity, mass, edges, centers, dt, conductivity):
    """Freeze nonlinear face conductances at a predicted midpoint."""
    cv = mass/(GAMMA-1)
    if not callable(conductivity):
        g = 4*jnp.pi*conductivity*edges[1:-1]**2/jnp.diff(centers)
        return _legendre(t, cv, g, dt)
    g = conductance(t, velocity, edges, centers, conductivity)
    mid = _legendre(t, cv, g, .5*dt)
    g = conductance(mid, velocity, edges, centers, conductivity)
    return jnp.where(jnp.all(jnp.isfinite(mid) & (mid > 0)), _legendre(t, cv, g, dt), jnp.nan)


def _legendre(t, cv, g, dt):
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


def collapse(data, end, diffusion, kappa, children=16, history=None, frames=None):
    """Resolve shocked ambient gas before it cools, retaining the analytic face paths."""
    x, q = data['edges'][-1], data['q'][-1]
    cutoff = data['cooling'][0, 0]
    shock = fronts(q, cutoff)[1]
    swept = np.flatnonzero((q[:, 3] < .1) & (q[:, 0] > 1.5))
    if not len(swept) or cold_fraction(data)[-1] > 0 or shock+15 >= len(x):
        raise ValueError("Refine after the shock appears and before the swept gas cools")
    lo = swept[0]
    band = x[lo:shock+16]
    y = subdivide(x, band, children)
    initial, src = remap(data, -1, y)
    grid, vmax = analytic_grid(data, -1, y)
    start = data['t'][-1]
    intervals = round((end-start)/.00025) if frames is None else frames
    times = np.linspace(start, end, intervals+1)
    result = evolve(times, initial, src, grid, vmax, 0., None, Cooling(*data['cooling'].T),
                    kappa, float(data['cfl']), lambda x, q: jnp.zeros_like(x), diffusion, history)
    hi = lo+children*(len(band)-1)
    shock = fronts(result['q'], cutoff)[1]
    if np.any((shock < lo) | (shock >= hi)):
        raise ValueError("Forward shock left the refined region during collapse")
    meta = {key: data[key] for key in ('injection', 'source', 'rsrc', 'cooling', 'conductivity')}
    return dict(**result, **meta, lo=lo, hi=hi)


def follow(data, times, clock, diffusion, ratio, kappa, children=4, history=None):
    """Track the cold edge and resolve the outer radiating layer separately."""
    x, q = data['edges'][-1], data['q'][-1]
    cutoff, amplitude = data['cooling'][0]
    cfl = float(data['cfl'])
    hot, shock = fronts(q, cutoff)
    i = hot+1
    if cold_fraction(data)[-1] < .5 or not 1 < i < shock:
        raise ValueError("Need a cold shell between the contact and the forward shock")
    edge_k = float(kappa(cutoff, q[hot, 1], x[i])) if callable(kappa) else kappa
    if not 0 < edge_k < np.inf:
        raise ValueError("The Field-length mesh needs positive finite edge conductivity")
    length = np.sqrt(edge_k*cutoff**3/amplitude)/q[hot, 2]
    y, k = split(x, i, length/4, .075)
    # Cover the maximum shell width in each of the two uniform-medium tests.
    width = .006 if cutoff == .0025 else .011
    band = x[i+1:np.searchsorted(x, x[i]+width)+1]
    y = subdivide(y, band, children)
    initial, src = remap(data, -1, y)

    # Expand the hot interior and fine core together. Anchor both outer boundaries.
    a, b = np.searchsorted(y, [x[i-1], x[i+1]])
    rsrc = data['rsrc']
    scale = jnp.asarray(np.interp(y, [rsrc, x[i+1], x[-1]], [0., (x[i+1]-rsrc)/(x[i]-rsrc), 0.]))

    def drift(edges, state):
        return scale*track(edges[a-1:b+2], state[a-1:b+1], k-a+1, cutoff)

    cooling = Cooling.power_law(amplitude, 0., cutoff)
    hi = b+children*(len(band)-1)
    if clock == 'global':
        def grid(t):
            return jnp.asarray(y), 0.
        mdot, _, power = data['injection']
        result = evolve(times, initial, src, grid, np.sqrt(2*power/mdot), 0., None,
                        cooling, kappa, cfl, drift, diffusion, history)
    else:
        # The first split also leaves short, hot cells well inside the contact.
        left, right, buffer = {'contact': (a, b, 8), 'shell': (int(data['lo']), hi, 6)}[clock]
        result = subcycle(times, initial, src, y, drift, (left, right), cooling, kappa, cfl, diffusion, ratio, buffer, history)
    hot, shock = fronts(result['q'], cutoff)
    if np.any((hot < a) | (hot >= b) | (shock < b) | (shock >= hi)):
        raise ValueError("Contact or forward shock left its refined region after collapse")
    return dict(result, k=k, a=a, b=b, hi=hi, length=length, cutoff=cutoff, cfl=cfl, shock=children,
                cooling=data['cooling'], conductivity=data['conductivity'])


def run(case, clock, diffusion, ratio, cfl, kappa=1.e-5, shock=4, n=512, history=None, frames=None):
    if shock < 1:
        raise ValueError("Need at least one child per shock cell")
    amp, cutoff, refine, start, end = {'fast': (3., .0025, .068, .14, .7),
                                       'slow': (1., .005, .14, .272, 1.)}[case]
    launch = round(refine/.002) if frames is None else frames
    intervals = round((end-start)/.0005) if frames is None else frames
    with history_file(history) as stream:
        initial = simulate(n=n, p0=cutoff, conductivity=kappa, cooling=Cooling.power_law(amp, 0., cutoff),
                           frames=launch, end=refine, cfl=cfl, diffusion=diffusion, history=stream)
        shell = collapse(initial, start, diffusion, kappa, history=stream, frames=frames)
        times = np.linspace(start, end, intervals+1)
        final = follow(shell, times, clock, diffusion, ratio, kappa, shock, history=stream)
    return initial, shell, final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['fast', 'slow'])
    parser.add_argument('--clock', choices=['global', 'contact', 'shell'], default='shell')
    parser.add_argument('--diffusion', choices=['sdirk', 'rkl'], default='rkl')
    parser.add_argument('--ratio', type=int, default=16)
    parser.add_argument('--n', type=int, default=512, help='Initial shells before either refinement')
    parser.add_argument('--frames', type=int, help='Snapshot intervals per stage, independent of history logging')
    parser.add_argument('--shock', type=int, default=4, help='Children per outer cell after collapse')
    parser.add_argument('--cfl', type=float, default=.175)
    parser.add_argument('--out', type=Path, required=True, help='Archive prefix for the three mesh sizes')
    args = parser.parse_args()
    solver = {'sdirk': conduct, 'rkl': rkl2}[args.diffusion]
    initial, shell, final = run(args.case, args.clock, solver, args.ratio, args.cfl, shock=args.shock, n=args.n,
                                history=str(args.out)+".hst", frames=args.frames)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(str(args.out)+'-start.npz', **initial)
    np.savez_compressed(str(args.out)+'-collapse.npz', **shell)
    np.savez_compressed(str(args.out)+'.npz', **final, clock=args.clock, diffusion=args.diffusion, ratio=args.ratio)
    stages = initial, shell, final
    print('seconds', sum(z['seconds'] for z in stages), 'radiated', sum(z['radiated'][-1] for z in stages),
          'momentum', final['U'][-1, :, 1].sum(), 'peak residual', max(np.max(abs(z['residual'])) for z in stages))
