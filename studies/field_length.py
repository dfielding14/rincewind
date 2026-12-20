"""Refine the conductive front of a late-time, uniform-medium wind bubble."""
import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from movingmesh.physics import Cooling
from movingmesh.radial import volumes
from movingmesh.wind import contact_law, evolve, mesh


def split(x, index, spacing, stretch):
    """Subdivide the two shells beside one face, retaining every original face."""
    def side(width):
        count = int(np.ceil(np.arcsinh(width*stretch/spacing)/stretch))
        return width*np.sinh(stretch*np.arange(1, count))/np.sinh(stretch*count)

    a = x[index]
    left = a-side(a-x[index-1])[::-1]
    right = a+side(x[index+1]-a)
    return np.r_[x[:index], left, a, right, x[index+1:]], index+len(left)


def fronts(q, cutoff):
    """Last warm cell inside the dense shell and outermost compressed cell."""
    rho, temp = q[..., 0], q[..., 2]/q[..., 0]
    index = np.arange(q.shape[-2])
    hot = (temp > 1.5*cutoff) & (index < rho.argmax(axis=-1, keepdims=True))
    return np.where(hot, index, -1).max(-1), np.where(rho > 1.1, index, -1).max(-1)


def subdivide(y, band, children):
    """Add equally spaced faces inside the selected parent cells."""
    extra = np.linspace(band[:-1], band[1:], children, endpoint=False)[1:]
    return np.sort(np.r_[y, extra.ravel()])


def remap(data, frame, y):
    x, U = data['edges'][frame], data['U'][frame]
    # Every child inherits its parent's conserved densities.
    parent = np.searchsorted(x, .5*(y[1:]+y[:-1]))-1
    volume = volumes(jnp.asarray(y))
    initial = U[parent]*(volume/volumes(jnp.asarray(x))[parent])[:, None]
    np.testing.assert_allclose(initial.sum(0), U.sum(0), rtol=1.e-12)
    source = jnp.where(y[1:] <= data['rsrc'], volume, 0.)
    src = (source/source.sum())[:, None]*data['source']
    return initial, src


def analytic_grid(data, frame, y):
    x = data['edges'][frame]
    n = len(x)-1
    mdot, _, power = data['injection']
    coeff, eta = contact_law(power, 1., 0.)
    radius = data['analytic'][frame]
    shape = (np.asarray(mesh(n, x[0], data['rsrc'], x[-1], x[-1]))-x)/(x[-1]-radius)
    shape = jnp.asarray(np.interp(y, x, shape))

    def grid(t):
        return y+shape*(coeff*t**eta-radius), shape*(coeff*eta*t**(eta-1))

    return grid, np.sqrt(2*power/mdot)


def run(data, frame, cells, times, shock=1):
    """Restart the standard uniform test. Zero cells gives its unrefined control."""
    x, q = data['edges'][frame], data['q'][frame]
    n = len(q)
    cooling = Cooling(*data['cooling'].T)
    kappa = float(data['conductivity'])
    cutoff = cooling.t[0]
    if (data['inflow'] != 0 or data['q'][0, -1, 0] != 1 or not 0 < kappa < np.inf
            or np.any(cooling.slope != 0) or not 0 <= cells < np.inf or shock < 1):
        raise ValueError("Use the uniform unit-density test with constant positive conductivity and cooling")
    hot, front = fronts(q, cutoff)
    i = hot+1
    if i < 26 or front-i < 8 or front+4 > n or (shock > 1 and front-i < 16):
        raise ValueError("Need a developed, separated shell with room for the moving patch")
    # At constant pressure the shortest cooling-side Field length is at T_cut+.
    length = np.sqrt(kappa*cutoff**3/cooling.rate[0])/q[hot, 2]
    y, k = x, i
    if cells:
        y, k = split(x, i, length/cells, .15/np.sqrt(max(cells, 1.)))
    if shock > 1:
        # Vary the forward-shock grid independently of the contact.
        y = subdivide(y, x[front-8:front+4], shock)

    # Translate the fine core, tapering the velocity correction to zero in the wings.
    weight = jnp.asarray(np.interp(y, [x[i-26], x[i-1], x[i+1], x[i+8]], [0., 1., 1., 0.]))

    def drift(edges, state):
        if not cells:
            return jnp.zeros_like(edges)
        temp = state[:, 2]/state[:, 0]
        r = .5*(edges[1:]+edges[:-1])
        warm = temp > 1.5*cutoff
        crossing = warm[:-1] & ~warm[1:] & (weight[1:-1] == 1.)
        j = jnp.max(jnp.where(crossing, jnp.arange(len(temp)-1), -1))
        frac = (temp[j]-1.5*cutoff)/(temp[j]-temp[j+1])
        target = r[j]+frac*(r[j+1]-r[j])
        correction = .02*(target-edges[k])/(edges[k+1]-edges[k])
        return weight*jnp.where(j >= 0, jnp.clip(correction, -.08, .08), jnp.nan)

    initial, src = remap(data, frame, y)
    grid, vmax = analytic_grid(data, frame, y)
    result = evolve(times, initial, src, grid, vmax, 0., None, cooling, kappa, float(data['cfl']), drift)
    return dict(**result, k=k, length=length, cells=cells, cutoff=cutoff, kappa=kappa, n=n, shock=shock)


def shell_edges(q, cutoff):
    """Faces bounding the contiguous cold shell and the outer edge of the shock."""
    rho = q[..., 0]
    warm = q[..., 2]/rho > 1.5*cutoff
    index = np.arange(q.shape[-2])
    shock = np.where(rho > 1.1, index+1, 0).max(-1)
    # A density overshoot at the conductive interface can still be warm.
    peak = np.where(warm, 0., rho).argmax(-1, keepdims=True)
    start = np.where(warm & (index < peak), index+1, 0).max(-1)
    end = np.where(warm & (index > peak), index, shock[..., None]).min(-1)
    if np.any((start == 0) | (end <= start) | (peak[..., 0] >= shock)):
        raise ValueError("Cannot distinguish the cold shell between the contact and shock")
    return start, end, shock


def luminosities(run, divide=.5):
    """Per-interval luminosities with the divider a fraction across the cold gas."""
    x = run['edges'][1:]
    r = .5*(x[:, 1:]+x[:, :-1])
    start, end, shock = shell_edges(run['q'][1:], run['cutoff'])
    rows = np.arange(len(x))
    inner = x[rows, start]
    # A thick cooling zone can extend well inside the contact-to-shock midpoint.
    boundary = inner+divide*(x[rows, end]-inner)
    background = r < (inner-.5*(x[rows, shock]-inner))[:, None]
    outer = r > boundary[:, None]
    loss = np.diff(run['shell_radiated'], axis=0)/np.diff(run['t'])[:, None]
    return np.array([(loss*mask).sum(1) for mask in (~(background | outer), outer, background)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='Uniform bubble archive from movingmesh.wind')
    parser.add_argument('cells', nargs='+', type=float, help='Target shells per cold-edge Field length')
    parser.add_argument('--start', default=.94, type=float, help='Restart snapshot time')
    parser.add_argument('--shock', default=1, type=int, help='Independent forward-shock subdivision factor')
    parser.add_argument('--out', default=Path('output/field'), type=Path)
    args = parser.parse_args()
    with np.load(args.base) as archive:
        data = dict(archive)
    frame = np.argmin(abs(data['t']-args.start))
    if not np.isclose(data['t'][frame], args.start) or not 0 < args.start < .97:
        parser.error("Use a saved time before the averaging window at t=0.97")
    times = np.linspace(data['t'][frame], 1., int(round((1.-args.start)/.0005))+1)
    args.out.mkdir(exist_ok=True, parents=True)
    for cells in args.cells:
        z = run(data, frame, cells, times, args.shock)
        suffix = '' if args.shock == 1 else f'-s{args.shock}'
        path = args.out/f"n{z['n']}-f{cells:g}{suffix}.npz"
        np.savez_compressed(path, **z)
        means = luminosities(z)[:, times[1:] > .97].mean(axis=1)
        print(path, 'seconds', z['seconds'], 'mean contact, shock, background', means, flush=True)
