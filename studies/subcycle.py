"""Two time levels for one moving, source-free patch in a uniform wind run."""
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh.physics import GAMMA
from movingmesh.radial import primitives
from movingmesh.wind import hydro_step, thermal_step, valid


def cfl_step(q, x, w, cfl):
    v = q[:, 1]
    signal = jnp.sqrt(GAMMA*q[:, 2]/q[:, 0]) + jnp.maximum(abs(v-w[1:]), abs(v-w[:-1]))
    return cfl*jnp.min(jnp.diff(x)/signal)


def block(U, x, xn, dt, src, cooling, kappa, diffusion, lo, hi, *, inner):
    """One split RK2 step. Keep [lo,hi) on the fine grid and its complement on the coarse grid."""
    first, l1, p1 = thermal_step(U, x, .5*dt, 0., cooling, kappa, cool_first=True, diffusion=diffusion)
    gas, flux, force, ok = hydro_step(first, x, xn, dt, 0., None, src, resolved_flux=True)
    last, l2, p2 = thermal_step(gas, xn, .5*dt, 0., cooling, kappa, cool_first=False, diffusion=diffusion)
    loss = l1+l2

    # Both ends of each solve are insulated. Summing conductive gains from an
    # end to a cut gives the integrated heat crossing that cut, including SDIRK stages.
    heat = (first[:, 2]-U[:, 2]) + (last[:, 2]-gas[:, 2]) + loss
    cuts = jnp.stack((flux[lo], flux[hi]))
    cuts = cuts.at[:, 2].add(jnp.array([-heat[:lo].sum(), heat[hi:].sum()]))
    change = jnp.maximum(p1, p2)
    if inner:
        peak = change[:, lo:hi].max(axis=1)
        impulse = force[lo:hi].sum()
    else:
        peak = jnp.maximum(change[:, :lo].max(axis=1), change[:, hi:].max(axis=1))
        impulse = force[:lo].sum()+force[hi:].sum()
    ok &= valid(primitives(gas, xn, 0.)) & valid(primitives(last, xn, 0.))
    ok &= (peak.max() <= .05) & jnp.all(jnp.diff(xn) > 0.)
    return last, loss, cuts, flux[-1]-flux[0], impulse, peak, ok


def subcycle(times, initial, src, edges, drift, core, cooling, kappa, cfl, diffusion, ratio, outer_buffer):
    """Predict outside the patch, subcycle its interior, then reconcile both moving cuts."""
    a, b = core
    n = len(initial)
    g = 5  # Two PLM stencils for RK2 plus a conduction guard.
    left, right = a-8, b+outer_buffer
    # In the predictor, replace [a,b) by one shell. The cuts lie in the
    # unmodified overlap, beyond the reconstruction stencil of this shell.
    cut = right-(b-a)+1
    if not (g <= left < a < b < right <= n-g and ratio >= 1) or np.any(np.asarray(src[left:right])):
        raise ValueError("Need a source-free patch with room for guard cells and a positive step ratio")
    source = jnp.concatenate([src[:a], src[a:a+1], src[b:]])
    vmax = np.sqrt(2*float(src[:, 2].sum())/float(src[:, 0].sum()))

    def compress(x):
        return jnp.concatenate((x[:a+1], x[b:]))

    def guards(Z):
        return jnp.stack([Z[left-g:left], Z[cut:cut+g]])

    def step(state, stop):
        t, x, U, rad, out, force, count, fine, retries, peak, cap, fine_cap, fraction = state
        q = primitives(U, x, 0.)
        w = drift(x, q)
        coarse = jnp.concatenate([U[:a], U[a:b].sum(0, keepdims=True), U[b:]])
        xc = compress(x)
        slow_dt = cfl_step(primitives(coarse, xc, 0.), xc, compress(w), cfl)
        slow_dt = jnp.minimum(slow_dt, cfl*(x[1]-x[0])/vmax)
        fast_dt = cfl_step(q[left:right], x[left:right+1], w[left:right+1], cfl)
        dt = fraction*jnp.minimum(jnp.minimum(cap, slow_dt), jnp.minimum(stop-t, ratio*jnp.minimum(fast_dt, fine_cap)))
        xn = x+w*dt
        pred, lc, Fc, flux, impulse, pc, good = block(
            coarse, xc, compress(xn), dt, source, cooling, kappa, diffusion, left, cut, inner=False)

        # All fine steps follow the same linear face paths as the predictor.
        old, new = guards(coarse), guards(pred)
        xf, wf = x[left-g:right+g+1], w[left-g:right+g+1]

        def substep(s):
            tau, u, loss, F, impulse_f, p, steps, rejected, limit, shrink = s
            ghost = old+(tau/dt)*(new-old)
            full = jnp.concatenate([ghost[0], u, ghost[1]])
            start = xf+tau*wf
            hydro = cfl_step(primitives(full, start, 0.), start, wf, cfl)
            h = shrink*jnp.minimum(dt-tau, jnp.minimum(limit, hydro))
            end = xf+(tau+h)*wf
            updated, dl, df, _, dp, pk, ok = block(
                full, start, end, h, 0., cooling, kappa, diffusion, g, len(full)-g, inner=True)
            accept = (tau+h, updated[g:-g], loss+dl[g:-g], F+df, impulse_f+dp, jnp.maximum(p, pk),
                      steps+1, rejected, .045*h/pk.max(), 1.)
            reject = (tau, u, loss, F, impulse_f, p, steps, rejected+1, limit, shrink*.5)
            return jax.lax.cond(ok & (tau+h > tau), lambda: accept, lambda: reject)

        patch = (0., U[left:right], jnp.zeros(right-left), jnp.zeros((2, 4)), 0., jnp.zeros(2), 0, 0, fine_cap, 1.)
        tau, uf, lf, Ff, df, pf, steps, rejected, next_cap, _ = jax.lax.while_loop(
            lambda s: good & (s[0] < dt) & (s[-1] > 2.**-20), substep, patch)

        # Replace the coarse boundary fluxes by the sum of accepted fine fluxes.
        correction = Ff-Fc
        pred = pred.at[left-1].add(-correction[0]).at[cut].add(correction[1])
        final = jnp.concatenate([pred[:left], uf, pred[cut:]])
        losses = jnp.concatenate([lc[:left], lf, lc[cut:]])
        accept = (t+dt, xn, final, rad+losses, out+flux, force+impulse+df, count+1, fine+steps, retries+rejected,
                  jnp.maximum(peak, jnp.maximum(pc, pf)), .045*dt/pc.max(), next_cap, 1.)
        reject = (t, x, U, rad, out, force, count, fine, retries+rejected+1, peak, cap, fine_cap, fraction*.5)
        ok = good & (tau == dt) & valid(primitives(final, xn, 0.)) & (t+dt > t)
        return jax.lax.cond(ok, lambda: accept, lambda: reject)

    @jax.jit
    def advance(state, stop):
        return jax.lax.while_loop(lambda s: (s[0] < stop) & (s[-1] > 2.**-24), lambda s: step(s, stop), state)

    state = (times[0], jnp.asarray(edges), initial, jnp.zeros(n), jnp.zeros(4), 0.,
             0, 0, 0, jnp.zeros(2), jnp.inf, jnp.inf, 1.)
    rows, seconds = [], 0.
    for i, stop in enumerate(times):
        start = perf_counter()
        state = advance(state, stop)
        t, x, U, rad, out, force, count, fine, retries, peak, *_ = jax.device_get(state)
        if i:
            seconds += perf_counter()-start
        if t != stop:
            raise FloatingPointError(f"Failed to synchronize at t={t:.9g}")
        net = U.sum(0)-np.asarray(initial).sum(0)-(t-times[0])*np.asarray(src).sum(0)+out
        net[1] -= force
        net[2] += rad.sum()
        rows.append((x, U, np.asarray(primitives(jnp.asarray(U), x, 0.)), rad, out, force, count, fine, retries, net))
    keys = ('edges', 'U', 'q', 'shell_radiated', 'outward', 'force', 'steps', 'substeps', 'retries', 'residual')
    result = dict(zip(keys, map(np.asarray, zip(*rows))))
    return dict(**result, t=times, seconds=seconds, radiated=result['shell_radiated'].sum(1), thermal_peak=peak)
