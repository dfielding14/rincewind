"""Conservative two-level time integration on moving spherical shells."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from .history import record
from .mesh import shell_bounds
from .physics import GAMMA, conduct, potential
from .radial import centers, primitives, rate


State = namedtuple("State", "t x U rad out force steps substeps retries peaks caps fraction")


def thermal_step(U, x, dt, gravity, cooling, transport, *, cool_first, thermal=None):
    rho, velocity, p, _ = primitives(U, x, gravity).T
    temp = p/rho
    cv = U[:, 0]/(GAMMA-1)

    def diffuse(t):
        if transport is None:
            return t
        return conduct(t, rho, velocity, U[:, 0], x, centers(x), dt, transport)

    before = temp if cool_first else diffuse(temp)
    if thermal is None:
        cooled = before if cooling is None else cooling.cooled(before, rho, dt)
        loss = cv * (before-cooled)
    else:
        # Integrate steady advection and cooling together down to the cutoff.
        # Hydro advances the remaining energy flux, so no heat is added overall.
        power, weight = thermal
        available = dt*power + cv*(before-cooling.t[0])
        amount = dt*weight*rho*U[:, 0]
        rate = cooling.rate[0]
        if cooling.slope[0] != 0.:
            # Midpoint of the net source, which vanishes in equilibrium.
            mid = before + .5*(dt*power-amount*cooling.rate_at(before))/cv
            rate = cooling.rate_at(mid)
        loss = jnp.clip(available, 0., amount*rate)
        cooled = before + (dt*power-loss)/cv
    final = diffuse(cooled) if cool_first else cooled
    # Test actual split changes, including the cutoff and nonlinear heat flux.
    heat = abs(final-cooled)/cooled if cool_first else abs(before-temp)/temp
    change = jnp.stack((loss/(cv*before), heat))
    return U.at[:, 2].add(cv*(final-temp)), loss, change


def valid(q):
    return (jnp.all(jnp.isfinite(q)) & jnp.all(q[:, ::2] > 0.)
            & jnp.all((q[:, 3] >= -1.e-10) & (q[:, 3] <= 1.+1.e-10)))


def hydro_step(U, x, xn, dt, gravity, reservoir, src):
    """RK2 with the exact swept volume of each moving spherical face."""
    area = (4*jnp.pi/3)*(x*x+x*xn+xn*xn)
    speed = (xn-x)/dt

    def rhs(state, edges):
        q = primitives(state, edges, gravity)
        du, flux, force = rate(q, edges, area, speed, gravity, reservoir)
        if reservoir is not None and reservoir.thermal is not None:
            du = du.at[:, 2].add(-reservoir.thermal[0])
        return dt*(du+src), dt*flux, dt*force, valid(q)

    a, fa, ga, ok0 = rhs(U, x)
    b, fb, gb, ok1 = rhs(U+a, xn)
    return .5*(U+(U+a+b)), .5*(fa+fb), .5*(ga+gb), ok0 & ok1


def split_step(U, x, xn, dt, src, cooling, transport, gravity, reservoir):
    """Cool, conduct, advance hydro, conduct, cool. Both clocks use this update."""
    thermal = None if reservoir is None else reservoir.thermal
    first, l1, p1 = thermal_step(U, x, .5*dt, gravity, cooling, transport, cool_first=True, thermal=thermal)
    gas, flux, force, ok = hydro_step(first, x, xn, dt, gravity, reservoir, src)
    final, l2, p2 = thermal_step(gas, xn, .5*dt, gravity, cooling, transport, cool_first=False, thermal=thermal)
    ok &= valid(primitives(gas, xn, gravity)) & valid(primitives(final, xn, gravity)) & jnp.all(jnp.diff(xn) > 0.)
    loss = l1+l2
    heat = (first[:, 2]-U[:, 2]) + (final[:, 2]-gas[:, 2]) + loss
    return final, flux, force, loss, heat, jnp.maximum(p1, p2), ok


def wave_limits(q, x, w, cfl):
    v = q[:, 1]
    signal = jnp.sqrt(GAMMA*q[:, 2]/q[:, 0]) + jnp.maximum(abs(v-w[1:]), abs(v-w[:-1]))
    return cfl*jnp.diff(x)/signal


def span(array, start, size):
    return jax.lax.dynamic_slice_in_dim(array, start, size)


def cuts(flux, heat, lo, hi):
    # Both ends of a solve are insulated, so the sum of heat gains from an
    # end to a cut is exactly the conducted energy crossing that cut.
    i = jnp.arange(len(heat))
    left = -jnp.where(i < lo, heat, 0.).sum()
    right = jnp.where(i >= hi, heat, 0.).sum()
    return jnp.stack((flux[lo], flux[hi])).at[:, 2].add(jnp.array([left, right]))


def timestepper(motion, src, vmax, gravity, reservoir, cooling, transport, cfl, reference, width):
    """Choose one moving interval from the current wave and thermal limits."""
    n = len(src)
    g = 5  # Two RK2 reconstruction stencils and one conduction guard.
    size = width+2*g
    source_end = int(jnp.count_nonzero(src[:, 0]))
    fits = source_end > 0 and n >= source_end+4*g+width
    index = jnp.arange(n)

    def step(state, stop, rows, used):
        t, x, U, rad, out, force, count, fine, retries, peaks, caps, fraction = state
        q = primitives(U, x, gravity)
        w, horizon, move = motion(t, x, q)
        limits = jnp.minimum(wave_limits(q, x, w, cfl), caps)
        if vmax:
            limits = limits.at[0].min(cfl*(x[1]-x[0])/vmax)
        short = limits.min()
        # Keep a radiative shell together, even if only its inner edge limits dt.
        needed = limits < 2*short
        if cooling is not None:
            ambient = reference(centers(x)) if callable(reference) else reference
            swept, inner, outer_edge, _ = shell_bounds(q, ambient, cooling.t[0], source_end)
            contact = index == jnp.where(q[:, 3] >= .5, index, -1).max()
            needed |= (outer_edge > inner) & (swept | contact)
        first = jnp.where(needed, index, n).min()
        last = jnp.where(needed, index, -1).max()
        a = jnp.clip((first+last+1-width)//2, source_end+2*g, n-width-2*g)
        b = a+width
        slow = jnp.where((index < a) | (index >= b), limits, jnp.inf).min()
        remaining = jnp.minimum(stop-t, horizon)
        large = jnp.minimum(remaining, jnp.minimum(slow, 16*short))
        local = fits & (first >= a) & (last < b) & (large >= 3*short) & (fraction == 1.)
        dt = jnp.where(local, large, fraction*jnp.minimum(remaining, short))
        xn = move(dt)

        def single():
            final, flux, impulse, loss, _, change, ok = split_step(
                U, x, xn, dt, src, cooling, transport, gravity, reservoir)
            cap = .045*dt/change.max(0)
            return final, loss, flux[-1]-flux[0], impulse.sum(), change.max(1), cap, 0, 0, ok, rows

        def subcycle():
            # Collapse the interior in the predictor only. The cuts lie in
            # unchanged overlap cells on either side of the collapsed cell.
            left, right = a-g, b+g
            cut = left+2*g+1
            # Map coarse faces to the full grid, then full cells back to the predictor.
            keep = jnp.arange(n-width+2)
            keep += jnp.where(keep > a, width-1, 0)
            xc = x[keep]
            core = span(U, a, width)
            merged = core.sum(0)
            if gravity[0]:
                # Preserve gas energy in the proxy cell despite its different potential.
                phi = potential(span(centers(x), a, width), *gravity)
                merged = merged.at[2].add(merged[0]*potential(centers(xc)[a], *gravity)-core[:, 0]@phi)
            coarse = U[keep[:-1]].at[a].set(merged)
            pred, flux, impulse, loss, heat, change, good = split_step(
                coarse, xc, xn[keep], dt, src[keep[:-1]], cooling, transport, gravity, reservoir)
            outer = (index < left) | (index >= right)
            ci = index-jnp.clip(index-a, 0, width-1)
            outside = jnp.where(outer, change[:, ci], 0.)
            pc = outside.max(1)
            good &= pc.max() <= .05
            coarse_flux = cuts(flux, heat, left, cut)

            guards = jnp.stack([left-g+jnp.arange(g), cut+jnp.arange(g)])
            old, new = coarse[guards], pred[guards]
            xf = span(x, left-g, size+2*g+1)
            wf = (span(xn, left-g, size+2*g+1)-xf)/dt

            def substep(s):
                tau, u, losses, F, push, peak, cap, steps, rejected, shrink, buf = s
                ghost = old+(tau/dt)*(new-old)
                full = jnp.concatenate((ghost[0], u, ghost[1]))
                start = xf+tau*wf
                wave = wave_limits(primitives(full, start, gravity), start, wf, cfl).min()
                h = shrink*jnp.minimum(dt-tau, jnp.minimum(cap.min(), wave))
                end = xf+(tau+h)*wf
                updated, ff, dp, dl, dh, change, ok = split_step(
                    full, start, end, h, 0., cooling, transport, gravity, None)
                pk = change[:, g:-g]
                ok &= (pk.max() <= .05) & (tau+h > tau)
                take = (tau+h, updated[g:-g], losses+dl[g:-g], F+cuts(ff, dh, g, g+size),
                        push+dp[g:-g].sum(), jnp.maximum(peak, pk.max(1)), .045*h/pk.max(0),
                        steps+1, rejected, 1.)
                retry = (tau, u, losses, F, push, peak, cap, steps, rejected+1, shrink*.5)
                if buf is not None:
                    buf = record(buf, used+steps, t+(tau+h), h, 1, updated[g:-g], end[g:-g],
                                 dl[g:-g], cooling, gravity, reference, left)
                return (*jax.lax.cond(ok, lambda: take, lambda: retry), buf)

            patch = (0., span(U, left, size), jnp.zeros(size), jnp.zeros((2, 4)), 0., jnp.zeros(2),
                     span(caps, left, size), 0, 0, 1., rows)
            tau, uf, lf, Ff, df, pf, cf, steps, rejected, _, buf = jax.lax.while_loop(
                lambda s: good & (s[0] < dt) & (s[-2] > 2.**-20), substep, patch)

            # Replace both approximate interface transports by the accepted fine integrals.
            delta = Ff-coarse_flux
            pred = pred.at[left-1].add(-delta[0]).at[cut].add(delta[1])
            final = jax.lax.dynamic_update_slice_in_dim(pred[ci], uf, left, axis=0)
            losses = jax.lax.dynamic_update_slice_in_dim(loss[ci], lf, left, axis=0)
            cap = jax.lax.dynamic_update_slice_in_dim(.045*dt/outside.max(0), cf, left, axis=0)
            push = jnp.where(outer, impulse[ci], 0.).sum()+df
            ok = good & (tau == dt) & valid(primitives(final, xn, gravity))
            return final, losses, flux[-1]-flux[0], push, jnp.maximum(pc, pf), cap, steps, rejected, ok, buf

        result = jax.lax.cond(local, subcycle, single) if fits else single()
        final, loss, flux, push, peak, cap, steps, rejected, ok, rows = result
        ok &= (t+dt > t) & (peak.max() <= .05)
        take = State(t+dt, xn, final, rad+loss, out+flux, force+push, count+1, fine+steps,
                     retries+rejected, jnp.maximum(peaks, peak), cap, 1.)
        retry = state._replace(retries=retries+rejected+1, fraction=fraction*.5)
        if rows is not None:
            rows = record(rows, used+steps, t+dt, dt, 0, final, xn, loss, cooling, gravity, reference,
                          source_end=source_end)
            used += jnp.where(ok, steps+1, 0)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used

    return step
