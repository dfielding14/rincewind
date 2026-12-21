"""Graded radial mesh and continuous tracking of the radiative shell."""

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from .physics import GAMMA
from .radial import centers


def mesh(n, rin, rsrc, rout, radius, *, sonic=False, source_extra=0):
    """Grade both sides of the analytic contact, keeping the source fixed."""
    ns, k = (n//4 + source_extra if sonic else max(2, n//32)), n//2
    u = jnp.linspace(1., 0., k-ns+1)[:-1]
    v = jnp.linspace(0., 1., n-k+1)[:-1]
    # Use 10% of the mean width on the wind side, 4% on the longer outer side.
    inner = u*(.10 + .90*u**3)
    outer = v*(.04 + .96*v**3)
    source = jnp.geomspace if sonic else jnp.linspace
    return jnp.concatenate((source(rin, rsrc, ns+1)[:-1],
                            rsrc + (radius-rsrc)*(1-inner),
                            radius + (rout-radius)*outer, jnp.array([rout])))


def inflow_focus(profile, rin, rout, cooling, cells):
    """Add a fixed radial concentration where the undisturbed inflow first cools."""
    cut = cooling.t[0]

    def crossing(r):
        rho, _, p = profile(r)
        return p/rho - (1+1.e-8)*cut

    if crossing(rin) > 0:
        return None, None
    rc = brentq(crossing, rin, rout)
    rho, v, _ = profile(rc)
    length = abs(v)*cut/((GAMMA-1)*rho*cooling.rate[0])

    # Cover the displaced front as well as its initial position. Taper both wings.
    h = length/(rc*cells)
    lo, hi = np.log([.94, 1.22])
    wing = np.geomspace(1.e-5, .5, 32)
    y = np.r_[lo-wing[::-1], lo, hi, hi+wing]
    density = 1/(h+.15*np.maximum(0., np.maximum(lo-y, y-hi)))
    count = np.r_[0., np.cumsum(np.diff(y)*.5*(density[1:]+density[:-1]))]
    knots, count = jnp.asarray(rc*np.exp(y)), jnp.asarray(count)

    def focus(x, start=0, fraction_limit=.6):
        # Integrate both monitors on their union so a coarse cell can span the front.
        index = jnp.arange(len(x), dtype=float)
        radii = jnp.sort(jnp.concatenate((x, knots)))
        base = jnp.interp(radii, x, index)
        first = jnp.interp(x[start], knots, count)
        extra = jnp.interp(radii, knots, count) - first
        total = jnp.interp(x[-1], knots, count) - first
        budget = index[-1]-start
        fraction = jnp.minimum(fraction_limit, total/jnp.maximum(budget, 1.))
        target = start + (1-fraction)*(base-start) + fraction*budget*extra/jnp.maximum(total, 1.e-30)
        result = jnp.interp(index, target, radii)
        return jnp.where((index > start) & (index < index[-1]) & (total > 0), result, x)

    return rc, focus


def shell_bounds(q, rho0, cutoff, start=0):
    """Swept gas, cold interval [a, b) around peak compression, and shock face."""
    rho, _, pressure, wind = q.T
    index = jnp.arange(len(q))
    swept = (index >= start) & (rho > 1.1*rho0) & (wind < .5)
    shock = jnp.where(swept, index+1, 0).max()
    cold = swept & (rho > 4.1*rho0) & (pressure/rho < 1.5*cutoff)
    # A detached condensation must not move the cooling divider into warm gas.
    peak = jnp.where(cold, rho/rho0, 0.).argmax()
    a = jnp.where((index < peak) & ~cold, index+1, 0).max()
    b = jnp.where((index > peak) & ~cold, index, shock).min()
    return swept, a, jnp.where(cold[peak], b, 0), shock


def redistribute(x0, rsrc, analytic, cooling, transport, ambient, field_cells, cooling_cells, focus=None):
    """Track the two temperature crossings on opposite sides of the cold shell."""
    n = len(x0)-1
    k, ns = n//2, int(jnp.count_nonzero(x0 < rsrc))
    index = jnp.arange(n)
    cut = cooling.t[0]
    rout = x0[-1]
    # Before collapse use a broad band spanning the predicted shock.
    m = jnp.arange(n-k+1)
    gap, band = n//10, n//4
    ramp = gap/5*jnp.minimum(m/gap, 1.)**5 + jnp.maximum(m-gap, 0.)
    wing = (jnp.maximum(m-band, 0.)/(n-k-band))**4
    inside = jnp.arange(k-ns, 0, -1)
    inner = (inside/(k-ns))**6
    # Leave fine spacing at both ends of the cold shell.
    z = jnp.clip((m[:gap]/gap-.125)/.75, 0., 1.)
    blend = z**4*(35-84*z+70*z**2-20*z**3)
    outer = m[:-gap]
    budget = band-gap-n//32  # Keep a buffer ahead of the shock.

    def motion(t, x, q):
        rho, v, p, _ = q.T
        T = p/rho
        r = centers(x)
        ref = ambient(r) if callable(ambient) else ambient
        swept, a, b, s = shell_bounds(q, ref, cut, ns)
        # Lead the collapse at the density peak, then follow the inner temperature drop.
        compression = rho/ref
        peak = jnp.where(swept & (index < s-2), compression, 0.).argmax()
        formed = b > a
        i = jnp.where(formed, a, peak)
        frac = (T[i-1]-1.5*cut)/jnp.maximum(T[i-1]-T[i], 1.e-30)
        target = jnp.where(formed, r[i-1]+(r[i]-r[i-1])*jnp.clip(frac, 0., 1.), r[i])
        c = x[k]
        base, base_speed = analytic(t)
        speed = jnp.maximum(base_speed, jnp.sqrt(cut))
        tcool = T/((GAMMA-1)*rho*cooling.rate_at(T))
        tc = tcool[i]
        active = formed | (swept[peak] & (compression[peak] > 4.1) & (tc < t))
        error = (target-c)/(x[k+1]-c)
        drift = v[i]+jnp.clip(.025*error, -.45*speed, .45*speed)
        bulk = jnp.where(active, drift, base_speed+jnp.clip((base-c)*speed/.1/c, -speed, speed))

        # Extrapolate the local pressure to the cooling side of the cutoff.
        edge_p = jnp.where(formed, p[i-1], p[i])
        edge_rho = edge_p/cut
        kappa = transport.background(cut, edge_rho, v[i], target)
        sp = transport.spitzer*cut**2.5
        if transport.saturation:
            grad = abs((T[i-1]-T[i])/(r[i]-r[i-1]))
            sp /= 1 + sp*grad/transport.limit(edge_rho, cut)
        kappa += sp
        field = jnp.sqrt(kappa*cut**3/cooling.rate[0])/edge_p
        coarse = jnp.minimum(.10*(c-rsrc)/(k-ns), .04*(rout-c)/(n-k))
        approach = jnp.where(formed, 0., jnp.minimum(1., tc*2*speed/c)**3)
        h = jnp.where(active & (kappa > 0),
                      jnp.minimum(coarse, jnp.maximum(field/field_cells, coarse*approach)), coarse)

        # Estimate the local shock-frame speed from mass conservation.
        u = jnp.minimum(s+2, n-1)
        relative = abs(v-v[u])*rho[u]/jnp.maximum(rho-rho[u], .1*rho[u])
        local = relative*tcool/cooling_cells
        initial = local[jnp.maximum(s-4, 0)]
        fit = 1.35*jnp.maximum(x[s]-c, 0.)/ramp[band]
        hs = jnp.minimum(.04*(rout-c)/(n-k), jnp.maximum(h, jnp.maximum(fit, initial)))
        right = h*m+(hs-h)*ramp
        right += (rout-c-right[-1])*wing
        left = h*inside+(c-rsrc-h*(k-ns))*inner

        # Follow the rising crossing independently of the descending contact.
        last = jnp.maximum(b-1, 0)
        frac = (1.5*cut-T[last])/jnp.maximum(T[b]-T[last], 1.e-30)
        edge = jnp.where(b < s, r[last]+(r[b]-r[last])*jnp.clip(frac, 0., 1.), x[s])
        d = x[k+gap]
        tau = .004*c/speed
        offset = (edge-d)/h
        # Even during collapse the two tracking faces must leave room for the shell.
        closing = jnp.minimum(0., (gap*h-(d-c))/(tau/8))
        drift = jnp.clip(v[last]-bulk+.025*offset, jnp.maximum(closing, -.6*speed), .6*speed)

        # Limit outward growth from the cold edge and use the Field spacing as a floor.
        layer = (index >= b) & (index < s)
        spacing = jnp.maximum(h, jnp.minimum(local, h+2.5*(r-x[b])/cooling_cells))
        # Invert the integral of dr / spacing. Relax the target if the layer fills its budget.
        weight = jnp.where(layer, jnp.diff(x)/spacing, 0.)
        count = jnp.cumsum(weight)
        step = jnp.maximum(1., count[-1]/budget)
        goal = outer*step
        cell = jnp.minimum(jnp.searchsorted(count, goal, side='right'), n-1)
        rad = x[cell+1]-(count[cell]-goal)*spacing[cell]
        ahead = jnp.minimum(.04*(rout-d)/(n-k), jnp.where(layer, spacing, h).max())
        y = jnp.where(goal < count[-1], rad, x[s]+(outer-count[-1]/step)*ahead)-x[b]
        y += (rout-d-y[-1])*wing[gap:]
        bridge_h = jnp.minimum(h, (d-c)/gap)
        bridge = bridge_h*m[:gap]+(d-c-gap*bridge_h)*blend
        resolved = jnp.concatenate((c+bridge, d+y))
        desired = jnp.concatenate((x[:ns], c-left, jnp.where(formed, resolved, c+right)))
        if focus is not None:
            # Keep both shell trackers and the postshock cooling cells untouched.
            start = jnp.where(formed, jnp.maximum(k+gap, s+2), k)
            desired = focus(desired, jnp.minimum(start, n))
        scale = jnp.clip(jnp.minimum((x-rsrc)/(c-rsrc), (rout-x)/(rout-c)), 0., 1.)
        track = jnp.clip(jnp.minimum((x-c)/(d-c), (rout-x)/(rout-d)), 0., 1.)
        relax = jnp.where(formed & (x > c), tau/8, tau)
        adjust = jnp.clip((desired-x)/relax, -1.5*speed, 1.5*speed)
        w = scale*bulk+jnp.where(formed, track*drift, 0.)+adjust
        w = jnp.where((x > rsrc) & (x < rout), w, 0.)
        return w, jnp.where(formed, tau/32, tau/4), lambda dt: x+dt*w

    return motion
