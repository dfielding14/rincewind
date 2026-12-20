"""Graded radial mesh, continuous face motion and conservative restart refinement."""

import jax.numpy as jnp
import numpy as np

from .physics import GAMMA
from .radial import centers, volumes


def mesh(n, rin, rsrc, rout, radius):
    """Grade both sides of the analytic contact, keeping the source fixed."""
    ns, k = max(2, n//32), n//2
    u = jnp.linspace(1., 0., k-ns+1)[:-1]
    v = jnp.linspace(0., 1., n-k+1)[:-1]
    # Use 10% of the mean width on the wind side, 4% on the longer outer side.
    inner = u*(.10 + .90*u**3)
    outer = v*(.04 + .96*v**3)
    return jnp.concatenate((jnp.linspace(rin, rsrc, ns+1)[:-1],
                            rsrc + (radius-rsrc)*(1-inner),
                            radius + (rout-radius)*outer, jnp.array([rout])))


def refine_shell(data, cooling, conductivity, ambient):
    """Split around the inner edge of the cold layer and across its forward shock."""
    x, q, U = (data[key][-1] for key in ("edges", "q", "U"))
    cutoff, rate = cooling.t[0], cooling.rate[0]
    rho, v, p, wind = q.T
    ref = np.asarray(ambient(centers(x))) if callable(ambient) else ambient
    cold = np.flatnonzero((rho > 4.1*ref) & (p/rho < 1.2*cutoff) & (wind < .5))
    if not len(cold):
        raise ValueError("Refinement requires a compressed cold shell")
    hot = np.flatnonzero(p[:cold[0]]/rho[:cold[0]] > 1.5*cutoff)
    shock = np.flatnonzero((rho > 1.1*ref) & (wind < .5))[-1]
    if not len(hot) or x[hot[-1]] <= data["rsrc"] or shock+2 >= len(q):
        raise ValueError("Need a hot interior and room beyond the forward shock")
    i = hot[-1]+1
    kappa = float(conductivity(cutoff, v[i-1], x[i])) if callable(conductivity) else conductivity
    if not 0 < kappa < np.inf:
        raise ValueError("Field length refinement needs positive conductivity at the cold edge")
    spacing = np.sqrt(kappa*cutoff**3/rate)/p[i-1]/4

    def side(width):
        count = int(np.ceil(np.arcsinh(width*.075/spacing)/.075))
        return width*np.sinh(.075*np.arange(1, count))/np.sinh(.075*count)

    # Retain every parent face. Extend the shock band by its current width.
    left, right = side(x[i]-x[i-1]), side(x[i+1]-x[i])
    band = x[i+1:min(len(x), 2*(shock+1)-i+2)]
    extra = np.linspace(band[:-1], band[1:], 4, endpoint=False)[1:]
    y = np.sort(np.r_[x, x[i]-left, x[i]+right, extra.ravel()])
    parent = np.searchsorted(x, .5*(y[1:]+y[:-1]))-1
    initial = U[parent]*(volumes(y)/volumes(x)[parent])[:, None]
    a, k, b = np.searchsorted(y, x[i-1:i+2])
    src = float(data["rsrc"])
    scale = jnp.asarray(np.interp(y, [src, x[i+1], x[-1]], [0., (x[i+1]-src)/(x[i]-src), 0.]))

    def motion(t, edges, state):
        # Track the nearest descending temperature crossing in the local gas frame.
        temp = state[a-1:b+1, 2]/state[a-1:b+1, 0]
        crossing = (temp[:-1] > 1.5*cutoff) & (temp[1:] <= 1.5*cutoff)
        j = jnp.argmin(jnp.where(crossing, abs(jnp.arange(len(temp)-1)+a-k), len(temp)))
        frac = (temp[j]-1.5*cutoff)/(temp[j]-temp[j+1])
        m = j+a
        target = .5*(edges[m]+edges[m-1]+frac*(edges[m+1]-edges[m-1]))
        correction = .02*(target-edges[k])/(edges[k+1]-edges[k])
        speed = state[m, 1]+jnp.clip(correction, -.08, .08)
        w = scale*jnp.where(crossing[j], speed, jnp.nan)
        return w, jnp.inf, lambda dt: edges+dt*w

    return jnp.asarray(y), jnp.asarray(initial), motion


def redistribute(x0, rsrc, analytic, cooling, conductivity, ambient, field_cells, cooling_cells):
    """Track the two temperature crossings on opposite sides of the cold shell."""
    n = len(x0)-1
    k, ns = n//2, max(2, n//32)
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
        rho, v, p, wind = q.T
        T = p/rho
        r = centers(x)
        ref = ambient(r) if callable(ambient) else ambient
        swept = (rho > 1.1*ref) & (wind < .5) & (index > ns)
        s = jnp.where(swept, index+1, 0).max()
        # Lead the collapse at the density peak, then follow the inner temperature drop.
        compression = rho/ref
        peak = jnp.where(swept & (index < s-2), compression, 0.).argmax()
        cold = swept & (rho > 4.1*ref) & (T < 1.5*cut)
        i = jnp.where(cold, index, n).min()
        formed = i < n
        i = jnp.where(formed, i, peak)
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
        kappa = conductivity(cut, v[i], target) if callable(conductivity) else conductivity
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
        b = jnp.where(cold, index+1, 0).max()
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
        scale = jnp.clip(jnp.minimum((x-rsrc)/(c-rsrc), (rout-x)/(rout-c)), 0., 1.)
        track = jnp.clip(jnp.minimum((x-c)/(d-c), (rout-x)/(rout-d)), 0., 1.)
        relax = jnp.where(formed & (x > c), tau/8, tau)
        adjust = jnp.clip((desired-x)/relax, -1.5*speed, 1.5*speed)
        w = scale*bulk+jnp.where(formed, track*drift, 0.)+adjust
        w = jnp.where((x > rsrc) & (x < rout), w, 0.)
        return w, jnp.where(formed, tau/32, tau/4), lambda dt: x+dt*w

    return motion
