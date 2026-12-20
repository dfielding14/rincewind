"""Initial mesh and conservative refinement of a developed cooling layer."""

import jax.numpy as jnp
import numpy as np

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
