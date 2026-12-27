"""Follow ambient mass shells through a wind and its paired control."""

import jax
import jax.numpy as jnp
import numpy as np

from .physics import COLD
from .radial import primitives
from .shock import Shock, find_shock


def tracker(edges, state, rsrc, gravity, cooling, *, geometry=None):
    """Sample the midpoint of each interval in cumulative ambient mass."""
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges))
            or edges[0] < 0 or not np.all(np.diff(edges) > 0)):
        raise ValueError("Parcel edges must be increasing, nonnegative masses")
    label = jnp.asarray(.5*(edges[1:]+edges[:-1]))
    cold = COLD*cooling.cutoff if cooling is not None else 0.

    def observe(old, t, dt, x, U, accreted, sources):
        # The inner sink removes ambient gas. Add it back to keep each
        # surviving label fixed, even while the source adds wind mass.
        sink = old["sink"] + accreted
        ambient = jnp.maximum(U[:, 0]-U[:, 3], 0.)
        m = sink + jnp.r_[0., jnp.cumsum(ambient)]
        i = jnp.searchsorted(m, label, side="right").clip(1, len(U))-1
        f = (label-m[i])/jnp.where(ambient[i] > 0, ambient[i], 1.)
        # With uniform ambient density, f is the enclosed fraction of cell volume.
        if geometry is None:
            r = jnp.cbrt(x[i]**3 + f*(x[i+1]**3-x[i]**3))
        else:
            r = geometry.radius(x[i], x[i+1], f)
        q = primitives(U, x, gravity, geometry=geometry)
        T = q[i, 2]/q[i, 0]
        here = (label >= sink) & (label < m[-1]) & jnp.isnan(old["t_exit"])
        was_here = jnp.isfinite(old["r"])

        def first(key, event):
            return jnp.where(event & jnp.isnan(old[key]), t, old[key])

        # A density peak alone is not a shock. Require consecutive jumps within
        # the distance traveled plus two cells, since the mesh moves too.
        front = find_shock(x, q, rsrc, cooling, geometry=geometry)
        prev = old["front"]
        k = jnp.searchsorted(x, front.radius).clip(1, len(x)-2)
        width = jnp.maximum(x[k]-x[k-1], x[k+1]-x[k])
        persistent = abs(front.radius-prev.radius) <= 2*width + abs(front.speed)*dt
        hit = (persistent & here & (old["r"] > prev.radius) & (r <= front.radius)
               & jnp.isnan(old["t_shock"]))
        jump = Shock(*(jnp.where(hit, a, b) for a, b in zip(front, old["jump"])))

        down = here & (old["T"] >= cold) & (T < cold)
        up = here & (old["T"] < cold) & (T >= cold)
        return dict(
            sink=sink, front=front, persistent=persistent, jump=jump,
            r=jnp.where(here, r, jnp.nan), T=jnp.where(here, T, jnp.nan),
            rho=jnp.where(here, q[i, 0], jnp.nan),
            r_max=jnp.where(here, jnp.fmax(old["r_max"], r), old["r_max"]),
            T_max=jnp.where(here, jnp.fmax(old["T_max"], T), old["T_max"]),
            t_entry=first("t_entry", here), t_source=first("t_source", here & (r < rsrc)),
            t_acc=first("t_acc", was_here & (label < sink)),
            t_exit=first("t_exit", was_here & (label >= m[-1])),
            t_shock=first("t_shock", hit), t_cold=first("t_cold", here & (T < cold)),
            crossing=up.astype(jnp.int8)-down.astype(jnp.int8),
            # shortcut: use the final host cell, sample substeps if crossings within a step matter.
            sources=old["sources"]+jnp.where(here[:, None], sources[i], 0.))

    empty = jnp.full_like(label, jnp.nan)
    keys = "r T r_max T_max t_entry t_source t_acc t_exit t_shock t_cold"
    initial = dict.fromkeys(keys.split(), empty)
    initial.update(sink=0., front=Shock(*([jnp.nan]*len(Shock._fields))),
                   jump=Shock(*([empty]*len(Shock._fields))),
                   sources=jnp.zeros((len(label), 3)))
    initial = jax.jit(observe)(initial, 0., 0., state.x, state.U, 0., jnp.zeros((len(state.U), 3)))
    return initial, observe


def parcel_data(edges, samples, last, crossings, *, geometry=None):
    """Save paths at output times and the event times measured during integration."""
    data = dict(parcel_edges=np.asarray(edges), ambient_accreted=np.array([s["sink"] for s in samples]))
    for key in ("r", "T", "rho"):
        data["parcel_"+key] = np.stack([s[key] for s in samples])
    for key in last:
        if key.startswith("t_") or key.endswith("_max"):
            data["parcel_"+key] = last[key]
    for key, values in last["jump"]._asdict().items():
        data["parcel_shock_"+key] = values
        data["shock_"+key] = np.array([getattr(s["front"], key) if s["persistent"] else np.nan
                                        for s in samples])
    sources = np.stack([s["sources"] for s in samples])
    data["parcel_e_rad"], data["parcel_dlnK_rad"], data["parcel_dlnK_cond"] = sources.transpose(2, 0, 1)
    # Keep the complete crossing list. A cold parcel can reheat more than once.
    events = np.concatenate(crossings) if crossings else np.empty((0, 3))
    time, index, direction = events.T
    index = index.astype(int)
    data.update(crossing_time=time, crossing_parcel=index, crossing_direction=direction.astype(np.int8))
    after = (direction < 0) & (time > last["t_shock"][index])
    post = np.full(len(edges)-1, np.inf)
    np.minimum.at(post, index[after], time[after])
    data["parcel_t_post"] = np.where(np.isfinite(post), post, np.nan)
    radius = data["shock_radius"]
    area = 4*np.pi*radius**2 if geometry is None else geometry.area(radius, xp=np)
    data["shock_mdot"] = area * data["shock_rho_pre"] * (data["shock_speed"]-data["shock_v_pre"])
    return data
