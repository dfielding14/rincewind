"""Conservative control volumes bounded by moving mesh faces.

Integrate fluxes through the old face indices, then move each cut to its new
index on the synchronized grid. Record this second transfer separately. All
fluxes point toward larger radius, including those at an inner boundary.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .mesh import shell_bounds
from .physics import COLD, GAMMA, potential
from .radial import centers, primitives


FACES = ("source", "hot_inner", "shell_inner", "shell_outer", "contact")
REGIONS = {"hot": (1, 2), "shell": (2, 3), "contact": (0, 4)}


class Moving(NamedTuple):
    faces: jax.Array
    ale: jax.Array
    sweep: jax.Array
    radiated: jax.Array
    resets: jax.Array
    unfed: jax.Array


def locate(x, q, start, cooling, reference, *, geometry=None, pturb=0.):
    """Use the shell selected by the mesh, plus its contiguous hot wind side."""
    i = jnp.arange(len(q))
    rho, v, p, wind = q.T
    tracer = (wind[:-1] >= .5) & (wind[1:] < .5)
    contact = jnp.where(tracer & (i[:-1] >= start), i[:-1]+1, start).max()
    if cooling is None:
        return jnp.stack((start, start, start, start, contact)), jnp.array(False)
    ambient = reference(centers(x, geometry=geometry)) if callable(reference) else reference
    _, a, b, _ = shell_bounds(q, ambient, cooling.cutoff, start, pturb=pturb)
    # Collapse missing regions to zero width. Keep a contact even with no shell.
    present = b > a
    a, b = jnp.where(present, a, start), jnp.where(present, b, start)
    hot = (wind > .5) & (rho*v**2 < GAMMA*p) & ((p-pturb)/rho >= COLD*cooling.cutoff)
    inner = jnp.where((i < a) & (i >= start) & ~hot, i+1, start).max()
    j = inner-1
    fed = (inner < a) & (inner > start) & (wind[j] > .5) & (v[j] > 0) & (rho[j]*v[j]**2 > GAMMA*p[j])
    return jnp.stack((start, inner, a, b, contact)), fed


def initial(x, U, start, gravity, cooling, reference, *, geometry=None):
    q = primitives(U, x, gravity, geometry=geometry)
    faces, _ = locate(x, q, start, cooling, reference, geometry=geometry)
    n = len(FACES)
    return Moving(faces, jnp.zeros((n, 8)), jnp.zeros((n, 6)), jnp.zeros(n),
                  jnp.zeros(len(REGIONS), dtype=int), jnp.array(0))


def reclassify(old, new, x, U, gravity, *, geometry=None):
    """Outward transfer due only to a change in the face index at fixed time."""
    mass, mom, total, wind = U.T
    kinetic = .5*mom**2/mass
    phi = mass*potential(centers(x, geometry=geometry), *gravity)
    pv = (GAMMA-1)*(total-kinetic-phi)
    # An advancing cut adds cells to its interior. Positive work P dV
    # cancels the pressure contribution in the inward enthalpy transfer.
    parts = jnp.column_stack((mass, wind, total, -pv, kinetic, phi))
    i = jnp.arange(len(U))
    sign = (i < old[:, None]).astype(U.dtype) - (i < new[:, None])
    return sign @ parts


def advance(previous, x, U, losses, measured, start, gravity, cooling, reference, *, geometry=None, pturb=0.):
    """Update once per accepted synchronization, after reflux and before output."""
    old = previous.faces
    q = primitives(U, x, gravity, geometry=geometry)
    faces, fed = locate(x, q, start, cooling, reference, geometry=geometry, pturb=pturb)
    sweep = jax.lax.cond(jnp.any(faces != old),
                         lambda: previous.sweep + reclassify(old, faces, x, U, gravity, geometry=geometry),
                         lambda: previous.sweep)
    i = jnp.arange(len(U))
    radiated = jnp.where((i >= start) & (i < old[:, None]), losses, 0.).sum(1)

    def reset(l, r):
        # Count appearance, disappearance and disjoint replacement even
        # when they are invisible between two successive saved snapshots.
        return ((old[l] < old[r]) | (faces[l] < faces[r])) & (
            jnp.maximum(old[l], faces[l]) >= jnp.minimum(old[r], faces[r]))

    resets = jnp.stack([reset(l, r) for l, r in REGIONS.values()])
    return Moving(faces, previous.ale+measured, sweep, previous.radiated+radiated,
                  previous.resets+resets, previous.unfed+~fed)


def snapshot(moving, x, U, vc, rout, *, geometry=None):
    """Host-side inventories from the source to each face, independent of fluxes."""
    mass, mom, total, wind = U.T
    kinetic = .5*mom**2/mass
    phi = mass*vc**2*(np.log(centers(x, geometry=geometry)/rout)-1.)
    cells = np.column_stack((mass, wind, total, total-kinetic-phi, kinetic, phi))
    start = moving.faces[0]
    content = np.array([cells[start:end].sum(0) for end in moving.faces])
    return dict(moving_content=content, **{"moving_"+k: v for k, v in moving._asdict().items()})


def _transfers(run):
    """Cumulative outward flux including the synchronized change of index."""
    ale, sweep = run["moving_ale"], run["moving_sweep"]
    total = ale[..., :6]+sweep
    total[..., 2] += ale[..., 7]
    return total


def check_budgets(run):
    """Max absolute closure errors as fractions of injected mass or energy.

    Compare every source-to-face inventory against the independent launch
    integral, then check differences between pairs of faces bounding regions.
    """
    content, transfer = run["moving_content"], _transfers(run)
    launch = run["launch_flux"][:, [0, 3, 2]]
    residual = (content-content[0]+transfer-transfer[0])[..., :3]
    residual -= (launch-launch[0])[:, None, :]
    rad = run["moving_radiated"]
    residual[..., 2] += rad-rad[0]
    if "moving_hot_exchange" in run:
        # These inventories cover diffuse gas. Its signed cloud source
        # already includes the energy lost to mixing radiation.
        source = run["moving_hot_exchange"][..., [0, 3, 2]]
        residual -= source-source[0]
    duration = run["t"][-1]-run["t"][0]
    mdot, _, power = run["injection"]
    scale = duration*np.array([mdot, mdot, power])
    if np.any(scale <= 0):
        raise ValueError("Need a powered wind and a positive time interval")
    result = {}
    for name, error in [("faces", residual), *[(k, residual[:, b]-residual[:, a])
                                             for k, (a, b) in REGIONS.items()]]:
        maximum = np.max(abs(error.reshape(-1, 3)), axis=0)/scale
        for key, value in zip(("mass", "wind", "energy"), maximum):
            result[name+"_"+key] = float(value)
    return result


def region_budget(run, region):
    """Return extensive changes and signed face integrals per saved interval.

    Choose 'hot', 'shell' or 'contact'. Inward supply to the region equals
    inner minus outer. Ignore intervals with persistent=False when interpreting
    mass exchange. The hot wind retention proxy also needs a reverse shock,
    near pressure support and force balance. See docs/outputs.md.
    With clouds, hot_exchange adds a signed diffuse-gas source in U order
    (mass, momentum, energy, wind mass). It includes mixing radiation.
    With Cascade, turbulent and thermal are separate inventory changes.
    The boundary heat flux includes diffusive transfer of K.
    """
    a, b = REGIONS[region]
    dt = np.diff(run["t"])
    faces = run["moving_faces"]
    active = faces[:, b] > faces[:, a]
    resets = np.diff(run["moving_resets"][:, list(REGIONS).index(region)])
    content = run["moving_content"]
    change = np.diff(content[:, b]-content[:, a], axis=0)
    rad = run["moving_radiated"]
    loss = np.diff(rad[:, b]-rad[:, a])
    flux = np.diff(_transfers(run), axis=0)
    ale, sweep = np.diff(run["moving_ale"], axis=0), np.diff(run["moving_sweep"], axis=0)

    def boundary(i):
        mass, wind, energy, work, kinetic, phi = flux[:, i].T
        heat = ale[:, i, 7]
        return dict(mass=mass, wind=wind, ambient=mass-wind, energy=energy, heat=heat,
                    work=work, kinetic=kinetic, potential=phi, enthalpy=energy-heat-work-kinetic-phi,
                    sweep_mass=sweep[:, i, 0], sweep_wind=sweep[:, i, 1], sweep_energy=sweep[:, i, 2],
                    sweep_work=sweep[:, i, 3], hlle_fraction=ale[:, i, 6]/dt)

    inner, outer = boundary(a), boundary(b)
    mass, wind, energy, thermal, kinetic, phi = change.T
    persistent = active[:-1] & active[1:] & (resets == 0)
    data = dict(dt=dt, persistent=persistent, inner=inner, outer=outer, radiated=loss,
                mass=mass, wind=wind, ambient=mass-wind, energy=energy, thermal=thermal,
                kinetic=kinetic, potential=phi)
    if "turbulent_energy" in run:
        # Raw moving_content stores total internal energy. Use the same
        # face indices to partition each snapshot before differencing.
        K = run["turbulent_energy"]
        stored = [row[left:right].sum() for row, (left, right) in zip(K, faces[:, [a, b]])]
        data["turbulent"] = np.diff(stored)
        data["thermal"] = thermal-data["turbulent"]
    if "moving_hot_exchange" in run:
        source = run["moving_hot_exchange"]
        data["hot_exchange"] = np.diff(source[:, b]-source[:, a], axis=0)
    if region == "hot":
        fed = np.diff(run["moving_unfed"]) == 0
        supplied = inner["energy"]-outer["energy"]-loss-kinetic-phi+outer["work"]
        if "hot_exchange" in data:
            supplied += data["hot_exchange"][:, 2]
        data["fed"] = fed
        data["retention_proxy"] = np.where(persistent & fed, supplied/(dt*run["injection"][2]), np.nan)
    return data
