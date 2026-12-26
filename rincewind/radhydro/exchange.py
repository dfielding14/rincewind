"""Optional exchange of bound electrons with neutral or singly ionized H and He."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import EV


class Exchange(NamedTuple):
    up: np.ndarray         # X^q + B+ -> X^(q+1) + B0 [cm^3/s]
    down: np.ndarray       # X^q + B0 -> X^(q-1) + B+
    escape_up: np.ndarray  # prompt radiation per event [erg]
    escape_down: np.ndarray


def from_tables(data, charge, bare, threshold):
    """Return None or checked rates for both partners, H then He."""
    if "cx_ion" not in data and "cx_rec" not in data:
        return None
    if not np.array_equal(data["Z"][:2], [1, 2]):
        raise ValueError("Charge exchange requires H and He as the first two elements")
    up, down = [np.asarray(data[k], float) for k in ("cx_ion", "cx_rec")]
    for values in (up, down):
        if (values.shape != (len(data["logT"]), len(charge), 2)
                or not np.all(np.isfinite(values) & (values >= 0.))
                or values[:, :2].any() or values[:, 2:5, 1].any()):
            raise ValueError("Charge exchange needs distinct partners. Count He with H once.")
    if up[:, bare].any() or down[:, charge == 0].any():
        raise ValueError("Charge exchange cannot connect two different elements")
    partner = threshold[[0, 2]]
    # Ground-state energy released, before partition into heat and radiation.
    gain_up = partner-threshold[:, None]
    gain_down = np.roll(threshold, 1)[:, None]-partner

    def escaped(key, gain):
        heat = np.asarray(data.get(key, gain), float)
        if heat.shape != gain.shape or not np.isfinite(heat).all():
            raise ValueError(f"Need {key}[ion, partner] in eV per event")
        # Cap the kinetic yield at the available energy. In the absence
        # of a yield table the entire defect is thermal.
        return EV*np.maximum(0., gain-heat)

    return Exchange(up, down, escaped("cx_heat_ion", gain_up),
                    escaped("cx_heat_rec", gain_down))


def reactions(pair, number, at):
    """Rates from both ends of each reaction [s⁻¹] and escaped erg/cm³/s."""
    i, w = at
    w = w[:, None, None]
    ion = (1-w)*pair.up[i]+w*pair.up[i+1]
    rec = (1-w)*pair.down[i]+w*pair.down[i+1]
    neutral, positive = number[:, None, 0:4:2], number[:, None, 1:4:2]
    up = ion*positive
    down = rec*neutral
    # A bound electron moves from one species to another. Apply the same
    # reaction to the light partner with the direction reversed.
    gain = jnp.sum(up, -1).at[:, 0:4:2].add(jnp.sum(number[..., None]*rec, 1))
    loss = jnp.sum(down, -1).at[:, 1:4:2].add(jnp.sum(number[..., None]*ion, 1))
    prompt = jnp.sum(number[..., None]*(up*pair.escape_up+down*pair.escape_down), (1, 2))
    return gain, loss, prompt


def extrapolate(rates, residual, memory, scale, tol):
    """Depth-one Anderson mixing for slow equilibrium of the two partners.

    Minimize the estimated rate residual in each shell. Near convergence
    use the ordinary fixed-point update. Never extrapolate through zero.
    """
    old, last = memory
    step = [(r-s)/scale for r, s in zip(residual, last)]
    numerator = sum(jnp.sum(d*r/scale, axis=1) for d, r in zip(step, residual))
    denominator = sum(jnp.sum(d*d, axis=1) for d in step)
    error = jnp.max((abs(residual[0])+abs(residual[1]))/scale, axis=1)
    weight = jnp.where(error > tol, numerator/jnp.maximum(denominator, 1.e-180), 0.)
    return tuple(jnp.maximum(0., v-weight[:, None]*(v-u)) for v, u in zip(rates, old))
