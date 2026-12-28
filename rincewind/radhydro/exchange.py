"""Optional exchange of bound electrons with neutral or singly ionized H and He."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import EV


class Yield(NamedTuple):
    ion: np.ndarray        # initial charge-state index
    partner: np.ndarray    # 0 for H, 1 for He
    photons: np.ndarray    # [emitting reaction, group] per event


class Exchange(NamedTuple):
    up: np.ndarray         # X^q + B+ -> X^(q+1) + B0 [cm^3/s]
    down: np.ndarray       # X^q + B0 -> X^(q-1) + B+
    escape_up: np.ndarray  # prompt radiation per event [erg]
    escape_down: np.ndarray
    bands_up: Yield | None = None
    bands_down: Yield | None = None


def from_tables(data, charge, bare, threshold):
    """Return None or checked rates for both partners, H then He."""
    if "cx_ion" not in data or "cx_rec" not in data:
        if any(k in data for k in ("cx_ion", "cx_rec", "cx_emission_ion", "cx_emission_rec")):
            raise ValueError("Charge exchange requires both cx_ion and cx_rec rates")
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

    def bands(key, prompt, rate):
        if key not in data:
            return None
        energy = EV*np.asarray(data["energy"])
        power = np.asarray(data[key], float)
        if (power.shape != (*prompt.shape, len(energy))
                or not np.all(np.isfinite(power) & (power >= 0.))):
            raise ValueError(f"Need nonnegative {key}[ion, partner, group] in erg per event")
        if np.any(power.sum(-1) > (1.+1.e-12)*prompt):
            raise ValueError(f"{key} exceeds the prompt radiation per event")
        # Pack only emitting reactions. Atomic indices also work when H₂ is appended.
        ion, partner = np.nonzero(power.any(-1) & rate.any(0))
        if ion.size:
            return Yield(ion, partner, power[ion, partner]/energy)

    light_up = escaped("cx_heat_ion", gain_up)
    light_down = escaped("cx_heat_rec", gain_down)
    return Exchange(up, down, light_up, light_down,
                    bands("cx_emission_ion", light_up, up),
                    bands("cx_emission_rec", light_down, down))


def _coefficient(table, at):
    i, w = at
    w = w[:, None, None]
    return (1-w)*table[i]+w*table[i+1]


def channels(pair, number, at):
    """Yield initial ions, events/cm³/s and group photons/event in each direction."""
    if pair is None:
        return
    for rate, bands, positive in ((pair.up, pair.bands_up, 1),
                                  (pair.down, pair.bands_down, 0)):
        if bands is not None:
            ion, partner, photons = bands
            k = _coefficient(rate, at)[:, ion, partner]
            events = number[:, ion]*(k*number[:, 2*partner+positive])
            yield ion, events, photons


def count_error(x, y, z, frequency, dt):
    """Bound the exchange count mismatch for each reacting ion, including H and He.

    Each charge equation uses the new population z for one reactant and
    the last guess y for the other. The photon and energy budgets use
    the same iterate for both. Evaluate each ion's outgoing frequency
    at that iterate. Multiplying by dt |z-y| gives the count discrepancy
    in units of the reference abundance of the ion's element.
    """
    dose = dt*frequency
    population = jnp.maximum(y, z)
    # A rapid cycle can process more than the initial inventory x.
    # Use an absolute tolerance for negligible populations and counts.
    scale = jnp.maximum(x, population*jnp.maximum(1., dose))
    return jnp.max(dose*abs(z-y)/jnp.maximum(scale, 1.e-14), axis=1)


def reactions(pair, number, at):
    """Rates from both ends of each reaction [s⁻¹] and total prompt erg/cm³/s."""
    ion = _coefficient(pair.up, at)
    rec = _coefficient(pair.down, at)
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
