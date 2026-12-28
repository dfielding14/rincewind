"""Thermal sputtering and accretion in one well-mixed gas phase (cgs)."""

from jax import lax
import jax.numpy as jnp

from ..radiation.atoms import K_B
from .model import GrainState, radius
from .sizes import moments, translate


# Choban et al. (2026), Table 3. Ascending powers of log10(T/K).
_YIELD = (
    (-226.85, 133.44, -32.573, 4.0057, -.24747, .0061212),  # C
    (-226.95, 127.94, -29.920, 3.5354, -.21055, .0050362),  # MgSiO3
    (-156.88, 82.110, -18.238, 2.0692, -.11933, .0027788),  # Fe
)


def sputtering(model, nH, T):
    """Positive radius loss rate [cm/s] at H nucleus density [cm⁻³] and T [K].

    Use model=None for the default graphite and silicate rates in that order.
    A mixture returns one rate per size bin including its sputter multiplier.
    """
    hot = jnp.clip(T, 1.e4, 1.e10)
    p = jnp.polyval(jnp.asarray(_YIELD).T[::-1], jnp.log10(hot)[..., None])
    materials = (1.e-4 / 31557600.) * 10.**p
    n = jnp.where(jnp.asarray(T) >= 1.e4, nH, 0.)
    if model is None:
        return n[..., None] * materials[..., :2]
    generic = 3.2e-18 * 1.4 / (1. + (2.e6/hot)**2.5)
    rates = jnp.concatenate((generic[..., None], materials), axis=-1)
    return n[..., None] * model.sputter * rates[..., model.yield_index]


def _flux(model, gas, nH, T, cold):
    H, T = gas[..., 0], jnp.asarray(T)
    active = (H > 0.) & (T > 0.) & (T <= 300.)
    density = jnp.where(active, nH*cold, 0.) / jnp.where(H > 0., H, 1.)
    speed = jnp.sqrt((8.*K_B/jnp.pi) * jnp.where(active, T, 1.)[..., None] / model.atomic_mass)
    return gas * density[..., None] * speed


def _growth(model, flux):
    b = model.nuclei
    supply = flux[..., None, :] / jnp.where(b > 0., b, 1.)
    key = jnp.min(jnp.where(b > 0., supply, jnp.inf), axis=-1)
    sticking = model.sticking
    if model.charging is not None:
        sticking = jnp.where(model.material == 0, 0., sticking)
    return sticking * key / (4.*model.density)


def growth(model, gas_nuclei, nH, T, cold=0.):
    """Radius gain rate [cm/s] for existing grains. Cold is the shielded fraction."""
    if model.charging is not None:
        raise ValueError("Charged grains need gas ions and flux. Use dust.impacts or dust.react")
    return _growth(model, _flux(model, jnp.asarray(gas_nuclei), nH, T, cold))


def _limit(b, gas, coefficients):
    """Scale all radius increments to fit the available elemental budgets."""
    # Scaling by s consumes a fraction A s + B s² + C s³ of each gas element.
    A, B, C = (coefficients @ b) / jnp.where(gas > 0., gas, 1.)
    upper = 1. / jnp.maximum(A, jnp.maximum(jnp.sqrt(jnp.maximum(B, 1.)),
                                            jnp.cbrt(jnp.maximum(C, 1.))))

    def refine(_, s):
        excess = jnp.maximum(s*(A + s*(B + s*C)) - 1., 0.)
        return s - excess / jnp.maximum(A + s*(2.*B + 3.*s*C), 1.)

    # For an active constraint the starting bound is within twice the root.
    scale = lax.fori_loop(0, 6, refine, upper)
    return jnp.min(jnp.where(b > 0., scale[..., None, :], 1.), axis=-1)


def _accrete(model, gas, grains, dt, nH, T, cold):
    a, square, _ = moments(model, grains)
    unit = (4.*jnp.pi/3.)*model.density*grains.number
    flux = _flux(model, gas, nH, T, cold)
    h = dt * _growth(model, flux)
    # A positive midpoint estimate of the remaining gas, using the initial area.
    demand = (3.*unit*square*h) @ model.nuclei
    mid = flux / (1. + .5*demand / jnp.where(gas > 0., gas, 1.))
    h = dt * _growth(model, mid)
    b = unit*h
    costs = jnp.stack((3.*square*b, 3.*a*b*h, b*h*h))
    h *= _limit(model.nuclei, gas, costs)
    return h, unit*h*(3.*square + h*(3.*a + h))


def _deposit(model, grains, mass):
    """Radius increments giving exactly the specified graphite mass gains."""
    slot = model.charging.cohorts
    first, second, _ = moments(model, grains)
    a, b = 3.*first[..., slot], 3.*second[..., slot]
    unit = ((4.*jnp.pi/3.)*model.density*grains.number)[..., slot]
    volume = mass/jnp.where(unit > 0., unit, 1.)
    # Solve h³ + 3 <r> h² + 3 <r²> h = volume from above.
    high = jnp.minimum(jnp.cbrt(volume), volume/jnp.where(b > 0., b, 1.))

    def refine(_, h):
        slope = b + h*(2.*a + 3.*h)
        return (volume + h*h*(a + 2.*h))/jnp.where(slope > 0., slope, 1.)

    return lax.fori_loop(0, 6, refine, high)


def evolve(model, grains, gas_nuclei, dt, nH, T, cold=0.):
    """Advance grain mass [g] and count, returning (grains, change in gas nuclei).

    Gas counts end in an element axis (H first), grains in a cohort axis.
    Time [s], nH [cm⁻³], T [K] and shielded fraction broadcast over phases.
    Conditions are held fixed. Only seeded cohorts grow, at T <= 300 K.
    """
    if model.charging is not None:
        raise ValueError("Charged grains need gas ions and flux. Use dust.react")
    return _evolve(model, grains, jnp.asarray(gas_nuclei), dt, nH, T, cold)


def _evolve(model, grains, gas, dt, nH, T, cold, carbon=None):
    dt = jnp.broadcast_arrays(dt, gas[..., 0], cold)[0][..., None]
    erosion = dt*sputtering(model, nH, T)
    increase, gain = 0., 0.
    if not (isinstance(cold, (int, float)) and cold == 0.):
        increase, gain = _accrete(model, gas, grains, dt, nH, T, cold)
        if carbon is not None:
            slot = model.charging.cohorts
            gain = gain.at[..., slot].set(carbon)
            if model.edges is not None:
                increase = increase.at[..., slot].set(_deposit(model, grains, carbon))

    if model.edges is not None:
        state = translate(model, grains, increase-erosion)
        delta = (grains.mass-state.mass) @ model.nuclei
        # Redistribution alone can leave either sign at roundoff.
        delta = jnp.where(jnp.asarray(T)[..., None] <= 300.,
                          jnp.minimum(delta, 0.), jnp.maximum(delta, 0.))
        return state, jnp.maximum(delta, -gas)

    state, loss = _shrink(model, grains, erosion)
    delta = (loss - gain) @ model.nuclei
    return GrainState(state.mass + gain, state.number), jnp.maximum(delta, -gas)


def _shrink(model, grains, erosion):
    """Remove a radius increment [cm] and return the mass change by bin."""
    if model.edges is not None:
        state = translate(model, grains, -erosion)
        return state, grains.mass-state.mass
    a = radius(model, grains)
    x = jnp.minimum(erosion / jnp.where(a > 0., a, 1.), 1.)
    x = jnp.where(x >= 1. - 8.*jnp.finfo(a.dtype).eps, 1., x)
    loss = grains.mass*x*(3. - x*(3. - x))
    mass = jnp.where(x < .5, grains.mass - loss, grains.mass*(1. - x)**3)
    number = jnp.where(mass > 0., grains.number, 0.)
    return GrainState(mass, number), loss
