"""Mass and travel times on a spherical, steady cooling-flow profile."""

import numpy as np
from scipy.integrate import cumulative_trapezoid

from rincewind.physics import GAMMA
from study.halo_potential import NFWStars
from study.halo_scales import FB


def halo_budget(halo, r, states, *, gravity=None):
    """Return cumulative masses [g], times [s] and gas fractions at each radius.

    Supply increasing physical radii [cm] up to R200c and states=flow(r)
    from radhydro.cooling_flow. The gas integral starts at the first radius.
    For an NFWStars model, supply the same gravity used to set up the flow.
    Additional fractions compare gas to the extended component locally
    and gas plus all enclosed stars to the halo's baryon allowance. Times measure
    inward travel from r to the first radius in the fixed velocity field.
    """
    r = np.asarray(r, dtype=float)
    states = np.asarray(states, dtype=float)
    if (r.ndim != 1 or len(r) < 2 or not np.all(np.diff(r) > 0.)
            or not 0. < r[0] < r[-1] <= halo.r200 * (1 + 1.e-12)):
        raise ValueError("Need increasing positive radii inside R200c")
    if states.shape != (len(r), 3) or not np.isfinite(states).all():
        raise ValueError("Need density, velocity and pressure at each radius")
    rho, v, pressure = states.T
    if np.any(rho <= 0.) or np.any(v >= 0.) or np.any(pressure <= 0.):
        raise ValueError("Need positive density and pressure and strictly inward flow")

    def integrate(y):
        return cumulative_trapezoid(y, r, initial=0.)

    u = -v
    sound = np.sqrt(GAMMA * pressure / rho)
    gas_per_cm = 4 * np.pi * r**2 * rho
    total_per_cm = halo.mass / halo.r200
    gas = integrate(gas_per_cm)
    enclosed = r * total_per_cm
    components = {}
    if gravity is not None:
        if not isinstance(gravity, NFWStars) or gravity.halo != halo:
            raise ValueError("Supply NFWStars for the same halo")
        x = np.minimum(r, halo.r200)
        halo_mass, stars = gravity.mass_fractions(x)
        extended, stellar = gravity.mass_slopes(x)
        components["extended_shell_fraction"] = gas_per_cm / (total_per_cm * extended)
        components["gas_plus_stars_fraction"] = (gas / halo.mass + stars) / FB
        enclosed = halo.mass * (halo_mass + stars)
        total_per_cm = total_per_cm * (extended + stellar)
    return dict(components, gas_mass=gas, total_mass=enclosed,
                budget_fraction=gas / (FB * halo.mass),
                enclosed_fraction=gas / enclosed,
                shell_fraction=gas_per_cm / total_per_cm,
                inflow_rate=gas_per_cm * u,
                travel_time=integrate(1 / u),
                sound_time=integrate(1 / sound),
                signal_time=integrate(1 / (u + sound)))
