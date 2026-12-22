"""Source balances and parcel selections for saved wind calculations."""

import numpy as np

from .physics import COLD

POSTSHOCK_AGE = .75  # R_star / v_circ


def source_balance(run):
    """Return mass, total energy and wind mass residuals, and radiated energy, in code units."""
    n = np.searchsorted(run["edges"][0, 1:], run["rsrc"], side="right")
    stored = run["U"][:, :n].sum(axis=1)
    losses = run["shell_radiated"][:, :n].sum(axis=1)
    # Both fluxes point to larger radii. The source includes gravitational potential energy.
    residual = stored-stored[0]-run["t"][:, None]*run["source"]+run["launch_flux"]-run["inner_flux"]
    residual[:, 2] += losses
    # Radial momentum also has geometric and gravitational sources.
    return residual[:, [0, 2, 3]], losses


def hot_inflow(run):
    """Select parcels that arrived hot at their shock."""
    # Gas can turn cold in the step of its shock, or just before it by conduction.
    # If it was already cold for 0.003 R_star / v_circ, it had cooled in the inflow.
    cold = run["parcel_t_cold"] < run["parcel_t_shock"]-.003
    return (run["parcel_shock_T_pre"] > COLD*run["cooling"][0, 0]) & ~cold


def cooling_masks(run):
    """Select hot parcels observed to the same shock age and those cold by then."""
    shock, first = run["parcel_t_shock"], run["parcel_t_cold"]
    stop = shock + POSTSHOCK_AGE
    # A missing event time is NaN, so negate <= to retain parcels with no event.
    eligible = (hot_inflow(run) & np.isfinite(run["parcel_shock_chi"]) & (stop <= run["t"][-1])
                & ~(run["parcel_t_source"] <= stop) & ~(run["parcel_t_exit"] <= stop))
    return eligible, eligible & (first <= stop)
