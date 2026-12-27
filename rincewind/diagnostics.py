"""Source balances and parcel selections for saved wind calculations."""

import numpy as np

POSTSHOCK_AGE = .75  # R_star / v_circ


def source_balance(run):
    """Return mass, total energy and wind mass residuals, and radiated energy, in code units."""
    n = np.searchsorted(run["edges"][0, 1:], run["rsrc"], side="right")
    stored = run["U"][:, :n].sum(axis=1)
    losses = run["shell_radiated"][:, :n].sum(axis=1)
    # Both fluxes point to larger radii. The source includes gravitational potential energy.
    t, launch, inner = run["t"], run["launch_flux"], run["inner_flux"]
    residual = stored-stored[0]-(t-t[0])[:, None]*run["source"]+(launch-launch[0])-(inner-inner[0])
    residual[:, 2] += losses-losses[0]
    if "launch_hot_exchange" in run:
        exchange = run["launch_hot_exchange"]
        residual -= exchange-exchange[0]
    # Radial momentum also has geometric and gravitational sources.
    return residual[:, [0, 2, 3]], losses


def hot_inflow(run):
    """Select shocked parcels that had not cooled before passage."""
    # Conduction can cool gas just ahead of the front. Ignore the last 0.003 R_star / v_circ.
    shock = run["parcel_t_shock"]
    return np.isfinite(shock) & ~(run["parcel_t_cold"] < shock-.003)


def cooling_masks(run):
    """Select hot parcels observed to the same shock age and those cold by then."""
    shock, first = run["parcel_t_shock"], run["parcel_t_cold"]
    stop = shock + POSTSHOCK_AGE
    # A missing event time is NaN, so negate <= to retain parcels with no event.
    eligible = (hot_inflow(run) & np.isfinite(run["parcel_shock_chi"]) & (stop <= run["t"][-1])
                & ~(run["parcel_t_source"] <= stop) & ~(run["parcel_t_exit"] <= stop))
    return eligible, eligible & (first <= stop)
