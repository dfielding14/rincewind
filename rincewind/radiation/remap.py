"""Move ion fractions between saved shells using ordered intervals of gas mass."""

import numpy as np


def advection(data):
    """Return per-shell injection rates and per-interval accreted masses in code units."""
    # Match wind.initial_state. Powered runs keep every face inside rsrc fixed.
    edges = np.asarray(data["edges"])[0]
    inner, outer = edges[:-1], edges[1:]
    mdot = float((data["source"] if "source" in data else data["injection"])[0])
    if not 0 <= mdot < np.inf:
        raise ValueError("Expected a finite nonnegative wind mass rate")
    injection = np.zeros(inner.size)
    if mdot:
        volume = (outer-inner) * (outer**2 + outer*inner + inner**2)
        source = outer <= data["rsrc"]
        if not np.any(source) or outer[source][-1] != data["rsrc"]:
            raise ValueError("Expected a mesh face at the wind source radius")
        injection[source] = mdot * volume[source] / volume[source].sum()

    # A cooling-flow sink can accrete wind as well as ambient gas. Neither
    # ambient_accreted nor the net outward budget measures this total loss.
    closed = np.isnan(data["sonic"]) if "sonic" in data else data.get("inflow") == 0
    if closed:
        sink = np.zeros(len(data["t"])-1)  # Reflecting wall, up to roundoff.
    elif "inner_flux" in data:
        sink = -np.diff(np.asarray(data["inner_flux"])[:, 0])
        if sink.size != len(data["t"])-1 or not np.all((sink >= 0) & np.isfinite(sink)):
            raise ValueError("Expected cumulative inner mass flux to be nonincreasing")
    else:
        raise ValueError("Need inner_flux for an open inner boundary. Rerun with face_budgets=True.")
    return injection, sink


def remap(fractions, mass, new_mass, added, sink, wind, reservoir):
    """Mix injected wind, remove accreted gas, then fill the new shells in order.

    Rows of fractions hold one ion fraction per column, with the same elemental
    abundances in all gas. Wind and reservoir are single rows. Masses use a
    common unit. Added is the mass supplied to each old shell in this interval.
    Gas remaining outside the new grid leaves, and any shortfall enters from
    the outer reservoir. This first-order reconstruction cannot recover flux
    reversals or mixing within an output interval.
    """
    mass, new_mass, added = (np.asarray(m, np.longdouble) for m in (mass, new_mass, added))
    sink = np.longdouble(sink)
    if (mass.ndim != 1 or new_mass.ndim != 1 or added.shape != mass.shape
            or not np.all(mass > 0) or not np.all(new_mass > 0) or not np.all(added >= 0)
            or not np.isfinite(np.r_[mass, new_mass, added]).all() or not 0 <= sink < np.inf):
        raise ValueError("Expected positive shell masses and nonnegative injection and sink")

    remaining = np.r_[mass+added, np.inf]
    mixed = (mass[:, None]*fractions + added[:, None]*wind) / remaining[:-1, None]
    donors = np.vstack((mixed, reservoir))
    j = 0
    while sink >= remaining[j]:
        sink -= remaining[j]
        j += 1
    remaining[j] -= sink

    # Walk the overlapping intervals directly. Differencing cumulative ion
    # totals can erase trace populations and shells of very small mass.
    result = np.zeros((new_mass.size, donors.shape[1]), np.longdouble)
    for i, needed in enumerate(new_mass):
        while needed > 0:
            overlap = min(needed, remaining[j])
            result[i] += overlap * donors[j]
            needed -= overlap
            remaining[j] -= overlap
            if remaining[j] == 0:
                j += 1
    return np.asarray(result / new_mass[:, None], float)
