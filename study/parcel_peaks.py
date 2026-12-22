"""How far did initially cold halo gas travel, and how hot did it get?"""

import argparse
from pathlib import Path

import numpy as np


def measure(run):
    """Masses in M0, distances in R_star and specific energies in v_circ^2."""
    if "parcel_edges" not in run or run["inflow"] <= 0:
        raise ValueError("Use a cooling-flow archive with parcel tracking enabled")
    vc = run["vc"]
    m0 = run["inflow"]*run["rsrc"]/vc
    # The sink counts all ambient gas, even outside the sampled mass range.
    accreted = run["ambient_accreted"][-1]/m0

    # Follow gas already cold at launch that was shocked and never entered the source.
    cold = ((run["parcel_t_cold"] == 0) & np.isfinite(run["parcel_t_shock"])
            & np.isnan(run["parcel_t_source"]))
    dm = np.diff(run["parcel_edges"])[cold]/m0
    if not cold.any():
        return accreted, 0., 0., np.nan, np.nan

    # The lifetime maxima need not occur together or at a saved snapshot.
    lift = (run["parcel_r_max"][cold]-run["parcel_r"][0, cold])/run["rsrc"]
    peak = run["parcel_T_max"][cold]
    reheated = dm[peak >= .5*vc**2].sum()
    energy = peak/((run["gamma"]-1)*vc**2)
    return accreted, dm.sum(), reheated, np.average(lift, weights=dm), np.average(energy, weights=dm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    print("archive  M_acc/M0  M_cold,swept/M0  M_reheated/M0  <dr_max>/R_star  <u_peak>/v_circ^2")
    for path in args.archives:
        with np.load(path) as run:
            try:
                values = measure(run)
            except ValueError as error:
                parser.error(f"{path}: {error}")
        print(path.name, *(f"{v:.5g}" if np.isfinite(v) else "-" for v in values))
