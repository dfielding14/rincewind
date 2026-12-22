"""Measure the steady-flow test and compare the same confined wind on two meshes."""

import matplotlib.pyplot as plt
import numpy as np

from rincewind.bubble import bubble
from rincewind.radial import centers

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

if dbfplot:
    dbfplot.use()
fig, (flow, wind) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")

# The reference inflow has the same mass flux at every radius.
for name, label, style in [("pulse", "1% density pulse", "-"), ("hold", "Steady inflow", "--")]:
    with np.load(f"output/steady/{name}-s1-n64.npz") as run:
        r = centers(run["edges"][0])
        rho, v, _, _ = run["q"].transpose(2, 0, 1)
        mdot = -4*np.pi*r**2*rho*v
        change = abs(mdot/run["inflow"]-1).max(axis=1)
        flow.plot(run["t"], 100*change, style, label=label)
        print(name, "peak and final fractional changes", change.max(), change[-1])
flow.margins(x=0)
flow.set(ylim=(-.2, 5), ylabel="Largest change in inflow rate [%]")
flow.legend(loc="upper right", frameon=False, fontsize=8)

# Keep the source on, even after the contact returns to the injection region.
wind.axhspan(0, 1, color=".94")
for n, fixed, style in [(192, False, "-"), (384, True, "--")]:
    case = bubble(4, 10, 2, fp=1, alpha=0, end=6, frames=120, n=n, fixed=fixed)
    radius = case["contact"]/case["rsrc"]
    grid = "Fixed" if fixed else "Moving"
    wind.plot(case["t"], radius, style, label=f"{grid}, {n} cells")
    i = np.nanargmax(radius)
    j = i + np.flatnonzero(radius[i:] <= 1)[0]
    print(grid, "maximum contact radius", radius[i], "return interval", case["t"][j-1:j+1])
wind.set(xlim=(0, 6), ylim=(0, 1.85), ylabel=r"Contact radius  $R_{\rm cd}/R_\star$")
wind.text(3, .85, "Wind source", ha="center", color=".3", fontsize=8)
wind.legend(loc="lower center", frameon=False, fontsize=8)
for ax in (flow, wind):
    ax.set_xlabel(r"Time  $t\,v_{\rm circ}/R_\star$")
    ax.tick_params(which="both", top=True, right=True, direction="in")

if dbfplot:
    # Both time series fit in a single short row.
    dbfplot.savefig(fig, "output/inflow-checks.png", strict=True, ignore=("figure.size",))
else:
    fig.savefig("output/inflow-checks.png", dpi=240)
plt.close(fig)
