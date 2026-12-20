"""Plot the uniform or cooling-flow wind example from the README."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from movingmesh.mesh import shell_bounds
from movingmesh.physics import Cooling, cooling_flow
from movingmesh.radial import centers

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inflow", action="store_true", help="Plot the cooling flow in output/inflow.npz")
inflow = parser.parse_args().inflow
frames = [0, 25, 50, 75, 100, 125, 150] if inflow else [0, 50, 110, 200, 330, 500, 700]
output = "output/inflow_profiles.png" if inflow else "output/profiles.png"
with np.load("output/inflow.npz" if inflow else "output/fast.npz") as run:
    times, edges, states = (run[key][frames] for key in ("t", "edges", "q"))
    contact = run["contact"][frames[-1]]
    start = np.searchsorted(edges[-1], run["rsrc"])
    rho0 = run["rho0"]
    if inflow:
        # Compare with the initial atmosphere at the current cell positions.
        ambient, _ = cooling_flow(edges[0, 0], edges[0, -1], run["vc"], run["inflow"],
                                  Cooling(*run["cooling"].T))
        rho0 = ambient(centers(edges[-1]))[:, 0]
    _, a, b, shock = shell_bounds(states[-1], rho0, run["cooling"][0, 0], start)

radii = centers(edges.T).T
rho, v, p, _ = states.transpose(2, 0, 1)
profiles = [(rho, "Density", r"$\rho$"), (p/rho, "Temperature", "$T$"),
            (p, "Pressure", "$P$"), (v, "Radial velocity", "$v_r$")]

if dbfplot:
    dbfplot.use()
    colors = dbfplot.colors("guppy_r", len(times)-1, start=.12, stop=.88)
else:
    colors = plt.cm.plasma(np.linspace(.08, .74, len(times)-1))

fig, axes = plt.subplots(4, 2, sharex="col", width_ratios=(2, 1),
                         figsize=(7.5, 6.5), layout="constrained")
offset = 1.e3*(edges[-1]-contact)
for (wide, zoom), (values, name, symbol) in zip(axes, profiles):
    wide.set_ylabel(f"{name} {symbol}")
    if inflow:
        wide.plot(radii[0], values[0], color="0.35", ls="--", lw=1, label="Initial inflow")
    for r, y, color in zip(radii[1:], values[1:], colors):
        wide.plot(r, y, color=color)

    # Mark the cold interval and forward shock used by the timestep history.
    zoom.set_ylabel(symbol)
    zoom.axvspan(offset[a], offset[b], color="0.92", lw=0)
    zoom.axvline(offset[shock], color="0.4", ls="--", lw=.8)
    zoom.plot(1.e3*(radii[-1]-contact), values[-1], color=colors[-1])

for ax in [*axes[:3, 0], *axes[:2, 1]]:
    ax.set_yscale("log")
density = axes[0, 0]
density.set_ylim(5.e-4, 1.e4)
density.text(.04, .84, r"Time $t$", transform=density.transAxes, fontsize=9)
for t, r, d, color in zip(times[1:], radii[1:], rho[1:], colors):
    peak = start + d[start:].argmax()
    density.annotate(f"{t:.2f}", (r[peak], d[peak]), xytext=(0, 5),
                     textcoords="offset points", ha="center", color=color, fontsize=8)
axes[3, 0].set_xlabel(r"Radius $r$")
axes[3, 1].set_xlabel(r"$10^3\,(r-R_{\rm cd})$")
shell = f"Cold shell\n$t={times[-1]:.2f}$"
if inflow:
    density.legend(loc="upper right", frameon=False, fontsize=8)
    axes[0, 1].annotate(shell, ((offset[a]+offset[b])/2, .006), xytext=(8, .006),
                        arrowprops=dict(arrowstyle="->", lw=.8), va="center", fontsize=8)
    axes[2, 1].set_ylim(-.015, .22)
    axes[3, 0].set_yscale("symlog", linthresh=.02)
    axes[3, 0].set(xlim=(0, .52), ylim=(-.2, 25))
    axes[3, 0].axhline(0, color="0.6", lw=.6)
    axes[3, 1].set(xlim=(-7, 31), ylim=(-.1, 1.5), xticks=(0, 10, 20, 30))
else:
    axes[0, 1].text(.5, .1, shell, transform=axes[0, 1].transAxes, ha="center", fontsize=8)
    axes[2, 1].set_ylim(-.015, .29)
    axes[3, 0].set_xlim(0, .67)
    axes[3, 1].set(xlim=(-1.2, 3.1), ylim=(-.03, .6), xticks=range(-1, 4))

axes[2, 1].text(offset[shock]+(1.5 if inflow else .15), .10 if inflow else .14,
                "Forward shock", rotation=90, va="center", fontsize=8)

if dbfplot:
    # Four stacked profiles require a taller canvas than the paper preset.
    dbfplot.savefig(fig, output, strict=True, ignore=("figure.size",))
else:
    fig.savefig(output, dpi=240)
plt.close(fig)
