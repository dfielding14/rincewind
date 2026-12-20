"""Plot output/fast.npz from the 512-cell fast-cooling example in the README."""

import matplotlib.pyplot as plt
import numpy as np

from movingmesh.mesh import shell_bounds
from movingmesh.radial import centers

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

frames = [50, 110, 200, 330, 500, 700]
with np.load("output/fast.npz") as run:
    times, edges, states = (run[key][frames] for key in ("t", "edges", "q"))
    contact = run["contact"][frames[-1]]
    start = np.searchsorted(edges[-1], run["rsrc"])
    _, a, b, shock = shell_bounds(states[-1], run["rho0"], run["cooling"][0, 0], start)

radii = centers(edges.T).T
rho, v, p, _ = states.transpose(2, 0, 1)
profiles = [(rho, "Density", r"$\rho$"), (p/rho, "Temperature", "$T$"),
            (p, "Pressure", "$P$"), (v, "Radial velocity", "$v_r$")]

if dbfplot:
    dbfplot.use()
    colors = dbfplot.colors("guppy_r", len(times), start=.12, stop=.88)
else:
    colors = plt.cm.plasma(np.linspace(.08, .74, len(times)))

fig, axes = plt.subplots(4, 2, sharex="col", width_ratios=(2, 1),
                         figsize=(7.5, 6.5), layout="constrained")
offset = 1.e3*(edges[-1]-contact)
for (wide, zoom), (values, name, symbol) in zip(axes, profiles):
    wide.set_ylabel(f"{name} {symbol}")
    for r, y, color in zip(radii, values, colors):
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
for t, r, d, color in zip(times, radii, rho, colors):
    density.annotate(f"{t:.2f}", (r[d.argmax()], d.max()), xytext=(0, 5),
                     textcoords="offset points", ha="center", color=color, fontsize=8)
axes[0, 1].text(.5, .1, f"Cold shell\n$t={times[-1]:.2f}$", transform=axes[0, 1].transAxes,
                ha="center", fontsize=8)
axes[2, 1].text(offset[shock]+.15, .14, "Forward shock", rotation=90, va="center", fontsize=8)
axes[2, 1].set_ylim(-.015, .29)
axes[3, 1].set_ylim(-.03, .6)
axes[3, 0].set(xlim=(0, .67), xlabel=r"Radius $r$")
axes[3, 1].set(xlim=(-1.2, 3.1), xlabel=r"$10^3\,(r-R_{\rm cd})$", xticks=range(-1, 4))

if dbfplot:
    # Four stacked profiles require a taller canvas than the paper preset.
    dbfplot.savefig(fig, "output/profiles.png", strict=True, ignore=("figure.size",))
else:
    fig.savefig("output/profiles.png", dpi=240)
plt.close(fig)
