"""Plot the uniform or transonic cooling-flow wind example from the README."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from movingmesh.mesh import shell_bounds
from movingmesh.radial import centers

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inflow", action="store_true", help="Plot the cooling flow in output/inflow.npz")
inflow = parser.parse_args().inflow
output = "output/inflow_profiles.png" if inflow else "output/profiles.png"
with np.load("output/inflow.npz" if inflow else "output/fast.npz") as run:
    if inflow:
        frames = np.linspace(0, len(run["t"])-1, 7).round().astype(int)
    else:
        frames = [0, 50, 110, 200, 330, 500, 700]
    times, edges, states = (run[key][frames] for key in ("t", "edges", "q"))
    contact = run["contact"][frames[-1]]
    start = np.searchsorted(edges[-1], run["rsrc"])
    radii = centers(edges.T).T
    rho, v, p, _ = states.transpose(2, 0, 1)
    # Estimate the unperturbed density at the current positions of the moving cells.
    rho0 = np.interp(radii[-1], radii[0], rho[0]) if inflow else run["rho0"]
    _, a, b, shock = shell_bounds(states[-1], rho0, run["cooling"][0, 0], start, xp=np)

profiles = [(rho, "Density", r"$\rho$"), (p/rho, "Temperature", "$T$"),
            (p, "Pressure", "$P$"), (v, "Radial velocity", "$v_r$")]

if dbfplot:
    dbfplot.use(font="fira-sans")
    colors = dbfplot.colors("guppy_r", len(times)-1, start=.12, stop=.88)
else:
    colors = plt.cm.plasma(np.linspace(.08, .74, len(times)-1))

fig, axes = plt.subplots(4, 2, sharex="col", width_ratios=(2, 1),
                         figsize=(7.5, 6.5), layout="constrained")
for ax in axes.flat:
    ax.tick_params(which="both", top=True, right=True, direction="in")

if inflow:
    limits = (4, 8)
    left, right = np.searchsorted(radii[-1], limits)
    detail = slice(left-1, right+1)
    # Exclude the distant halo from the vertical autoscale.
    far = np.zeros_like(radii, dtype=bool)
    far[:, 1:] = radii[:, :-1] > limits[1]
else:
    offset = 1.e3*(edges[-1]-contact)

for (wide, zoom), (values, name, symbol) in zip(axes, profiles):
    wide.set_ylabel(f"{name} {symbol}")
    if inflow:
        values = np.ma.masked_where(far, values)
        wide.plot(radii[0], values[0], color="0.35", ls="--", lw=1, label="Initial inflow")
    for t, r, y, color in zip(times[1:], radii[1:], values[1:], colors):
        wide.plot(r, y, color=color, label=f"$t={t:.2f}$")

    zoom.set_ylabel(symbol)
    if inflow:
        zoom.axvline(contact, color="0.4", ls=":", lw=1, label="Contact")
        if 0 < shock < len(rho[-1]):
            zoom.axvline(edges[-1, shock], color="0.4", ls="--", lw=.8, label="Shock proxy")
        zoom.plot(radii[-1, detail], values[-1, detail], color=colors[-1])
    else:
        zoom.axvspan(offset[a], offset[b], color="0.92", lw=0)
        zoom.axvline(offset[shock], color="0.4", ls="--", lw=.8)
        zoom.plot(1.e3*(radii[-1]-contact), values[-1], color=colors[-1])

for ax in [*axes[:3, 0], *axes[:2, 1]]:
    ax.set_yscale("log")
density = axes[0, 0]
axes[3, 0].set_xlabel(r"Radius $r$")
if inflow:
    density.margins(y=.2)
    density.legend(loc="upper right", ncols=4, columnspacing=1, frameon=False, fontsize=8)
    axes[3, 0].set_xlim(0, limits[1])
    axes[3, 0].axhline(0, color="0.6", lw=.6)
    axes[0, 1].text(.5, .83, f"$t={times[-1]:.2f}$", transform=axes[0, 1].transAxes, ha="center", fontsize=9)
    axes[2, 1].legend(loc="center", bbox_to_anchor=(.47, .28), frameon=False,
                      fontsize=8, handlelength=1.2, handletextpad=.4)
    axes[3, 1].set(xlim=limits, xlabel=r"Radius $r$")
else:
    density.set_ylim(5.e-4, 1.e4)
    density.text(.04, .84, r"Time $t$", transform=density.transAxes, fontsize=9)
    for t, r, d, color in zip(times[1:], radii[1:], rho[1:], colors):
        peak = start + d[start:].argmax()
        density.annotate(f"{t:.2f}", (r[peak], d[peak]), xytext=(0, 5),
                         textcoords="offset points", ha="center", color=color, fontsize=8)
    shell = f"Cold shell\n$t={times[-1]:.2f}$"
    axes[0, 1].text(.5, .1, shell, transform=axes[0, 1].transAxes, ha="center", fontsize=8)
    axes[2, 1].text(offset[shock]+.15, .14, "Forward shock", rotation=90, va="center", fontsize=8)
    axes[2, 1].set_ylim(-.015, .29)
    axes[3, 0].set_xlim(0, .67)
    axes[3, 1].set_xlabel(r"$10^3\,(r-R_{\rm cd})$")
    axes[3, 1].set(xlim=(-1.2, 3.1), ylim=(-.03, .6), xticks=range(-1, 4))

if dbfplot:
    # Four stacked profiles require a taller canvas than the paper preset.
    dbfplot.savefig(fig, output, strict=True, ignore=("figure.size",))
else:
    fig.savefig(output, dpi=240)
plt.close(fig)
