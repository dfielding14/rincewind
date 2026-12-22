"""Make the two figures in the README from the uniform wind or the matched inflow pair."""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from rincewind.bubble import compare
from rincewind.mesh import shell_bounds
from rincewind.radial import centers

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None


def shell():
    with np.load("output/fast.npz") as run:
        frames = [50, 110, 200, 330, 500, 700]
        t, x, q = (run[key][frames] for key in ("t", "edges", "q"))
        contact = run["contact"][-1]
        start = np.searchsorted(x[-1], run["rsrc"])
        _, a, b, shock = shell_bounds(q[-1], run["rho0"], run["cooling"][0, 0], start, xp=np)
    r = centers(x.T).T
    rho, _, pressure, _ = q.transpose(2, 0, 1)
    width = x[-1, b]-x[-1, a]
    print(f"Cold shell at t={t[-1]:g} spans {b-a} cells and {width/x[-1, shock]:.2%} of the shock radius")

    fig, axes = plt.subplots(2, 2, sharex="col", sharey="row", width_ratios=(1.65, 1), layout="constrained")
    colors = (dbfplot.colors("guppy_r", len(t), start=.12, stop=.88) if dbfplot
              else plt.cm.plasma(np.linspace(.1, .78, len(t))))
    # Keep every cell face in the enlargement. Only positions are shifted.
    offset = 1000*(x[-1]-contact)
    for (wide, zoom), values, label in zip(axes, (rho, pressure/rho), (r"Density  $\rho$", "Temperature  $T$")):
        for radius, profile, color in zip(r, values, colors):
            wide.plot(radius, profile, color=color)
        wide.set(yscale="log", ylabel=label, xlim=(0, .69))
        zoom.axvspan(offset[a], offset[b], color=".93", lw=0)
        zoom.stairs(values[-1], offset, baseline=None, color=colors[-1])
        zoom.axvline(offset[shock], ls="--", color=".35", lw=.9)
        zoom.set_xlim(-.7, 2.95)

    density, close = axes[0]
    density.set_ylim(7.e-4, 4.e3)
    density.text(.04, .90, "Time $t$", transform=density.transAxes, va="top", fontsize=9)
    for time, radius, profile, color in zip(t, r, rho, colors):
        peak = start + profile[start:].argmax()
        density.annotate(f"{time:.2f}", (radius[peak], profile[peak]), xytext=(0, 4),
                         textcoords="offset points", ha="center", color=color, fontsize=8)
    # The short strokes span the cold band only. Several faces nearly coincide at each edge.
    close.vlines(offset[a:b+1], .55, .65, transform=close.get_xaxis_transform(), color=".25", lw=.8)
    middle = (offset[a]+offset[b])/2
    close.text(middle, .48, f"{b-a} cells", transform=close.get_xaxis_transform(), ha="center", fontsize=9)
    close.text(middle, .22, "Cold shell\n$t=0.70$", transform=close.get_xaxis_transform(), ha="center", fontsize=9)
    axes[1, 0].set(xlabel="Radius  $r$", ylim=(.001, 105))
    axes[1, 1].set_xlabel(r"$10^3\,(r-R_{\rm cd})$")
    axes[1, 1].text(offset[shock]+.1, .25, "Shock proxy", rotation=90, fontsize=8, color=".3")
    return fig


def inflow():
    with np.load("output/inflow.npz") as wind, np.load("output/control.npz") as control:
        compare(wind, control)
        np.testing.assert_array_equal(wind["parcel_edges"], control["parcel_edges"])
        # Follow the same initial ambient mass rank on two different meshes.
        mass = wind["parcel_edges"]/wind["inflow"]
        i = np.argmin(abs(.5*(mass[1:]+mass[:-1])-2.995))
        cut, t = wind["cooling"][0, 0], wind["t"]
        fig, (radial, parcel) = plt.subplots(1, 2, sharey=True, figsize=(6.5, 2.75), layout="constrained")
        for run, label, style, color in [(wind, "Wind", "-", "C1"), (control, "No wind", "--", "C2")]:
            r = centers(run["edges"][-1])
            rho, _, pressure, _ = run["q"][-1].T
            history = run["parcel_T"][:, i]/cut
            radial.plot(r, pressure/rho/cut, style, color=color)
            parcel.plot(t, history, style, color=color, label=label)
            for ax, end in [(radial, run["parcel_r"][-1, i]), (parcel, t[-1])]:
                ax.plot(end, history[-1], "o", color=color, mec="white", mew=.6, ms=5, zorder=4)
        for key, label in [("contact", "Contact"), ("shock_radius", "Shock")]:
            r = wind[key][-1]
            radial.axvline(r, ls=":", lw=.9, color=".4")
            radial.text(r+.12, 1.8, label, rotation=90, fontsize=8, color=".3")
        shock = wind["parcel_t_shock"][i]
        parcel.axvline(shock, ls=":", lw=.9, color=".4")
        parcel.text(shock-.06, 1.65, "Shock", rotation=90, fontsize=8, ha="right", color=".3")
    radial.set(yscale="log", ylim=(.6, 1800), xlim=(0, 8.2), xlabel=r"Radius  $r/R_\star$",
               ylabel=r"Temperature  $T/T_{\rm cut}$")
    radial.text(.05, .49, r"$t=2.1\,R_\star/v_{\rm circ}$", transform=radial.transAxes, fontsize=8)
    parcel.set(xlim=(0, 2.2), xlabel=r"Time  $t\,v_{\rm circ}/R_\star$")
    parcel.text(.05, .91, r"$m_{\rm a}\simeq 3M_0$", transform=parcel.transAxes, fontsize=9)
    parcel.legend(loc="lower left", frameon=False, fontsize=8)
    return fig


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inflow", action="store_true", help="Plot the transonic wind and its matched control")
pair = parser.parse_args().inflow
if dbfplot:
    dbfplot.use()
fig = inflow() if pair else shell()
for ax in fig.axes:
    ax.tick_params(which="both", top=True, right=True, direction="in")
path = "output/inflow.png" if pair else "output/shell.png"
if dbfplot:
    # The two inflow panels share a single, shorter row.
    dbfplot.savefig(fig, path, strict=True, ignore=("figure.size",) if pair else ())
else:
    fig.savefig(path, dpi=240)
plt.close(fig)
