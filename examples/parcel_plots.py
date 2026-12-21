"""Matched cooling-flow winds. Run from the repository root after the README example."""

from pathlib import Path

import dbfplot
import matplotlib.pyplot as plt
import numpy as np

from rincewind.bubble import compare

folder = Path("output/parcels")
dbfplot.use(font="computer-modern", latex=True)
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
slopes = {"m23": "-2/3", "flat": "0", "p12": "+1/2"}
time_label = r"Time  $t\,v_{\rm circ}/R_\star$"

pairs = []
for name in slopes:
    with np.load(folder/f"{name}-wind.npz") as w, np.load(folder/f"{name}-control.npz") as c:
        wind, control = dict(w), dict(c)
    compare(wind, control)  # require the same background physics and output times
    np.testing.assert_array_equal(wind["parcel_edges"], control["parcel_edges"])
    pairs.append((wind, control))


def time_panels(rows, height):
    fig, axes = plt.subplots(rows, 3, sharex=True, sharey="row", figsize=(7.2, height))
    fig.subplots_adjust(left=.092, right=.949, bottom=.48/height, top=1-.30/height,
                        wspace=.10, hspace=.12)
    for ax, slope in zip(axes[0], slopes.values()):
        ax.text(.5, 1.055, rf"$\alpha={slope}$", transform=ax.transAxes, ha="center", fontsize=10)
    for ax in axes.flat:
        ax.set(xlim=(-.05, 3.08), xticks=[0, 1, 2, 3])
    axes[-1, 1].set_xlabel(time_label)
    return fig, axes


def save(fig, name):
    for ax in fig.axes:
        ax.tick_params(which="both", top=True, bottom=True, left=True, right=True, direction="in")
    # The number of rows varies among the three figures.
    dbfplot.savefig(fig, folder/name, strict=True, ignore=("figure.size",))
    plt.close(fig)


# A. A row follows the same ambient mass rank in units of Mdot_cf R_star/v_circ.
# The shock time comes from synchronized steps. The lines join saved temperatures.
fig, axes = time_panels(3, 5.2)
for j, (w, c) in enumerate(pairs):
    t = w["t"]
    cut = w["cooling"][0, 0]
    edges = w["parcel_edges"]/w["inflow"]
    mass = .5*(edges[1:]+edges[:-1])
    for ax, target in zip(axes[:, j], [.495, 1.995, 2.995]):
        i = np.argmin(abs(mass-target))
        T, T0 = w["parcel_T"][:, i]/cut, c["parcel_T"][:, i]/cut
        shock, acc = w["parcel_t_shock"][i], c["parcel_t_acc"][i]
        ax.axhline(1.5, color=".7", ls=":", lw=.8)
        ax.plot(t, T, color=colors[j], lw=1.5, label="Wind")
        ax.plot(t, T0, color=".22", ls="--", lw=1.1, label="Control")
        ax.plot(shock, np.interp(shock, t, T), "o", color=colors[j], mec="white", ms=5, label="Shock")
        ax.plot(acc, T0[np.isfinite(T0)][-1], "x", color=".22", ms=5, label="Accretion")
        ax.set(yscale="log", ylim=(.58, 450), yticks=[1, 10, 100])
        ax.yaxis.set_major_formatter("{x:g}")
        if j == 2:
            ax.text(1.05, .5, rf"$m_{{\rm a}}/M_0\simeq {target:.1f}$", rotation=-90,
                    transform=ax.transAxes, va="center", fontsize=9)
fig.supylabel(r"Temperature  $T/T_{\rm cut}$", x=.008, fontsize=11)
axes[0, 2].legend(loc="upper right", fontsize=8)
save(fig, "histories")

# B. Compare the same elapsed time since first shock passage. Late arrivals
# have no measured outcome at this age and contribute to neither histogram.
age = .75
bins = 10.**np.arange(-1.7, 1.41, .1)
centers = np.sqrt(bins[:-1]*bins[1:])
fig, (frac, support) = plt.subplots(2, 1, figsize=(6.5, 4.1), sharex=True, height_ratios=(2, 1))
fig.subplots_adjust(left=.113, right=.973, top=.968, bottom=.132, hspace=.1)
for j, (w, _) in enumerate(pairs):
    shock = w["parcel_t_shock"]
    chi = w["parcel_shock_chi"]  # finite only for hot upstream gas and positive shock speed
    first = w["parcel_t_cold"]
    stop = shock+age
    hot = np.isfinite(chi) & ~(first <= shock)
    eligible = hot & (stop <= w["t"][-1]) & ~(w["parcel_t_source"] <= stop) & ~(w["parcel_t_exit"] <= stop)
    cooled = eligible & (first <= stop)
    dm = np.diff(w["parcel_edges"])/w["inflow"]
    total = np.histogram(chi[eligible], bins, weights=dm[eligible])[0]
    yes = np.histogram(chi[cooled], bins, weights=dm[cooled])[0]
    np.testing.assert_allclose(total.sum(), dm[eligible].sum())
    fraction = np.divide(yes, total, out=np.full_like(total, np.nan), where=total > 0)
    slope = list(slopes.values())[j]
    frac.plot(centers, fraction, marker=["o", "s", "^"][j], ms=4, color=colors[j],
              label=rf"$\alpha={slope}$")
    support.stairs(total, bins, color=colors[j], fill=True, alpha=.25)
    support.stairs(total, bins, color=colors[j])
    print(f"alpha = {slope}, cooled {yes.sum():.2f} of {total.sum():.2f} M0")

for ax in (frac, support):
    ax.set_xscale("log")
    ax.axvline(1, ls=":", color=".35", lw=1)
frac.set(ylabel="Fraction cooled", ylim=(-.08, 1.1), xlim=(bins[0], bins[-1]))
frac.legend(loc="center right")
frac.text(.035, .16, r"$\Delta t=0.75\,R_\star/v_{\rm circ}$ after the shock",
          transform=frac.transAxes, fontsize=9)
support.set(ylabel=r"Mass per bin  $/M_0$", xlabel=r"At shock passage  $\chi_{\rm fs}=t_{\rm cool,post}\,V_{\rm fs}/R_{\rm fs}$")
support.set_xticks([.03, .1, .3, 1, 3, 10, 20])
support.xaxis.set_major_formatter("{x:g}")
save(fig, "efficiency")

# C. Match swept-up ambient gas by mass label. Accretion and first cooling are
# different events. A parcel can contribute to more than one of these curves.
fig, axes = time_panels(2, 4.3)
for j, (w, c) in enumerate(pairs):
    t = w["t"]
    now = t[:, None]
    dm = np.diff(w["parcel_edges"])/w["inflow"]
    shock = w["parcel_t_shock"]
    swept = (shock <= now) & ~(w["parcel_t_source"] <= now)
    first = w["parcel_t_cold"]
    new = swept & (first > shock) & (first <= now)
    returned = swept & (first < shock) & (w["parcel_t_post"] <= now)

    # Wind mass is measured directly from the tracer outside the starburst.
    T = w["q"][:, :, 2]/w["q"][:, :, 0]
    cold = (w["edges"][:, :-1] >= w["rsrc"]) & (T < 1.5*w["cooling"][0, 0])
    ejecta = (cold*w["U"][:, :, 3]).sum(axis=1)/w["inflow"]
    a, b = axes[:, j]
    a.plot(t, (new*dm).sum(axis=1), color=colors[0], label="First cooling")
    a.plot(t, (returned*dm).sum(axis=1), color=colors[1], ls="--", label="Cooled again")
    a.plot(t, ejecta, color=colors[2], ls="-.", label="Cold ejecta now")

    # Ask which matched parcels have cooled in only one run by time t.
    wind_cold, control_cold = first <= now, c["parcel_t_cold"] <= now
    wind_only = swept & wind_cold & ~control_cold
    control_only = swept & control_cold & ~wind_cold
    delayed = swept & (c["parcel_t_acc"] <= now) & (w["parcel_r"] >= w["rsrc"])
    b.plot(t, (wind_only*dm).sum(axis=1), color=colors[0], label="Cooled only with wind")
    b.plot(t, (control_only*dm).sum(axis=1), color=colors[1], ls="--", label="Cooled only in control")
    b.plot(t, (delayed*dm).sum(axis=1), color=colors[2], ls="-.", label="Accretion delayed")

axes[0, 0].set(ylabel=r"Cooled mass  $/M_0$", ylim=(-.09, 3.45))
axes[1, 0].set(ylabel=r"Matched mass  $/M_0$", ylim=(-.08, 2.85))
axes[0, 0].legend(loc="upper left", fontsize=7.7)
axes[1, 2].legend(loc="upper left", fontsize=7.7)
save(fig, "fates")
