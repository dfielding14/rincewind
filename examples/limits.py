"""Measure adiabatic expansion and switch conduction on in a radiating wind."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rincewind.radial import centers
from rincewind.wind import simulate

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

if dbfplot:
    dbfplot.use(font="fira-sans")
fig, (expansion, heat) = plt.subplots(1, 2, layout="constrained")
for ax in (expansion, heat):
    ax.tick_params(which="both", direction="in", top=True, right=True)

# A point source of constant power gives R proportional to t^(3/5).
wind = simulate(n=96, cooling=None, end=1., frames=200)
t, R = wind["t"], wind["contact"]
# Wait until the contact has cleared five source radii. Normalize the guide once.
i = np.flatnonzero(R > 5*wind["rsrc"])[0]
reference = R[i]*(t/t[i])**(3/5)
slope = np.polyfit(np.log(t[i:]), np.log(R[i:]), 1)[0]
error = np.max(abs(R[i:]/reference[i:]-1))
print(f"Contact from t={t[i]:g} to {t[-1]:g}: slope {slope:.4f}, maximum deviation {error:.2%}")
assert abs(slope-3/5) < .01

expansion.axvspan(.008, t[i], color="0.94", lw=0)
expansion.loglog(t, reference, "--", color="0.3", label=r"$t^{3/5}$ reference")
expansion.loglog(t, R, "o", markevery=.07, mfc="white", ms=4, label="Wind contact")
expansion.set(xlim=(.008, 1.2), ylim=(.035, 1.1), xlabel="Time $t$", ylabel=r"Contact radius $R_{\rm cd}$")
expansion.set_yticks([.04, .1, .2, .4, 1])
expansion.yaxis.set_major_formatter("{x:g}")
expansion.legend(loc="upper left", title="Adiabatic wind", frameon=False)
expansion.text(.95, .07, f"Slope {slope:.3f}\n" + r"$R_{\rm cd}>5R_\star$",
               transform=expansion.transAxes, ha="right")

# Use the same stationary cells and cooling law in both runs.
for kappa, style, label in [(0., "-", r"$\kappa=0$"), (.01, "--", r"$\kappa=0.01$")]:
    wind = simulate(n=128, fixed=True, rout=.45, end=.1, frames=100, conductivity=kappa)
    r = centers(wind["edges"][-1])
    rho, _, P, _ = wind["q"][-1].T
    T = P/rho
    heat.plot(r, T, style, label=label)
    print(f"kappa={kappa:g}: peak T={T.max():.2f}, contact at r={wind['contact'][-1]:.4f}")

heat.set(xlim=(0, .25), ylim=(0, 42), xlabel=r"Radius $r$ at $t=0.1$", ylabel="Temperature $T$")
heat.legend(loc="upper right", title="Radiative wind", frameon=False)

Path("output").mkdir(exist_ok=True)
if dbfplot:
    dbfplot.savefig(fig, "output/limits.png", strict=True)
else:
    fig.savefig("output/limits.png", dpi=240)
plt.close(fig)
