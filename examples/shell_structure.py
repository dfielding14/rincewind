"""Schematic for the moving mesh chapter. Distances and temperatures are illustrative."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import dbfplot
except ModuleNotFoundError:
    dbfplot = None

if dbfplot:
    dbfplot.use()
fig, ax = plt.subplots(figsize=(7.2, 3.1))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 100), ylim=(0, 44))
ax.set_axis_off()

# The wind tracer changes inside the cold band in this example.
reverse, inner, contact, outer, shock = 18, 46, 54, 63, 84
regions = [(3, reverse, "Free wind", "C1"), (reverse, inner, "Shocked wind", "C1"),
           (inner, outer, "Cold shell", "C2"), (outer, shock, "Cooling layer", "C0"),
           (shock, 97, "Ambient\ngas", "C0")]
for left, right, name, color in regions:
    ax.fill_between([left, right], 13, 37, color=color, alpha=.10, lw=0)
    ax.text((left+right)/2, 34.2, name, ha="center", va="center", fontsize=9)

# Sketch T(r) with sharp jumps at the two shocks and continuous thermal fronts.
radius = [3, 10, reverse, reverse, 30, 39, 42, 44, inner, outer, 64, 66, 70, 77, shock, shock, 97]
temperature = [23, 21, 20, 30, 30, 29.5, 29, 27, 18, 18, 20, 22, 24, 26, 27, 21, 21]
ax.plot(radius, temperature, color=".12", lw=1.6)
ax.text(25, 27.5, "Temperature", va="top", fontsize=9)
for x, name in [(reverse, "Reverse shock"), (contact, r"Contact  $X_{\rm w}=1/2$"),
                (shock, "Forward shock")]:
    ax.plot([x, x], [13, 31 if x == contact else 38], ls=":" if x == contact else "--", color=".32", lw=.8)
    if x == contact:
        ax.plot([x, x], [36.5, 38], ":", color=".32", lw=.8)
    ax.text(x, 39, name, ha="center", va="bottom", fontsize=9)

# Two independently moving mesh faces concentrate cells at opposite edges.
faces = np.r_[3:39:4, 39, 41, 43, 44.5, 45.25, inner, 46.75, 48, 50, 54, 58, 61,
              62.25, outer, 63.75, 64.5, 65.5, 67, 69, 71.5, 74.5, 77.5, 81, shock, 88, 92, 97]
ax.hlines([13, 15.5], 3, 97, color=".3", lw=.6)
ax.vlines(faces, 13, 15.5, color=".3", lw=.65)
ax.text(3, 10.5, "Mesh faces", va="top", fontsize=8)
for edge, x, label, color in [(inner, 34, r"Field length  $\lambda_{\rm F}$", "C1"),
                               (outer, 74, r"Cooling length  $\ell_{\rm cool}$", "C0")]:
    ax.vlines(edge, 13, 18, color=color, lw=1.6)
    ax.annotate(label, xy=(edge, 12.6), xytext=(x, 8), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color=color, lw=1.1))
ax.annotate("", xy=(97, 3.5), xytext=(3, 3.5), arrowprops=dict(arrowstyle="->", color=".25"))
ax.text(50, 3.5, " Increasing radius ", backgroundcolor="white", va="center", ha="center", fontsize=9)

Path("output").mkdir(exist_ok=True)
if dbfplot:
    # A single radial cut needs a wide canvas and has no numerical axes.
    dbfplot.savefig(fig, "output/shell-structure.png", strict=True, ignore=("figure.size",))
else:
    fig.savefig("output/shell-structure.png", dpi=240)
plt.close(fig)
