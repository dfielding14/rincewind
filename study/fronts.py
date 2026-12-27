"""Check forward-shock coverage against an independent compressed shell measurement."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rincewind.geometry import from_run
from rincewind.mesh import shell_bounds
from rincewind.radial import centers
from .resolution import _background


def shell_history(w):
    """Return the density proxy and masses of shell labels with and without a known jump."""
    x, t, q = w["edges"], w["t"], w["q"]
    rsrc, cut = float(w["rsrc"]), w["cooling"][0, 0]
    geometry = from_run(w)
    _, grid, initial = _background(x[0, 0], x[0, -1], float(w["vc"]), float(w["sonic"]),
                                   tuple(w["cooling"].ravel()), geometry)
    dm = np.diff(w["parcel_edges"])/float(w["inflow"])
    hit, radii = w["parcel_t_shock"], w["parcel_r"]
    proxy = np.full_like(t, np.nan)
    recorded, unknown = np.zeros((2, len(t)))
    for k, (time, face, state, r) in enumerate(zip(t, x, q, radii)):
        ref = np.interp(np.log(centers(face, geometry)), grid, initial)
        _, a, b, s = shell_bounds(state, ref, cut, np.searchsorted(face, rsrc), xp=np)
        if 0 < s < len(state):
            proxy[k] = face[s]
        inside = (r >= face[a]) & (r < face[b])
        recorded[k] = dm[inside & (hit <= time)].sum()
        unknown[k] = dm[inside & ~(hit <= time)].sum()
    return proxy, recorded, unknown


def draw(paths, output):
    fig, axes = plt.subplots(2, len(paths), squeeze=False, sharex="col", sharey="row",
                             figsize=(5*len(paths)+1, 6.6))
    mass_limit = 1.
    for col, path in enumerate(paths):
        top, bottom = axes[:, col]
        with np.load(path) as w:
            t, shock, contact = w["t"], w["shock_radius"], w["contact"]
            proxy, yes, missing = shell_history(w)
            title = rf'$S={float(w["sonic"]):g},\ \alpha={float(w["alpha"]):.3g},\ N={w["q"].shape[1]}$'
            contact[contact < float(w["rsrc"])] = np.nan
        top.set_title(title, loc="left", fontsize=12, pad=11)
        top.plot(t, proxy, color="#42556c", lw=1.8, label="Compression proxy")
        top.plot(t, contact, color="#b4503c", lw=1.4, ls="--", label="Wind contact")
        top.scatter(t, shock, s=7, color="#007a70", label="Detected shock", zorder=5)
        bottom.stackplot(t, yes, missing, colors=("#117c72", "#edaf63"),
                         labels=("Recorded passage", "No recorded passage"))
        for ax in (top, bottom):
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(True, axis="y", color="#e0e5e9", lw=.7)
            ax.set_axisbelow(True)
            ax.margins(x=0)
            ax.legend(frameon=False, loc="upper left", fontsize=9)
        mass_limit = max(mass_limit, 1.12*np.max(yes+missing))
        bottom.set_xlabel(r"Time  $[R_\star/v_{\rm circ}]$")
    axes[1, 0].set_ylim(0, mass_limit)
    axes[0, 0].set_ylabel(r"Radius  $[R_\star]$")
    axes[1, 0].set_ylabel(r"Ambient mass in cold shell  $[M_0]$")
    fig.tight_layout(pad=1.5)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.files, args.out)
