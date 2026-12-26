"""Compare COS fits after moving the same prior limits between mass coordinates."""
import argparse
import csv
from pathlib import Path

import dbfplot
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open() as f:
        return {(x["name"], x["law"]): x for x in csv.DictReader(f) if x["fit"] == "free"}


def draw(directory, out):
    dbfplot.use()
    colors = dbfplot.colors("dark2", 2)
    fig, axes = dbfplot.subplots(2, 2, sharex="col", sharey=True, layout="constrained")
    hosts = ("J1144+4012", "J1416+1223")
    laws = ("fb22", "fb22-low", "fb22-net")
    labels = ("Gross (2)", "Gross (1/3)", "Net (2)")
    ranges = [[], []]
    for i, files in enumerate((("cos.csv", "wings.csv"), ("physical.csv", "test.csv"))):
        marker = ("o", "s")[i]
        label = ("Prior on reference mass", "Prior on physical mass")[i]
        for col, key in enumerate(("log_m0", "H1193_ratio")):
            table = read(directory / files[col])
            for r, name in enumerate(hosts):
                for j, law in enumerate(laws):
                    y = 2 - j + (0.14 if i == 0 else -0.14)
                    row = table[(name, law)]
                    x = np.array([float(row[f"{key}_{q}"]) for q in ("p16", "med", "p84")])
                    if col == 1:
                        x = np.log10(x)
                    lo, mid, hi = x
                    ranges[col].extend([lo, hi])
                    axes[r, col].errorbar(
                        mid,
                        y,
                        xerr=[[mid - lo], [hi - mid]],
                        color=colors[i],
                        fmt=marker,
                        capsize=2.5,
                        label=label if j == 0 else None,
                    )
    for r, name in enumerate(hosts):
        ax = axes[r, 0]
        ax.set(ylim=(-0.55, 2.55), ylabel=name, yticks=[2, 1, 0], yticklabels=labels)
        for col in (0, 1):
            lo, hi = np.min(ranges[col]), np.max(ranges[col])
            delta = 0.08 * (hi - lo)
            axes[r, col].set_xlim(lo - delta, hi + delta)
        ax = axes[r, 1]
        ax.axvspan(0, ax.get_xlim()[1], color="k", alpha=0.05, zorder=-1)
        ax.axvline(0, ls=":", color="k", label="Published blue column")
    axes[1, 0].set_xlabel(r"Launch mass $\log_{10}(m_0/M_\odot)$")
    axes[1, 1].set_xlabel(r"$\log_{10}(N_{\rm H,wing}/N_{\rm H,obs})$")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    dbfplot.savefig(fig, out / "cloud_priors", profile="paper", strict=True)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    opts.out.mkdir(exist_ok=True, parents=True)
    draw(opts.tables, opts.out)
