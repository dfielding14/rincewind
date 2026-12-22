"""Plot matched CPU scaling windows from one Rusty job."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from .cpu_scale import CORES, report


def draw(log, output):
    with log.open() as stream:
        raw = [json.loads(line) for line in stream if line.endswith("\n")]
    rows = [x for x in report(raw) if x["matched"]]
    if not rows:
        raise ValueError("No matched timings in the log")
    concurrent = {x["n"] for x in rows if x["workers"] > 1}
    colors = {4096: "#077567", 16384: "#3061ab", 65536: "#c45525"}
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), sharey="row")
    fig.subplots_adjust(top=.795, bottom=.155, left=.095, right=.96, wspace=.10, hspace=.45)
    for col, kind in enumerate(("launch", "patch")):
        for k, metric in enumerate(("speedup", "throughput_ratio")):
            ax = axes[k, col]
            for n, color in colors.items():
                data = {x["cores"]: x[metric] for x in rows if x["kind"] == kind and x["n"] == n
                        and (x["workers"] == 1 if k == 0 else
                             n in concurrent and x["cores"]*x["workers"] == 16)}
                if not data:
                    continue
                ax.plot(range(len(CORES)), [data.get(c) for c in CORES], color=color, lw=2.1,
                        marker="o", ms=6, label=f"{n:,} cells")
            ax.set_xticks(range(len(CORES)), [str(c) if k == 0 else f"{16//c} × {c}" for c in CORES])
            ax.axhline(1., lw=1., ls="--", color="#52677a", zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(colors="#35495b")
            ax.grid(True, axis="y", lw=.7, color="#d8dee5")
            ax.set_xlim(-.28, len(CORES)-.72)
            ax.set_xlabel("Cores assigned to one wind" if k == 0 else "Workers × cores per worker",
                          labelpad=5)
    axes[0, 0].set_ylim(0, max(1.4, 1.10*max(x["speedup"] for x in rows if x["workers"] == 1)))
    axes[1, 0].set_ylim(0, max(16, 1.10*max(x["throughput_ratio"] for x in rows)))
    axes[0, 0].set_title("Wind launch   /   Full solver", loc="left", pad=11, weight="bold")
    axes[0, 1].set_title("Shell profile   /   Synthetic fine steps", loc="left", pad=11, weight="bold")
    axes[0, 0].set_ylabel("Single-wind speedup (×)", labelpad=9)
    axes[1, 0].set_ylabel("Total throughput (×)", labelpad=9)
    fig.text(.095, .94, "Rincewind CPU scaling", fontsize=19, weight="bold", color="#172f45")
    fig.text(.095, .895, "All ratios use one wind on one core as the reference at each resolution. Higher is faster.",
             color="#435a6f", fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.966, .983),
               ncol=3, frameon=False, fontsize=10, columnspacing=1.4)
    fig.text(.095, .054, "Bottom panels use all 16 cores. Shell tests use resampled profiles from the 1,024-cell pilot.",
             color="#435a6f", fontsize=10)
    version = next(r["records"][0]["jax"] for r in raw if r.get("records"))
    fig.text(.095, .026, f'Job {raw[0]["job"]}  •  {raw[0]["host"]}  •  FP64  •  JAX {version}  •  Compilation excluded',
             color="#435a6f", fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.log, args.out)
