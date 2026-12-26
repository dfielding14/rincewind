"""Posterior predictive CLASSY figures. Requires dbfplot >= 0.18."""
import argparse
from pathlib import Path
import csv

import dbfplot
from matplotlib import pyplot as plt
import numpy as np
from .flux_data import load_spectrum
from .steady import HERE, Wind, load_hosts
from .profiles import derived

LAWS = ("fb22", "fb22-low", "fb22-net")
STYLES = ("-", "--", ":")
MARKERS = ("o", "s", "^")
TAGS = ("Gross, area 2", "Gross, area 1/3", "Net, area 2")


def band(ax, x, y, colour, style, tag):
    lower, mid, upper = np.quantile(y, [0.16, 0.5, 0.84], axis=0)
    ax.plot(x, mid, ls=style, color=colour, label=tag)
    ax.fill_between(x, lower, upper, color=colour, alpha=0.18, linewidth=0.0)


def profiles(out, directory, name="J1416+1223", count=250):
    dbfplot.use()
    colors = dbfplot.colors("dark2", 3)
    fig = plt.figure(layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0])
    ax = fig.add_subplot(gs[0, :])
    hit = fig.add_subplot(gs[1, 0])
    den = fig.add_subplot(gs[1, 1], sharey=hit)
    host = load_hosts()[name]
    values = np.arange(0.0, 1820.0, 10.0)
    for i, law in enumerate(LAWS):
        d = np.load(directory / (name + "_" + law + ".npz"))
        wind = Wind(host, law)
        pred = d["predict"]
        y = []
        for theta in d["theta"][:count]:
            y.append(derived(wind, theta, values)["profile"] / 1.0e17)
        band(ax, values, y, colors[i], STYLES[i], TAGS[i])
        for a, data in ((hit, -100.0 * np.expm1(-pred[:, 3])), (den, pred[:, 4])):
            lower, mid, upper = np.quantile(data, [0.16, 0.5, 0.84])
            a.errorbar(
                mid,
                2 - i,
                xerr=np.array([[mid - lower], [upper - mid]]),
                fmt=MARKERS[i],
                color=colors[i],
                capsize=2.0,
            )
    ax.set(
        xlim=(0.0, 1800.0),
        ylim=(0.0, None),
        xlabel=r"Blueshift speed [km s$^{-1}$]",
        ylabel=r"$dN_{\rm H}/du$" + "\n" + r"[$10^{17}$ cm$^{-2}$ s km$^{-1}$]",
    )
    x = host["vpeak"]
    ax.axvspan(
        x - host["vpeak_lo"], x + host["vpeak_hi"], color="k", alpha=0.1, label="Observed peak"
    )
    ax.legend(loc="upper right", ncol=2)
    dbfplot.context(ax, name, loc="upper left")
    hit.set(
        yticks=range(3),
        yticklabels=TAGS[::-1],
        ylim=(-0.5, 2.5),
        xlim=(0.0, 100.0),
        xlabel="Cloud covering fraction [%]",
        ylabel="Exchange law",
    )
    den.set(xlim=(1.4, 2.38), xlabel=r"Effective $\log_{10}(n_e/\mathrm{cm}^{-3})$")
    den.tick_params(labelleft=False)
    with (HERE / "data/spectra/bounds.csv").open() as f:
        b = next(
            row for row in csv.DictReader(f) if row["target"] == name and row["line"] == "SiII1193"
        )
    with (HERE / "data/summary/xu2023_density.csv").open() as f:
        d = next(row for row in csv.DictReader(f) if row["name"] == name)
    hit.axvspan(100.0 * float(b["depth95_simultaneous"]), 100.0, color="k", alpha=0.1)
    n = float(d["log_ne"])
    den.axvspan(n - float(d["log_ne_lo"]), n + float(d["log_ne_hi"]), color="k", alpha=0.1)
    dbfplot.savefig(fig, out / "column_profiles", profile="paper", strict=True)
    plt.close(fig)


def cos(out, directory, count=256):
    from .flux import RelativeFlux
    import json

    dbfplot.use()
    colors = dbfplot.colors("dark2", 3)
    names = ("J1144+4012", "J1416+1223")
    models = (
        ("fb22-low", "fixed", "Gross (1/3), α = 1"),
        ("fb22-low", "free", "Gross (1/3), free α"),
        ("fb22-net", "fixed", "Net (2), α = 1"),
    )
    fig, axes = dbfplot.subplots(
        2,
        2,
        sharey=True,
        sharex="col",
        gridspec_kw={"width_ratios": [1, 1.65]},
        layout="constrained",
    )
    for i, name in enumerate(names):
        d = load_spectrum(name + "_red")
        v, li = d["v"], d["line"]
        x1 = np.arange(v[li == 1193].min(), v[li == 1193].max() + 1.0, 10.0)
        x2 = np.arange(v[li == 1526].min(), v[li == 1526].max() + 1.0, 20.0)
        x = np.r_[x1, x2]
        line = np.r_[np.full(len(x1), 1193), np.full(len(x2), 1526)]
        for j, (law, mode, tag) in enumerate(models):
            z = np.load(directory / f"{name}_{law}_{mode}.npz")
            opts = json.loads(z["settings"].item())
            w = Wind(load_hosts()[name], law=law)
            model = RelativeFlux(
                w,
                x,
                line,
                sigma_inst=d["lsf_sigma"].item(),
                b=opts["b"],
                grouping=0.06,
                dv=6.0,
                blends=True,
            )
            predictions = model.predict(z["theta"][:count])
            predictions = predictions[np.isfinite(predictions).all(axis=1)]
            for k, label in enumerate((1193, 1526)):
                use = line == label
                band(axes[i, k], x[use], predictions[:, use], colors[j], STYLES[j], tag)
        for k, label in enumerate((1193, 1526)):
            use = li == label
            ax = axes[i, k]
            ax.errorbar(
                v[use],
                d["flux"][use],
                yerr=d["err"][use],
                color="k",
                elinewidth=0.75,
                fmt=".",
                label="COS",
                zorder=4,
            )
            dbfplot.context(ax, f"{name}   Si II {label}", loc="upper left")
        axes[i, 0].set_ylabel("Relative flux")
    for ax in axes[-1]:
        ax.set_xlabel(r"Velocity [km s$^{-1}$]")
    axes[0, 0].set(ylim=(-0.25, 2.1), xlim=(-500.0, -140.0))
    axes[0, 1].set_xlim(-1620.0, -90.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4)
    dbfplot.savefig(fig, out / "cos_flux", profile="paper", strict=True)
    plt.close(fig)


def sample(out, table):
    dbfplot.use()
    colors = dbfplot.colors("dark2", 3)
    hosts = load_hosts()
    with table.open() as f:
        rows = list(csv.DictReader(f))
    with (HERE / "data/summary/xu2023_density.csv").open() as f:
        den = {r["name"]: r for r in csv.DictReader(f) if int(r["upper_limit"]) == 0}
    fig, axes = dbfplot.subplots(1, 2, layout="constrained")
    for ax, key, dataset in zip(axes, ("log_nh", "log_ne"), (hosts, den)):
        for j, law in enumerate(LAWS):
            entries = [
                r
                for r in rows
                if r["sample"] == "CLASSY" and r["law"] == law and r["name"] in dataset
            ]
            x = np.array([float(dataset[r["name"]][key]) for r in entries])
            xerr = [
                [float(dataset[r["name"]][key + suffix]) for r in entries]
                for suffix in ("_lo", "_hi")
            ]
            lo, med, hi = np.array(
                [[float(r[key + suffix]) for r in entries] for suffix in ("_p16", "_med", "_p84")]
            )
            ax.errorbar(
                x,
                med,
                xerr=xerr,
                yerr=[med - lo, hi - med],
                elinewidth=0.65,
                alpha=0.85,
                label=TAGS[j],
                marker=MARKERS[j],
                color=colors[j],
                ls="none",
            )
        lim = ax.get_xlim()
        ax.plot(lim, lim, color="k", ls="--", lw=0.8, zorder=0)
        ax.set_xlim(*lim)
    axes[0].set(
        xlabel=r"Observed $\log_{10}(N_{\rm H}/\mathrm{cm}^{-2})$",
        ylabel=r"Fitted $\log_{10}(N_{\rm H}/\mathrm{cm}^{-2})$",
    )
    axes[1].set(
        xlabel=r"Observed $\log_{10}(n_e/\mathrm{cm}^{-3})$",
        ylabel=r"Predicted $\log_{10}(n_e/\mathrm{cm}^{-3})$",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    dbfplot.savefig(fig, out / "classy_comparison", profile="paper", strict=True)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--column", type=Path, help="Directory of H fit chains")
    cli.add_argument("--cos", type=Path, help="Directory of COS flux fit chains")
    cli.add_argument("--table", type=Path, help="CSV from analyze")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.column:
        profiles(args.out, args.column)
    if args.cos:
        cos(args.out, args.cos)
    if args.table:
        sample(args.out, args.table)
