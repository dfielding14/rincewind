"""Compact posterior, convergence and predictive checks for saved MCMC runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaincc

from . import chains
from .steady import HERE, KEYS, Wind


def read(path):
    with path.open() as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def quantiles(row, key, values):
    for tag, x in zip(("p16", "med", "p84"), np.nanquantile(values, [0.16, 0.5, 0.84])):
        row[key + "_" + tag] = float(x)


def summarize(file, check=False):
    with np.load(file) as z:
        z = dict(z)
    host = json.loads(z["host"].item())
    settings = json.loads(z["settings"].item())
    name = host["name"]
    law = z["law"].item()
    fluxfit = "chi" in z
    th = z["theta"]
    cols = z["aux"] if fluxfit else z["predict"]
    params = z["chain"].reshape((-1, z["chain"].shape[-1]))
    mode = ("fixed" if params.shape[1] == 5 else "free") if fluxfit else "column"
    row = dict(
        name=name,
        sample=host["sample"],
        law=law,
        fit=mode,
        source=file.parent.name,
        seed=int(z["seed"]),
        calls=int(z["calls"]),
        steps=z["chain"].shape[1],
        chains=len(z["chain"]),
        pilot_size=settings["train"],
    )
    # Include log density. All chains have a frozen independent MH proposal.
    mix = chains.diagnostics(z["logp"][..., None])
    row.update(
        rhat=max(z["rhat"].max(), mix["rhat"][0]),
        ess_bulk=min(z["ess_bulk"].min(), mix["ess_bulk"][0]),
        ess_tail=min(z["ess_tail"].min(), mix["ess_tail"][0]),
        accept=z["acceptance"].mean(),
        max_reject=z["max_reject"].max(),
        log_mass_range=np.ptp(z["log_box"]),
        physical_prior_fraction=len(z["valid_box"]) / (settings["train"] * len(z["pilot_sizes"])),
    )
    row["mix_ok"] = int(row["rhat"] <= 1.01 and row["ess_bulk"] >= 400 and row["ess_tail"] >= 400)
    if fluxfit:
        n = int(z["use"].sum())
        chi = z["chi"]
    else:
        n = 3 + int(settings["density"])
        chi = -2 * z["logp"].ravel()
    # Squared standardized two-piece normal residuals for the replicate
    # follow chi-square(d). The same is true for a Mahalanobis discrepancy
    # when drawing replicate fluxes from the marginal continuum likelihood.
    row.update(n=n, qmin=chi.min(), qmed=np.median(chi), ppc=gammaincc(n / 2.0, chi / 2.0).mean())
    if mode == "fixed":
        params = np.insert(params, 4, 0.0, axis=1)
    if settings.get("actual_mass", False):
        params[:, 2] -= 3.0 * params[:, 4]
    if len(params[0]) == 3:
        params = np.column_stack((params, np.full(len(params), settings["sigma"])))
    names = ["log_eta_hot", "log_eta_cool", "log_mref", "sigma", "log_scale", "log_fSi"]
    for k, x in zip(names, params.T):
        quantiles(row, k, x)
    if fluxfit:
        quantiles(row, "log_m0", params[:, 2] + 3.0 * params[:, 4])
        row["log_scale_95"] = np.quantile(params[:, 4], 0.95)
    else:
        for k, x in zip(names, z["valid_box"].T):
            quantiles(row, "prior_" + k, x)
    for k, x in zip(KEYS, cols.T):
        quantiles(row, k, x)
    for i, k in enumerate(KEYS[:3]):
        d = cols[:, i] - host[k]
        quantiles(row, k + "_resid", d / np.where(d > 0.0, host[k + "_hi"], host[k + "_lo"]))
    den = read(HERE / "data" / "summary" / "xu2023_density.csv").get(name)
    if den:
        row["ne_limit"] = int(den["upper_limit"])
        row["ne_observed"] = float(den["log_ne"])
        d = cols[:, 4] - row["ne_observed"]
        row["ne_resid_dex"] = np.nanmedian(d)
        if not row["ne_limit"]:
            row["ne_below"] = np.mean(d < -float(den["log_ne_lo"]))
            row["ne_above"] = np.mean(d > float(den["log_ne_hi"]))
    quantiles(row, "covering", -np.expm1(-cols[:, 3]))
    quantiles(row, "growth_factor", cols[:, 7] / 10 ** th[:, 1])
    if name in ("J1144+4012", "J1416+1223"):
        with (HERE / "data" / "spectra" / "bounds.csv").open() as f:
            hit = next(
                d for d in csv.DictReader(f) if d["target"] == name and d["line"] == "SiII1193"
            )
        depth = float(hit["depth95_simultaneous"])
        row["depth_min"] = depth
        for b, allowance in (("", 0.0), ("_other", 0.1)):
            amax = cols[:, 3] / (-np.log1p(allowance - depth))
            row["covering_fail" + b] = np.mean(amax < 1.0)
            row["covering_fail_disk" + b] = np.mean(2.0 * amax < 1.0)
            quantiles(row, "alpha_max" + b, amax)
    row["fraction_size_edge"] = np.nanmean(cols[:, 12] > 0.95 * settings.get("sizemax", 0.1))
    row["fraction_fill_edge"] = np.nanmean(cols[:, 11] > 0.95 * settings.get("fillmax", 0.1))
    if check and not fluxfit:
        args = {
            k: settings[k]
            for k in (
                "extent",
                "sizemax",
                "fillmax",
                "launch",
                "energy",
                "u0",
                "metal_weight",
                "blue_max",
            )
            if k in settings
        }
        wind = Wind(host, law=law, resolution=2 * settings["resolution"], **args)
        fine = wind.predict(th)
        valid = np.isfinite(fine).all(axis=1)
        row["refine_invalid"] = 1.0 - valid.mean()
        if valid.any():
            err = np.array([min(host[k + "_lo"], host[k + "_hi"]) for k in KEYS[:3]])
            diff = np.max(abs(fine[valid, :3] - cols[valid, :3]) / err, axis=1)
            row.update(refine_p99=np.quantile(diff, 0.99), refine_max=np.max(diff))
    return row


def write(rows, path):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    import multiprocessing as mp
    from functools import partial
    from .steady import backend

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    opts = p.parse_args()
    if opts.check:
        backend()
    # The last directory has priority when two files have the same stem.
    files = {path.stem: path for d in opts.directories for path in sorted(d.glob("*.npz"))}
    with mp.get_context("fork").Pool(opts.workers) as pool:
        rows = pool.map(partial(summarize, check=opts.check), list(files.values()), chunksize=1)
    write(rows, opts.out)
    for law in sorted({r["law"] for r in rows}):
        chosen = [r for r in rows if r["law"] == law and r["sample"] == "CLASSY"]
        print(
            law,
            "mixing",
            sum(r["mix_ok"] for r in chosen),
            "of",
            len(chosen),
            "ppc>0.05",
            sum(r["ppc"] > 0.05 for r in chosen),
        )


if __name__ == "__main__":
    main()
