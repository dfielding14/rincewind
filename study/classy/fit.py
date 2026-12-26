"""Fit the three Xu et al. (2026) hydrogen-column summaries by MCMC.

Example: python -m study.classy.fit --galaxies J1416+1223 --laws fb22 fb22-low
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from . import chains
from .steady import HERE, KEYS, LAWS, Wind, backend, cooling, load_hosts


class Likelihood:
    """Independent two-piece Gaussian residuals with optional sensitivity tests.

    Pass a function taking [draw, parameter] and returning [draw, observable],
    with a NaN row for solutions outside the model's physical support.
    """

    def __init__(self, host, predict, *, nh_systematic=0.0, rho=0.0, density=False):
        self.predict = predict
        self.ids = [0, 1, 2]
        measured = dict(host)
        if density:
            with (HERE / "data" / "summary" / "xu2023_density.csv").open() as f:
                row = next(row for row in csv.DictReader(f) if row["name"] == host["name"])
            if int(row["upper_limit"]):
                raise ValueError("A censored density requires a different likelihood")
            self.ids.append(4)
            for key in ("log_ne", "log_ne_lo", "log_ne_hi"):
                measured[key] = float(row[key])
        self.value, self.lo, self.hi = (
            np.array([measured[KEYS[i] + suffix] for i in self.ids])
            for suffix in ("", "_lo", "_hi")
        )
        self.lo[2] = np.hypot(self.lo[2], nh_systematic)
        self.hi[2] = np.hypot(self.hi[2], nh_systematic)
        if abs(rho) >= 1.0 or nh_systematic < 0.0:
            raise ValueError("Invalid uncertainty specification")
        self.rho = rho

    def relative_logp(self, prediction):
        d = prediction[:, self.ids] - self.value
        z = d / np.where(d < 0.0, self.lo, self.hi)
        rho = self.rho
        z[:, 1] = (z[:, 1] - rho * z[:, 0]) / np.sqrt(1.0 - rho * rho)
        result = -0.5 * np.sum(z * z, axis=1)
        return np.where(np.isfinite(result), result, -np.inf)

    def __call__(self, theta):
        return self.relative_logp(self.predict(theta))


def default_bounds(host):
    return np.array(
        [[-1.5, 1.5], [-3.0, 1.5], [1.0, min(6.5, host["log_mstar"] - 1.0)], [15.0, 200.0]]
    )


def run_one(task):
    opts, name, law = task
    tic = time.monotonic()
    host = load_hosts()[name]
    seed = int.from_bytes(hashlib.sha256(f"{name}/{law}/{opts.seed}".encode()).digest()[:4], "big")
    args = {
        k: getattr(opts, k)
        for k in (
            "extent",
            "resolution",
            "sizemax",
            "fillmax",
            "launch",
            "energy",
            "metal_weight",
            "u0",
        )
    }
    wind = Wind(host, law=law, blue_max=getattr(opts, "blue_max", 0.0), **args)
    bounds = default_bounds(host)
    bounds[1, 0] = opts.eta_lo
    bounds[2, 0] = opts.mass_lo
    bounds[2, 1] = min(opts.mass_hi, host["log_mstar"] - 1.0)
    if opts.sigma is not None:
        bounds = bounds[:-1]

    def complete(x):
        return x if opts.sigma is None else np.column_stack([x, np.full(len(x), opts.sigma)])

    likelihood = Likelihood(
        host,
        lambda x: wind.predict(complete(x)),
        nh_systematic=opts.systematic,
        rho=opts.rho,
        density=opts.density,
    )
    result = chains.run_replicates(
        likelihood,
        bounds,
        seed,
        nstep=opts.steps,
        ntrain=opts.train,
        replicas=opts.replicas,
        rounds=opts.rounds,
        components=opts.components,
    )
    coord = complete(result["chain"].reshape(-1, len(bounds)))
    rng = np.random.default_rng(seed + 1)
    pick = rng.choice(len(coord), min(opts.draws, len(coord)), replace=False)
    result.update(
        pick=pick,
        theta=coord[pick],
        predict=wind.predict(coord[pick]),
        settings=json.dumps(vars(opts), default=str),
        host=json.dumps(host),
        law=law,
        wind_params=wind.par,
        seed=seed,
        bounds=bounds,
    )
    best = coord[np.argmax(result["logp"])]
    result.update(best=best, best_prediction=wind.predict(best)[0])
    elapsed = time.monotonic() - tic
    dest = opts.out / (name + "_" + law + ".npz")
    np.savez_compressed(dest, **result)
    print(
        f"{name:12} {law:13} R {max(result['rhat']):.4f} "
        f"ESS {min(result['ess_bulk']):.0f}/{min(result['ess_tail']):.0f} "
        f"Qmin {-2*result['logp'].max():.2f} "
        f"ΔlogI {np.ptp(result['log_box']):.3f} "
        f"({result['calls']} draws in {elapsed:.1f} s)",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--galaxies", nargs="+", default=list(load_hosts()))
    p.add_argument("--laws", nargs="+", choices=LAWS, default=["fb22", "fb22-low", "fb22-net"])
    p.add_argument("--out", type=Path, default=Path("posterior"))
    p.add_argument("--launch", choices=["fixed", "local"], default="fixed")
    p.add_argument("--metal-weight", action="store_true")
    p.add_argument("--density", action="store_true")
    p.add_argument("--sigma", type=float, help="fix the effective LOS width in km/s")
    for key, val in dict(
        extent=10.0,
        blue_max=0.0,
        resolution=1.0,
        u0=30.0,
        sizemax=0.1,
        fillmax=0.1,
        energy=4.3e41,
        systematic=0.0,
        rho=0.0,
        eta_lo=-3.0,
        mass_lo=1.0,
        mass_hi=6.5,
        workers=1,
        steps=8192,
        train=4096,
        components=12,
        draws=2048,
        replicas=2,
        rounds=22,
        seed=7311,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=type(val), default=val)
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    backend()
    cooling()
    tasks = [(opts, name, law) for law in opts.laws for name in opts.galaxies]
    if opts.workers == 1:
        for task in tasks:
            run_one(task)
    else:
        # Compile and map the backend once before creating processes.
        with mp.get_context("fork").Pool(opts.workers) as pool:
            pool.map(run_one, tasks, chunksize=1)


if __name__ == "__main__":
    main()
