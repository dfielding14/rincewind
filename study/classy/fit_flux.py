"""MCMC on CLASSY/COS Si II fluxes. Do not multiply by the Xu likelihood."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from . import chains
from .flux_data import load_spectrum
from .steady import HERE, LAWS, Wind, load_hosts
from .fit import default_bounds
from .flux import Flux, RelativeFlux, backend


class FluxLikelihood:
    """Integrate over a Gaussian prior on fractional continuum errors.

    If y=T*(1+c)+noise and c ~ N(0,K), the likelihood covariance is
    diag(s^2)+diag(T) K diag(T). Retain its parameter-dependent determinant.
    """

    def __init__(self, spectrum, data, alpha=None, use=None, actual_mass=False):
        self.spectrum, self.alpha = spectrum, alpha
        if use is None:
            use = np.arange(len(data["flux"]))
        self.actual_mass = actual_mass
        self.use = use
        self.y = data["flux"][use]
        self.K = data["cont_cov"][use, :][:, use]
        self.D = np.diag(data["err"][use] ** 2)

    def complete(self, x):
        theta = x if self.alpha is None else np.insert(x, 4, np.log10(self.alpha), axis=1)
        if self.actual_mass:
            theta = theta.copy()
            theta[:, 2] -= 3.0 * theta[:, 4]  # log reference mass
        return theta

    def chi_det(self, flux):
        pred = flux[:, self.use]
        cov = self.D + self.K * pred[..., None] * pred[:, None, :]
        root = np.linalg.cholesky(cov)
        z = np.linalg.solve(root, (pred - self.y)[..., None])[..., 0]
        ld = 2.0 * np.log(root.diagonal(axis1=1, axis2=2)).sum(axis=1)
        return np.sum(z * z, axis=1), ld

    def __call__(self, x):
        pred = self.spectrum.predict(self.complete(x))
        val = np.full(len(x), -np.inf)
        ids = np.flatnonzero(np.isfinite(pred).all(axis=1))
        for start in range(0, len(ids), 1024):
            box = ids[start : start + 1024]
            chi, ld = self.chi_det(pred[box])
            val[box] = -0.5 * (chi + ld)
        return val


def run_one(task):
    opts, name, law, mode = task
    tic = time.monotonic()
    host = load_hosts()[name]
    wind = Wind(host, law=law, extent=opts.extent, resolution=opts.resolution)
    data = load_spectrum(name + opts.suffix)
    lsf = min(opts.max_lsf, data["lsf_sigma"].item())
    cls = RelativeFlux if opts.suffix == "_red" else Flux
    spectrum = cls(
        wind,
        data["v"],
        data["line"],
        b=opts.b,
        dv=opts.dv,
        sigma_inst=lsf,
        grouping=opts.grouping,
        blends=opts.suffix == "_red",
    )
    seed = int.from_bytes(
        hashlib.sha256(f"{name}/{law}/{mode}/{opts.seed}".encode()).digest()[:4], "big"
    )
    bounds = np.vstack([default_bounds(host), [[opts.log_scale_lo, 0.0], [-3.0, 0.0]]])
    bounds[2, 1] = min(opts.mass_hi, host["log_mstar"] - 1.0)
    if mode == "fixed":
        bounds = np.delete(bounds, 4, axis=0)
    use = (data["line"] != opts.hold) & (-data["v"] >= opts.cut)
    model = FluxLikelihood(
        spectrum,
        data,
        alpha=1.0 if mode == "fixed" else None,
        use=use,
        actual_mass=opts.actual_mass,
    )
    result = chains.run_replicates(
        model,
        bounds,
        seed,
        nstep=opts.steps,
        ntrain=opts.train,
        replicas=opts.replicas,
        rounds=opts.rounds,
        components=opts.components,
    )
    coord = model.complete(result["chain"].reshape(-1, len(bounds)))
    rng = np.random.default_rng(seed + 1)
    pick = rng.choice(len(coord), min(opts.draws, len(coord)), replace=False)
    theta = coord[pick]
    pred = spectrum.predict(theta)
    chi, _ = model.chi_det(pred)
    intrinsic = theta[:, :4].copy()
    intrinsic[:, 3] = np.hypot(intrinsic[:, 3], opts.b / np.sqrt(2.0))
    # Physical size was tested for each draw in the transmission kernel.
    dynamic = Wind(
        host,
        law=law,
        extent=opts.extent,
        resolution=opts.resolution,
        sizemax=0.1 * 10.0 ** (-opts.log_scale_lo),
    )
    aux = dynamic.predict(intrinsic)
    aux[:, 3] /= 10.0 ** theta[:, 4]
    aux[:, 12] *= 10.0 ** theta[:, 4]
    best = coord[np.argmax(result["logp"])]
    result.update(
        pick=pick,
        theta=theta,
        predict=pred,
        chi=chi,
        aux=aux,
        best=best,
        use=use,
        settings=json.dumps(vars(opts), default=str),
        host=json.dumps(host),
        law=law,
        wind_params=wind.par,
        seed=seed,
        bounds=bounds,
        best_prediction=spectrum.predict(best)[0],
    )
    elapsed = time.monotonic() - tic
    dest = opts.out / (name + "_" + law + "_" + mode + ".npz")
    np.savez_compressed(dest, **result)
    print(
        f"{dest.stem} R {max(result['rhat']):.4f} "
        f"ESS {min(result['ess_bulk']):.0f}/{min(result['ess_tail']):.0f} "
        f"Qmed {np.median(chi):.1f} ΔlogI {np.ptp(result['log_box']):.3f} "
        f"({result['calls']} draws in {elapsed:.1f} s)",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--galaxies", nargs="+", default=["J1144+4012", "J1416+1223"])
    p.add_argument(
        "--laws",
        nargs="+",
        choices=["fb22", "fb22-low", "fb22-net"],
        default=["fb22", "fb22-low", "fb22-net"],
    )
    p.add_argument("--out", type=Path, default=Path("fluxfit"))
    p.add_argument("--modes", nargs="+", choices=["fixed", "free"], default=["fixed", "free"])
    p.add_argument(
        "--actual-mass",
        action="store_true",
        help="Apply the mass prior to the physical launch mass instead of the reference mass",
    )
    for key, val in dict(
        extent=10.0,
        resolution=1.0,
        b=20.0,
        dv=6.0,
        mass_hi=6.5,
        cut=0.0,
        hold=0,
        grouping=0.06,
        max_lsf=100.0,
        log_scale_lo=-3.0,
        suffix="_red",
        workers=1,
        steps=8192,
        train=4096,
        components=12,
        draws=2048,
        replicas=3,
        rounds=22,
        seed=87126,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=type(val), default=val)
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    backend()
    tasks = [
        (opts, name, law, mode)
        for mode in opts.modes
        for law in opts.laws
        for name in opts.galaxies
    ]
    if opts.workers == 1:
        for task in tasks:
            run_one(task)
    else:
        with mp.get_context("fork").Pool(opts.workers) as pool:
            pool.map(run_one, tasks, chunksize=1)


if __name__ == "__main__":
    main()
