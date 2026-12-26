"""Predictive checks of coherent troughs, held-out Si II* and high-velocity gas."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from .analyze import quantiles, write
from .flux_data import load_spectrum
from .steady import HERE, Wind
from .flux import Flux, backend


def trough(row, key, data, pred, mask):
    """Gaussian continuum prior is shared across the bins of each trough."""
    if not mask.any():
        return
    y = data["flux"][mask]
    err = data["err"][mask]
    k = data["cont_cov"][mask, :][:, mask]
    t = pred[:, mask]
    valid = np.isfinite(t).all(axis=1)
    t = t[valid]
    row[key + "_obs"] = np.mean(y)
    row[key + "_err"] = np.sqrt(np.sum(err**2)) / len(y)
    std = np.sqrt(np.sum((t @ k) * t, axis=1) + np.sum(err**2)) / len(y)
    z = (np.mean(y) - t.mean(axis=1)) / std
    row[key + "_p_below"] = np.mean(ndtr(z))
    row[key + "_p_above"] = np.mean(ndtr(-z))
    quantiles(row, key, t.mean(axis=1))


def hydrogen_wing(row, host, opts, law, theta, left, right):
    """Compare true H in the observed Si II 1193 wing to the full published H column."""
    wind = Wind(
        host,
        law=law,
        extent=opts["extent"],
        resolution=opts["resolution"],
        sizemax=0.1 * 10 ** (-opts["log_scale_lo"]),
    )
    ratios = []
    for x in theta:
        # Integrate the same trajectory as the transmission kernel. Only
        # the final Gaussian integration combines cloud and internal width.
        state = wind.radial(x[:4])
        sigma = np.hypot(x[3], opts["b"] / np.sqrt(2))
        w = ndtr((state["u"] - left) / sigma) - ndtr((state["u"] - right) / sigma)
        ratios.append(np.dot(w, state["dnh"]) / 10 ** host["log_nh"])
    quantiles(row, "H1193_ratio", ratios)
    row["H1193_above_total"] = np.mean(np.asarray(ratios) > 1)


def held_wing(row, pred, data, use, line):
    """Predict the mean of a held-out line, conditioning shared errors on the fit."""
    ids = np.flatnonzero(use)
    width = (data["line"] == line) & (data["v"] >= -620)
    if not width.any() or width[ids].any():
        return
    w = width.astype(float) / np.sum(width)
    residual = data["flux"][ids] - pred[:, ids]
    cov = np.diag(data["err"] ** 2) + pred[:, :, None] * data["cont_cov"] * pred[:, None, :]
    cross = cov[:, ids, :] @ w
    adjustment = np.linalg.solve(cov[:, ids, :][:, :, ids], cross[..., None])[..., 0]
    mean = pred @ w + np.sum(adjustment * residual, axis=1)
    variance = w @ cov @ w - np.sum(cross * adjustment, axis=1)
    measured = data["flux"] @ w
    row["held_wing_obs"] = measured
    row["held_wing_p_below"] = np.mean(ndtr((measured - mean) / np.sqrt(variance)))
    quantiles(row, "held_wing", mean)


def check(path):
    with np.load(path) as z:
        opts = json.loads(z["settings"].item())
        use = z["use"]
        host = json.loads(z["host"].item())
        theta, pred, law = z["theta"], z["predict"], z["law"].item()
    name = host["name"]
    row = dict(name=name, law=law, fit=path.stem.split("_")[-1], source=path.parent.name)
    data = load_spectrum(name + opts["suffix"])
    excited = load_spectrum(name + "_excited")
    line, v = data["line"], data["v"]
    for label in (1193, 1526):
        # Shared window away from near-systemic absorption and line blends.
        mask = (line == label) & (v <= -240.0) & (v >= -400.0)
        trough(row, "wing" + str(label), data, pred, mask)
    # A two-dimensional check of the mean fluxes across entire wings,
    # including their cross-line calibration covariance.
    A = np.array([(line == k) & (v >= -620.0) for k in (1193, 1526)], dtype=float)
    A /= np.sum(A, axis=1, keepdims=True)
    delta = (pred - data["flux"]) @ A.T
    J = pred[:, None, :] * A[None, :, :]
    cov = (A * data["err"] ** 2) @ A.T + (J @ data["cont_cov"]) @ J.transpose(0, 2, 1)
    discrepancy = np.sum(delta * np.linalg.solve(cov, delta[:, :, None])[:, :, 0], axis=1)
    row["ppc_wings"] = np.exp(-0.5 * discrepancy).mean()
    trough(row, "tail", data, pred, (line == 1526) & (v < -700.0))
    wind = Wind(host, law=law, extent=opts["extent"], resolution=opts["resolution"])
    args = dict(
        sigma_inst=min(opts["max_lsf"], data["lsf_sigma"].item()),
        b=opts["b"],
        grouping=opts["grouping"],
        dv=opts["dv"],
    )
    # A neighboring weak line at 1265.02 would reduce pure transmission.
    model = Flux(wind, excited["v"], excited["line"], bin_width=200.0, **args)
    transmission = model.predict(theta)
    for label in (1265, 1309):
        trough(row, "excited" + str(label), excited, transmission, excited["line"] == label)
    wing = -v[line == 1193]
    hydrogen_wing(row, host, opts, law, theta, wing.min() - 20.0, wing.max() + 20.0)
    if opts["hold"]:
        held_wing(row, pred, data, use, opts["hold"])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    backend()
    files = {f.stem: f for d in args.dirs for f in sorted(d.glob("*.npz"))}
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(check, list(files.values()))
    write(rows, args.out)


if __name__ == "__main__":
    main()
