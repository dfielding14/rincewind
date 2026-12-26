"""Inspect predicted H profiles, including information discarded by summaries."""
from scipy.special import ndtr
import numpy as np


def moments(u, sigma, cut):
    """Raw moments zero through three of a Gaussian above a speed cut."""
    t = (u - cut) / sigma
    f = ndtr(t)
    k = sigma * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
    m = u * f + k
    p = (u * u + sigma * sigma) * f + (u + cut) * k
    e = (u**3 + 3 * u * sigma * sigma) * f + (u * u + u * cut + cut * cut + 2 * sigma * sigma) * k
    return np.stack((f, m, p, e))


def derived(wind, theta, centers=None):
    q = wind.radial(theta)
    u, nh = q["u"], q["dnh"]
    sigma = theta[3]
    host = wind.host
    full = moments(u, sigma, 0.0) @ nh
    tail = moments(u, sigma, 700.0) @ nh
    v = host["vpeak"]
    w = nh * np.exp(-0.5 * ((u - v) / sigma) ** 2)
    mean = (q["r_r50"] @ w) / w.sum()
    sd = np.sqrt((q["r_r50"] - mean) ** 2 @ w / w.sum())
    x = q["r_r50"][::4]
    m = np.interp(2.0, x, q["cool"][::4])
    # Use Xu's radius and mass per H nucleus for the corresponding rates.
    g = 4 * np.pi * (2 * host["r50_kpc"] * 3.08567758149e21) * 1.4 * 1.67262192369e-24
    throughput = g * 1.0e5 * full[1] * 31557600.0 / 1.98847e33
    ne = q["nh_c"] / (0.75 * 2 * 0.62)
    w = nh * q["zc"] / (1650.0 + 2.919 * ne)
    ne_all = np.log10(np.dot(w, ne) / np.sum(w))
    result = dict(
        log_ne_all=ne_all,
        high_h=tail[0] / full[0],
        high_kinetic=tail[3] / full[3],
        radius_mean=mean,
        radius_sd=sd,
        mdot_local_2r50=m * host["sfr"],
        mdot_shell=throughput,
        log_pdot_shell=np.log10(g * 1.0e10 * full[2]),
        log_edot_shell=np.log10(g * 0.5e15 * full[3]),
    )
    if centers is not None:
        y = np.exp(-0.5 * ((u[:, None] - centers) / sigma) ** 2)
        result["profile"] = nh @ y / (np.sqrt(2 * np.pi) * sigma)
    return result


def summarize(path):
    import json
    from .analyze import quantiles
    from .steady import Wind

    with np.load(path) as z:
        host = json.loads(z["host"].item())
        law = z["law"].item()
        theta = z["theta"][:512]
    wind = Wind(host, law=law)
    result = [derived(wind, t) for t in theta]
    row = dict(name=host["name"], law=law)
    for key in result[0]:
        quantiles(row, key, [x[key] for x in result])
    return row


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp
    from pathlib import Path
    from .analyze import write
    from .steady import backend

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    backend()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(summarize, sorted(args.directory.glob("*.npz")))
    write(rows, args.out)
