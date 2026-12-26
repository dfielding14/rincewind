"""Bound Si II absorption along steady winds selected by a hydrogen profile."""
import argparse
import csv
import hashlib

import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

from .chains import run_replicates
from .fit import Likelihood, default_bounds
from .flux_data import load_spectrum
from .steady import Wind, load_hosts, HERE


def scale_prior(wind):
    """Marginalize log alpha for a log-uniform physical launch mass and scale."""
    if wind.par[10] < 100:
        raise ValueError("Use sizemax=100. The physical radius cut is applied below.")
    host = wind.host
    bounds = default_bounds(host)
    mass_max = bounds[2, 1]
    bounds[2, 1] = mass_max + 9.0
    hydrogen = Likelihood(host, wind.predict)

    def log_density(theta):
        y = wind.predict(theta)
        mass = theta[:, 2]
        lo = np.maximum(-3.0, (1.0 - mass) / 3.0)
        hi = np.minimum(0.0, (mass_max - mass) / 3.0)
        hi = np.minimum(hi, np.log10(0.1 / y[:, 12]))
        ok = hi > lo
        out = np.full(len(y), -np.inf)
        out[ok] = hydrogen.relative_logp(y[ok]) + np.log(hi[ok] - lo[ok])
        return out

    return log_density, bounds


def depth_envelope(state, logref, sigma, lsf, dv=8.0):
    """Return an upper deficit as a function of log10 physical launch mass.

    State is a reference central ray from Wind.radial(). All speeds and
    dispersions are in km/s. See BOUND.md for the assumptions.
    """
    if sigma < 1.7 or lsf <= 0 or dv <= 0:
        raise ValueError("Need sigma >= 1.7 and positive LSF and grid width")
    n = int(np.ceil((100.0 + 7.0 * lsf) / dv))
    edges = 300.0 + np.arange(-n, n + 1) * dv
    speed = 0.5 * (edges[:-1] + edges[1:])

    # Probability of scattering incident light from each interval into the trough.
    def integral(x):
        return x * ndtr(x / lsf) + lsf * np.exp(-0.5 * (x / lsf) ** 2) / np.sqrt(2 * np.pi)

    weight = np.maximum(0.0, np.diff(integral(edges - 200.0) - integral(edges - 400.0)) / 200.0)

    ray = state["hits"] > 0.0
    hits = state["hits"][ray]
    u = state["u"][ray]
    silicon = 3.24e-5 * state["zc"][ray] * state["dnh"][ray] / hits
    electron_max = state["nh_c"][ray] / (0.62 * 0.75)
    excited = 1.919 * electron_max / (1650.0 + 2.919 * electron_max)
    mean_tau = np.zeros((len(hits), len(speed)))
    lines = [
        (1193.29, 0.575, 1.0),
        (1190.42, 0.277, 1.0),
        (1194.50, 0.737, excited),
        (1197.39, 0.150, excited),
    ]
    for wave, strength, fraction in lines:
        r = wave / 1193.29
        center = r * u + 299792.458 * (1.0 - r)
        distance = np.maximum(0.0, abs(center[:, None] - speed) - dv / 2.0)
        width = np.clip(distance, 1.7 * min(1.0, r), sigma * max(1.0, r))
        shape = r * np.exp(-0.5 * (distance / width) ** 2) / (np.sqrt(2.0) * width)
        mean_tau += (1.497364e-15 * wave * strength * silicon * fraction)[:, None] * shape

    def depth(logmass):
        scale = 10.0 ** ((logmass - logref) / 3.0)
        transmission = np.exp((hits / scale) @ np.expm1(-scale * mean_tau))
        # Allow total absorption outside the velocity grid and a rounding margin.
        return min(1.0, 1.0 + 1.0e-10 - weight @ transmission)

    return depth


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--law", choices=("fb22", "fb22-low", "fb22-net"), default="fb22-low")
    p.add_argument("--full", action="store_true", help="Use the large reference MCMC")
    opts = p.parse_args()
    name = "J1416+1223"
    wind = Wind(load_hosts()[name], law=opts.law, sizemax=100.0)
    logp, bounds = scale_prior(wind)
    seed = int.from_bytes(hashlib.sha256((name + opts.law).encode()).digest()[:4], "big")
    settings = (
        dict(replicas=3, ntrain=16384, nstep=16384, rounds=25, components=24) if opts.full else {}
    )
    result = run_replicates(logp, bounds, seed, **settings)
    print("Rank R-hat", result["rhat"])
    print("Bulk and tail ESS", result["ess_bulk"], result["ess_tail"])
    draws = result["chain"].reshape(-1, 4)
    selected = np.random.default_rng(seed + 1).choice(len(draws), 2048, replace=False)
    lsf = round(float(load_spectrum(name + "_red")["lsf_sigma"]), 1)
    with (HERE / "data" / "spectra" / "bounds.csv").open() as f:
        row = next(x for x in csv.DictReader(f) if x["target"] == name and x["line"] == "SiII1193")
    minimum = float(row["depth95_simultaneous"])
    deficit, ceilings = [], []
    for t in draws[selected[: (1024 if opts.full else 128)]]:
        depth = depth_envelope(wind.radial(t), t[2], t[3], lsf)
        deficit.append(depth(1.0))
        if depth(-12.0) <= minimum:
            ceilings.append(1.0e-12)
        elif depth(14.0) > minimum:
            ceilings.append(np.inf)
        else:
            root = brentq(lambda x: depth(x) - minimum, -12.0, 14.0, xtol=1.0e-5)
            ceilings.append(10.0 ** (root + 1.0e-5))
    print("Conditional minimum observed Si II depth", minimum)
    print("Median and largest upper limit for 10 solar masses", np.median(deficit), max(deficit))
    print("Median of trajectory-specific mass ceilings [solar masses]", np.median(ceilings))


if __name__ == "__main__":
    main()
