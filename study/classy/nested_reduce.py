"""Recalibrate all Si II regions of J1416 in one stellar bootstrap.

Pass a directory prepared by data/reduce/fetch.sh and measure.py.
Astropy is needed only for this step. No fitting photons enter the
bootstrap or the red reference of another transition.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

DATA = Path(__file__).resolve().parent / "data"
NAME = "J1416+1223"


def reduce(source, output, nboot=500, seed=2718):
    sys.path.insert(0, str(DATA / "reduce"))
    import calibrate
    import excited
    import measure

    measure.HERE = calibrate.HERE = source
    ground = [calibrate.line_data(NAME, k, True) for k in (1193, 1526)]
    near, far = (340, 560), (520, 920)
    windows = ground + [
        excited.wing(NAME, k, ref)
        for k, ref in [(1265, far), (1309, near), (1265, near), (1309, far)]
    ]
    w, y, s = calibrate.broad_data(NAME)
    keep = (abs(w - 1266) > 4) & (abs(w - 1310) > 4)
    w, y, s = w[keep], y[keep], s[keep]
    for z in windows:
        used = np.concatenate(z.samples[:-2] + [z.samples[-1]])
        assert np.min(abs(w[:, None] - used)) > 0.4
    grid = calibrate.grids((w, y, s), measure.read_templates(), windows)
    blocks = ((w - w.min()) // 10).astype(int)
    n = blocks.max() + 1
    rng = np.random.default_rng(seed)
    models = []
    shapes = [[] for _ in windows]
    for _ in range(nboot):
        count = rng.multinomial(n, np.full(n, 1 / n))
        a, lines, _, _ = grid[rng.integers(len(grid))]
        coeff, model = calibrate.fit(w, y, s, a, count[blocks], rng.choice([1, 2]))
        models.append(model)
        for z, m, store in zip(windows, lines, shapes):
            store.append(z.side[-1] * (m[:-2] @ coeff) / (m[-1] @ coeff))
    floor, _, _ = calibrate.model_error(w, y, s, np.mean(models, axis=0))
    z_cos, fwhm = measure.TARGETS[NAME]
    for suffix, indices in [("", [0, 1, 2, 3]), ("_alt", [0, 1, 4, 5])]:
        obs = [windows[i] for i in indices]
        draws = [np.asarray(shapes[i]) for i in indices]
        mu = np.hstack(draws).mean(axis=0)
        cov = np.cov(np.hstack(draws), rowvar=False) + block_diag(*[
            a.T @ a / nboot * (z.sside[-1] / z.side[-1])**2
            for a, z in zip(draws, obs)
        ])
        cov /= np.outer(mu, mu)
        extra = []
        for z in obs:
            offset = measure.C * (np.array([x.mean() for x in z.samples[:-2]]) /
                                  z.samples[-1].mean() - 1)
            slope = 0.03 * offset / 1000
            gap = (z.v[:, None] - z.v) / 100
            extra.append(0.05**2 + max(0.05, floor)**2 * np.exp(-gap**2 / 2)
                         + np.outer(slope, slope))
        cov += block_diag(*extra)
        samples = sum([z.samples[:-2] for z in obs], []) + [z.samples[-1] for z in obs]
        wave = np.concatenate(samples)
        assert len(np.unique(wave)) == len(wave)
        np.savez_compressed(
            output / ("nested_cos" + suffix + ".npz"),
            line=np.concatenate([np.full(len(z.v), z.line) for z in obs]),
            v=np.concatenate([z.v for z in obs]),
            flux=np.concatenate([z.y for z in obs]) / mu,
            err=np.concatenate([z.sy for z in obs]) / mu,
            cont_cov=cov, continuum=mu, z=z_cos, lsf_sigma=fwhm / 2.355,
            wave=wave, count=np.array([len(x) for x in samples]),
            nboot=nboot, seed=seed, floor=floor,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=DATA)
    args = p.parse_args()
    reduce(args.source, args.out)
