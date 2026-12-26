"""Out-of-window estimation of stellar absorption and correlated continuum errors."""
import argparse
from dataclasses import dataclass
import csv

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import block_diag
from scipy.optimize import nnls

from measure import C, HERE, TARGETS, LINES, hr, read_templates, write

WAVES = (1193, 1526)
# Exclude systemic ISM, adjacent 1190 and additional foreground masks.
# Negative velocities denote blueshifts.
INTERVALS = {
    "J1144+4012": {1193: (-480, -160), 1526: (-640, -160)},
    "J1416+1223": {1193: (-440, -240), 1526: (-640, -240)},
}
# Lower edges of additional 80 km/s windows, each sampled in two bins.
# Galactic Ni II 1709.60 affects the two slower windows in J1416.
EXTRA_1526 = {
    "J1144+4012": [-1560, -1320, -1040, -800],
    "J1416+1223": [-1560, -1320],
}
# Omit possible ISM absorption within [-800,+400] km/s of a strong line.
ISM = [
    1238.82,
    1242.80,
    1250.58,
    1253.81,
    1259.52,
    1260.42,
    1264.74,
    1277.25,
    1302.17,
    1304.37,
    1309.28,
    1317.22,
    1328.83,
    1334.53,
    1335.71,
    1347.24,
    1355.60,
    1370.13,
    1393.76,
    1402.77,
    1454.84,
    1467.26,
    1526.71,
    1533.43,
    1548.20,
    1550.78,
    1560.31,
]
NBOOT = 500


def broad_data(target):
    """Uniform 0.4 Angstrom bins outside all holdouts."""
    w, y, e, ok = hr(target)
    edges = np.arange(1230.0, 1590.1, 0.4)
    idx = np.digitize(w, edges)

    def sums(x):
        return np.bincount(idx, weights=np.where(ok, x, 0), minlength=len(edges) + 1)[1:-1]

    n = sums(np.ones(w.size))
    use = n > 0.95 * np.median(n[n > 0])
    lam = 0.5 * (edges[1:] + edges[:-1])
    for l in ISM:
        v = C * (lam / l - 1)
        use &= (v < -800) | (v > 400)
    use &= (lam < 1517) | (lam > 1537)
    w = sums(w)[use] / n[use]
    yy = sums(y)[use] / n[use]
    ee = np.sqrt(sums(e**2)[use]) / n[use]
    return w, yy, ee


def design(wave, sps, sigma, delta, normwidth=0.0):
    """Matrix of stellar shapes averaged across narrow wavelength bins."""
    w, flux, names = sps
    # Uniform velocity grid for broadening. Restrict to the UV interval.
    velocity = np.arange(C * np.log(1150), C * np.log(1620), 20.0)
    u = np.exp(velocity / C)
    interp = np.array([np.interp(u, w, f) for f in flux])
    if sigma > 0:
        interp = gaussian_filter1d(interp, sigma / 20.0, axis=1)
    ls = np.array(wave)[:, None] + np.atleast_1d(normwidth)[:, None] * np.linspace(-0.4, 0.4, 5)
    ls *= 1 - delta / C
    models = np.array([np.interp(ls, u, f).mean(axis=-1) for f in interp])
    return models.T


@dataclass
class Window:
    line: int
    v: np.ndarray
    y: np.ndarray
    sy: np.ndarray
    side: np.ndarray
    sside: np.ndarray
    u: np.ndarray
    samples: list


def line_data(target, line, red_only=False):
    """Statistical errors include the same inflation as the covering test."""
    w, f, e, ok = hr(target)
    key = "SiII" + str(line)
    v = C * (w / LINES[key][0] - 1)
    with (HERE / "continuum.csv").open() as h:
        info = next(
            row for row in csv.DictReader(h) if row["line"] == key and row["target"] == target
        )
    beta = float(info["beta"])
    left, right = INTERVALS[target][line]
    centers = np.arange(left + 20, right, 40)
    if red_only and line == 1526:
        extra = np.array([lo + d for lo in EXTRA_1526[target] for d in (20, 60)])
        centers = np.r_[extra, centers]
    bins = [(m - 20, m + 20) for m in centers]
    for side in ["blue", "red"]:
        bins.append((int(info[side + "_lo"]), int(info[side + "_hi"])))
    samples = []
    y, s, mid = [], [], []
    for j, (a, b) in enumerate(bins):
        use = (v >= a) & (v < b)
        if j < len(centers) and not ok[use].all():
            raise ValueError(f"Masked line pixel at {target} {line} {a} km/s")
        use &= ok
        assert use.sum() > 4
        y.append(f[use].mean())
        s.append(beta * np.linalg.norm(e[use]) / np.sum(use))
        mid.append(v[use].mean())
        samples.append(w[use])
    mid = np.asarray(mid)
    u = (mid[:-2] - mid[-2]) / (mid[-1] - mid[-2])
    if red_only:
        # Exactly zero weight on the blue sideband and its statistical error.
        u[:] = 1.0
    return Window(
        line,
        centers,
        np.array(y[:-2]),
        np.array(s[:-2]),
        np.array(y[-2:]),
        np.array(s[-2:]),
        u,
        samples,
    )


def fit(w, y, s, a, count, degree):
    """Iterated nonnegative least squares with a smooth multiplicative tilt."""
    p = np.polynomial.legendre.legvander((w - 1410) / 180, degree)
    sigma = np.hypot(s, 0.05 * np.median(y))
    wt = np.sqrt(count) / sigma
    h = wt
    slope = np.ones_like(w)
    for k in range(12):
        coeff, _ = nnls(a * (slope * h)[:, None], y * h, maxiter=250)
        t = a @ coeff
        poly = np.linalg.lstsq(p * (t * h)[:, None], y * h, rcond=None)[0]
        slope = np.clip(p @ poly, 0.5, 2.0)
        pred = slope * t
        h = wt * np.sqrt(np.minimum(1.0, 2 / np.maximum(1.0, np.abs((y - pred) / sigma))))
    return coeff, pred


def grids(data, sps, windows):
    w, y, e = data
    lengths = [len(t.samples) for t in windows]
    samples = sum([t.samples for t in windows], [])
    pix = np.concatenate(samples)
    starts = np.r_[0, np.cumsum([len(x) for x in samples])]
    ls = np.r_[w, pix]
    widths = np.r_[np.full(w.size, 0.4), np.zeros(pix.size)]
    matrices = []
    for sigma in [0, 50, 100]:
        for delta in [-80, -40, 0, 40, 80]:
            a = design(ls, sps, sigma, delta, widths)
            vals = np.add.reduceat(a[len(w) :], starts[:-1], axis=0) / np.diff(starts)[:, None]
            l = np.split(vals, np.cumsum(lengths)[:-1])
            matrices.append((a[: len(w)], l, sigma, delta))
    return matrices


def calibration_coeff(win, m):
    """Continuum flux is a linear function of the two measured sidebands."""
    return m[:-2, None] * np.column_stack(((1 - win.u) / m[-2], win.u / m[-1]))


def model_error(w, y, s, p):
    # Estimate disagreement in 2 Angstrom blocks. Quote full scatter to
    # allow for unmodeled features rather than subtracting the photon noise.
    label = ((w - 1230) // 2).astype(int)
    n = np.bincount(label)
    keep = n >= 4
    wt = 1 / p
    residual = np.bincount(label, weights=(y - p) * wt)[keep] / n[keep]
    stat = np.sqrt(np.bincount(label, weights=(s * wt) ** 2)[keep]) / n[keep]
    return (
        float(np.median(abs(residual)) / 0.67449),
        float(np.median(stat)),
        len(residual),
    )


def run(target, nboot=NBOOT, seed=2718, red_only=False):
    rng = np.random.default_rng(seed)
    sps = read_templates()
    windows = [line_data(target, li, red_only) for li in WAVES]
    stem = target + ("_red" if red_only else "")
    data = broad_data(target)
    w, y, s = data
    grid = grids(data, sps, windows)
    blocks = ((w - w.min()) // 10).astype(int)
    nblocks = blocks.max() + 1
    # Whole spectral blocks are resampled together. Independently vary an
    # uncertain registration, width and degree of smooth continuum tilt.
    calcs = []
    weights = []
    preds = []
    for i in range(nboot):
        counts = rng.multinomial(nblocks, np.full(nblocks, 1 / nblocks))
        a, lines, sigma, delta = grid[rng.integers(len(grid))]
        coeff, p = fit(w, y, s, a, counts[blocks], rng.choice([1, 2]))
        weights.append(coeff / coeff.sum())
        preds.append(p)
        calcs.append([calibration_coeff(x, m @ coeff) for x, m in zip(windows, lines)])
    med = np.mean(preds, axis=0)
    floor, phot, nb = model_error(w, y, s, med)
    print(
        target,
        "broad bins",
        len(w),
        "rms in units of quoted error",
        np.std((y - med) / s),
        "2A blocks",
        nb,
        "fractional MAD residual",
        floor,
        "formal noise",
        phot,
        flush=True,
    )
    # Integrate the two disjoint reference-band errors analytically for each
    # set of stellar coefficients. Average via total covariance.
    conditional = []
    covs = []
    for k, x in enumerate(windows):
        lm = np.array([sample[k] for sample in calcs])
        conditional.append(lm @ x.side)
        ws = lm * x.sside
        covs.append((ws @ ws.transpose(0, 2, 1)).mean(axis=0))
    draw = np.hstack(conditional)
    mu = draw.mean(axis=0)
    assert (mu > 0).all()
    scale = np.outer(mu, mu)
    cov_ssp = np.cov(draw, rowvar=False) / scale
    cov_side = block_diag(*covs) / scale
    v = np.concatenate([x.v for x in windows])
    line = np.concatenate([np.full(x.v.shape, x.line) for x in windows])
    # An additional correlated error for residual model mismatch. The width
    # of the Gaussian kernel is set by approximately one template sample.
    dv = v[:, None] - v[None, :]
    cov_extra = (line[:, None] == line[None, :]) * (
        0.05**2 + max(0.05, floor) ** 2 * np.exp(-0.5 * (dv / 100.0) ** 2)
    )
    if red_only:
        # Allow an additional slope drift of 3% per 1000 km/s relative to
        # the red reference in each line independently, e.g. from reddening.
        for win in windows:
            vr = C * (np.mean(win.samples[-1]) / LINES[f"SiII{win.line}"][0] - 1)
            slope = 0.03 * (v - vr) / 1000 * (line == win.line)
            cov_extra += np.outer(slope, slope)
    cov = cov_ssp + cov_side + cov_extra
    flux = np.concatenate([x.y for x in windows]) / mu
    err = np.concatenate([x.sy for x in windows]) / mu
    ref = np.concatenate([x.side[0] * (1 - x.u) + x.side[1] * x.u for x in windows])
    age = np.array([int(n[:2]) for n in sps[2]])
    wts = np.array(weights)
    print(
        "nominal coefficient share, 40 Myr",
        np.percentile(wts[:, age == 40].sum(axis=1), [16, 50, 84]),
    )
    print(
        "sigma SSP / ref / total",
        *[np.sqrt(np.diag(c)).round(3) for c in [cov_ssp, cov_side, cov]],
    )
    print(
        "continuum shape",
        np.round(mu / ref, 3),
        "flux",
        flux.round(3),
        "sigma",
        err.round(3),
    )
    np.savez_compressed(
        HERE / (stem + ".npz"),
        v=v,
        line=line,
        flux=flux,
        err=err,
        cont_cov=cov,
        cov_ssp=cov_ssp,
        cov_side=cov_side,
        cov_extra=cov_extra,
        continuum=mu,
        shape=mu / ref,
        lsf_sigma=TARGETS[target][1] / 2.355,
        z=TARGETS[target][0],
        nboot=nboot,
        seed=seed,
    )
    if not red_only:
        write(
            target + "_broad.csv",
            [dict(wave=t, flux=u, err=a, ssp_mean=b) for t, u, a, b in zip(w, y, s, med)],
        )
    write(
        stem + "_calibrated.csv",
        [
            dict(line=int(l), v=int(vi), flux=fl, err=ei, cont_err=ci, shape=si)
            for l, vi, fl, ei, ci, si in zip(line, v, flux, err, np.sqrt(np.diag(cov)), mu / ref)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--red",
        action="store_true",
        help="Normalize only on the red and include tail bins",
    )
    args = parser.parse_args()
    for name in INTERVALS:
        run(name, red_only=args.red)
