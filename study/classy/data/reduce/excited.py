"""Si II* wing holdouts from independent wavelength windows."""
import numpy as np
from scipy.linalg import block_diag

from calibrate import broad_data, fit, grids, INTERVALS, model_error, Window
from measure import C, hr, noise_factors, read_templates, HERE, TARGETS, write

# Ground-state Si II and O I contaminants are far to the blue. Avoid
# systemic fluorescent emission and anchor only on the red continuum.
LINES = {1265: (1264.73, 1.09), 1309: (1309.28, 0.080)}
REF = (520, 920)
BINS = np.arange(-400, -200, 40)


def wing(target, key, ref=REF):
    data = hr(target)
    w, f, e, use = data
    wave, _ = LINES[key]
    v = C * (w / wave - 1)
    beta = max(1.0, max(x["beta"] for x in noise_factors(target, data, wave)))
    y, err, pix = [], [], []
    # Store the red band in both reference slots for the calibration matrix.
    for a, b in [(x, x + 40) for x in BINS] + [ref, ref]:
        take = (v >= a) & (v < b)
        assert use[take].all() and take.sum() >= 5, (target, key, a)
        y.append(f[take].mean())
        err.append(beta * np.linalg.norm(e[take]) / take.sum())
        pix.append(w[take])
    return Window(
        key,
        BINS + 20,
        np.array(y[:-2]),
        np.array(err[:-2]),
        np.array(y[-2:]),
        np.array(err[-2:]),
        np.ones(len(BINS)),
        pix,
    )


def measure(target, seed=2718, nboot=500, ref=REF):
    rng = np.random.default_rng(seed)
    wins = [wing(target, li, ref) for li in LINES]
    w, y, s = broad_data(target)
    outside = (abs(w - 1266) > 4) & (abs(w - 1310) > 4)
    w, y, s = [a[outside] for a in (w, y, s)]
    grid = grids((w, y, s), read_templates(), wins)
    blocks = ((w - w.min()) // 10.0).astype(int)
    n = blocks.max() + 1
    preds, draws = [], []
    for i in range(nboot):
        count = rng.multinomial(n, np.full(n, 1 / n))
        a, lines, _, _ = grid[rng.integers(len(grid))]
        coeff, p = fit(w, y, s, a, count[blocks], rng.choice([1, 2]))
        preds.append(p)
        draws.append([z.side[1] * (m[:-2] @ coeff) / (m[-1] @ coeff) for z, m in zip(wins, lines)])
    draw = np.array(draws)
    resid, _, _ = model_error(w, y, s, np.mean(preds, axis=0))
    stack = draw.reshape(nboot, -1)
    mu = stack.mean(axis=0)
    cv = np.cov(stack, rowvar=False)
    cv += block_diag(
        *[
            (draw[:, k, :].T @ draw[:, k, :]) / (len(draw)) * (z.sside[1] / z.side[1]) ** 2
            for k, z in enumerate(wins)
        ]
    )
    cv /= np.outer(mu, mu)
    v = np.concatenate([z.v for z in wins])
    line = np.concatenate([np.full_like(z.v, z.line) for z in wins])
    gap = v[:, None] - v[None, :]
    slope = 0.03 * (v - np.mean(ref)) / 1000
    cv += (line[:, None] == line[None, :]) * (
        0.05**2
        + max(0.05, resid) ** 2 * np.exp(-0.5 * (gap / 100.0) ** 2)
        + np.outer(slope, slope)
    )
    flux = np.concatenate([z.y for z in wins]) / mu
    err = np.concatenate([z.sy for z in wins]) / mu
    assert np.linalg.eigvalsh(cv).min() >= -1e-12
    lsf = TARGETS[target][1] / 2.355
    name40 = "_excited40.npz" if ref == REF else "_excited40_alt.npz"
    np.savez_compressed(
        HERE / (target + name40),
        v=v,
        line=line,
        flux=flux,
        err=err,
        cont_cov=cv,
        continuum=mu,
        lsf_sigma=lsf,
        bin_width=40,
    )
    k = np.array([(line == li) / len(BINS) for li in LINES])
    m = k @ flux
    e = np.sqrt(k**2 @ err**2)
    cov = k @ cv @ k.T
    name = "_excited.npz" if ref == REF else "_excited_alt.npz"
    np.savez_compressed(
        HERE / (target + name),
        v=k @ v,
        line=np.array(list(LINES)),
        flux=m,
        err=e,
        cont_cov=cov,
        lsf_sigma=lsf,
        bin_width=200,
    )
    return [
        dict(
            target=target,
            line=li,
            mean=m[j],
            err=e[j],
            err_cont_at_T1=np.sqrt(cov[j, j]),
        )
        for j, li in enumerate(LINES)
    ]


if __name__ == "__main__":
    write("excited.csv", sum([measure(t) for t in INTERVALS], []))
    write("excited_refcheck.csv", sum([measure(t, ref=(340, 560)) for t in INTERVALS], []))
