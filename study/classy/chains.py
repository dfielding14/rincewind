"""Low-dimensional bounded inference with independent Metropolis chains.

A tempered importance pilot learns a mixture of Student t proposals. Only
the subsequent chains, with a fixed proposal and exact Hastings correction,
are reported as posterior draws. Dimensions should be continuous.
"""

import numpy as np
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import qmc, rankdata


def _weights(logw):
    w = np.exp(logw - np.max(logw))
    w /= w.sum()
    return w, 1 / np.dot(w, w)


class _Proposal:
    """Mixture of t distributions and a uniform component on the unit box."""

    df = 6
    uniform = 0.025

    def __init__(self, centers, cov, weights):
        self.centers = centers
        self.weights = weights
        self.chol = np.linalg.cholesky(cov)
        self.prec = np.linalg.inv(self.chol)
        dim = centers.shape[1]
        self.power = (self.df + dim) / 2
        norm = np.exp(gammaln(self.power) - gammaln(self.df / 2))
        norm /= (np.pi * self.df) ** (dim / 2)
        self.norm = (1 - self.uniform) * weights * norm / np.linalg.det(self.chol)

    def draw(self, n, rng):
        k, d = self.centers.shape
        ids = rng.choice(k, size=n, p=self.weights)
        off = rng.standard_normal((n, d))
        off *= np.sqrt(self.df / rng.chisquare(self.df, size=n))[:, None]
        y = self.centers[ids] + np.einsum("nij,nj->ni", self.chol[ids], off)
        uniform = rng.random(n) < self.uniform
        y[uniform] = rng.random((uniform.sum(), d))
        return y

    def density(self, x):
        """Density for points inside the unit box. Outside draws are rejected."""
        q = np.full(len(x), self.uniform)
        for center, prec, norm in zip(self.centers, self.prec, self.norm):
            y = (x - center) @ prec.T
            r2 = np.einsum("ij,ij->i", y, y)
            q += norm * (1 + r2 / self.df) ** (-self.power)
        return q


def _fit(x, w, rng, components):
    """Fit Gaussian centers and scales to a stratified resample for the pilot."""
    d = x.shape[1]
    k = max(1, min(components, int(1 / (24 * np.dot(w, w)))))
    n = max(256, 128 * k)
    quant = (np.arange(n) + rng.random(n)) / n
    x = x[np.searchsorted(np.cumsum(w), quant).clip(max=len(x) - 1)]
    ridge = 1e-10 * np.eye(d)
    base = np.atleast_2d(np.cov(x.T)) + ridge
    chol = np.linalg.cholesky(base)
    origin = x.mean(axis=0)
    z = (x - origin) @ np.linalg.inv(chol).T
    centers = []
    dist = np.full(n, np.inf)
    ids = rng.integers(n)
    for _ in range(k):
        centers.append(z[ids])
        dist = np.minimum(dist, ((z - z[ids]) ** 2).sum(axis=1) + 1e-12)
        ids = rng.choice(n, p=dist / dist.sum())
    centers = np.asarray(centers)
    cov = np.broadcast_to(np.eye(d) * k ** (-2 / d), (k, d, d)).copy()
    frac = np.full(k, 1 / k)
    for _ in range(30):
        inv = np.linalg.inv(np.linalg.cholesky(cov))
        offset = z[None, :, :] - centers[:, None, :]
        h = offset @ inv.transpose(0, 2, 1)
        line = np.log(frac * np.linalg.det(inv))
        r = line[:, None] - 0.5 * np.einsum("knd,knd->kn", h, h)
        r = np.exp(r - r.max(axis=0))
        r /= r.sum(axis=0)
        count = r.sum(axis=1) + 1e-12
        frac = count / count.sum()
        r /= count[:, None]
        centers = r @ z
        off = z[None, :, :] - centers[:, None, :]
        cov = off.transpose(0, 2, 1) @ (off * r[:, :, None])
        # Regularize underpopulated components in whitened coordinates.
        floor = 1e-7 + 0.02 * (d / (count + d)) ** 3
        cov += np.eye(d) * floor[:, None, None]
    return _Proposal(origin + centers @ chol.T, chol @ cov @ chol.T + ridge, frac)


def _pilot(evaluate, d, rng, ntrain, rounds, components):
    """Pool equal-size pilot batches with a balance-mixture denominator."""
    x = np.empty((0, d))
    lp = qsum = np.empty(0)
    proposals = []
    history = []
    for i in range(rounds):
        if i == 0:
            # Space filling matters when the admissible part of the box is small.
            sampler = qmc.Sobol(d, seed=int(rng.integers(2**31)))
            new = sampler.random_base2(int(ntrain - 1).bit_length())[:ntrain]
        else:
            new = proposals[-1].draw(ntrain, rng)
            qsum = qsum + proposals[-1].density(x)
        p = evaluate(new)
        mask = np.isfinite(p)
        new = new[mask]
        if i == 0 and len(new) < d + 2:
            raise ValueError("Too few valid prior draws. Increase ntrain or check bounds.")
        x = np.concatenate([x, new])
        lp = np.r_[lp, p[mask]]
        qsum = np.r_[qsum, sum((a.density(new) for a in proposals), np.ones(len(new)))]
        logq = np.log(qsum)
        target = min(0.7 * len(x), 0.125 * ntrain)
        beta = 1.0
        w, ess = _weights(lp - logq)
        if ess < target:
            low, high = 0.0, 1.0
            for _ in range(40):
                beta = (low + high) / 2
                w, ess = _weights(beta * lp - logq)
                if ess < target:
                    high = beta
                else:
                    low = beta
            # With uneven pilot density ESS can be low even at beta=0.
            if history and beta < 0.5 * history[-1][0]:
                beta = 0.5 * history[-1][0]
                w, ess = _weights(beta * lp - logq)
        history.append((beta, ess, mask.mean()))
        # One extra batch at full temperature refines the production proposal.
        if i > 0 and beta == history[-2][0] == 1:
            break
        if i < rounds - 1:
            proposals.append(_fit(x, w, rng, components))
    w, _ = _weights(0.85 * beta * lp - logq)
    return _fit(x, w, rng, components), x, lp, w, np.array(history)


def _stats(x):
    """Split R-hat and multi-chain ESS with Geyer's paired sequence."""
    m, n = x.shape
    within = np.var(x, axis=1, ddof=1).mean()
    if within <= 1e-25:
        return np.inf, 0.0
    means = x.mean(axis=1)
    var = (1 - 1 / n) * within + means.var(ddof=1)
    power = np.abs(np.fft.rfft(x - means[:, None], n=2 * n)) ** 2
    cov = np.fft.irfft(power.mean(axis=0), n=2 * n)[:n] / n
    corr = 1 - (within - cov) / var
    corr[0] = 1
    pairs = corr[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    pairs = np.maximum(0, np.minimum.accumulate(pairs))
    tau = max(1.0, 2 * pairs.sum() - 1)
    return np.sqrt(var / within), m * n / tau


def diagnostics(chain):
    """Rank and folded split R-hat, bulk ESS, minimum 5% and 95% tail ESS.

    Follows Vehtari et al. (2021), doi:10.1214/20-BA1221. ESS is capped
    at the sample size. A chain stuck at one value needs investigation.
    """
    half = chain.shape[1] // 2
    split = np.concatenate([chain[:, :half], chain[:, -half:]])

    def zscale(y):
        return ndtri((rankdata(y).reshape(y.shape) - 3 / 8) / (y.size + 1 / 4))

    out = []
    for x in split.transpose(2, 0, 1):
        rhat, bulk = _stats(zscale(x))
        folded = _stats(zscale(np.abs(x - np.median(x))))[0]
        tail = min(_stats(x <= q)[1] for q in np.quantile(x, [0.05, 0.95]))
        out.append([max(rhat, folded), bulk, tail])
    return dict(zip(("rhat", "ess_bulk", "ess_tail"), np.array(out).T))


def run(
    logp_batch,
    bounds,
    seed,
    nstep=8192,
    *,
    ntrain=4096,
    rounds=24,
    components=12,
    nchains=4,
    burn=256
):
    """Sample a log density inside a (dimension, 2) array of bounds.

    logp_batch(x) returns one finite log density or -inf for each row.
    nstep counts saved states per chain, including repeats after rejection.
    The pilot history records inverse temperature, importance ESS and valid
    fraction. Chains are independent conditional on the shared frozen pilot.
    valid_box holds the admissible initial Sobol points without weighting.
    """
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("Expected bounds with shape (dimension, 2)")
    low, high = bounds.T
    span = high - low
    if not np.all(np.isfinite(bounds)) or np.any(span <= 0):
        raise ValueError("Expected finite increasing lower and upper bounds")
    if min(rounds, components, ntrain) < 1 or nchains < 2 or nstep < 8 or burn < 0:
        raise ValueError("Invalid chain or pilot size")
    rng = np.random.default_rng(seed)
    calls = 0

    def evaluate(y):
        nonlocal calls
        valid = np.all((y >= 0) & (y <= 1), axis=1)
        lp = np.full(len(y), -np.inf)
        if np.any(valid):
            result = np.asarray(logp_batch(low + y[valid] * span))
            if result.shape != (valid.sum(),):
                raise ValueError("Expected one log density per proposed point")
            lp[valid] = result
            calls += int(valid.sum())
        if np.any(np.isnan(lp) | (lp == np.inf)):
            raise ValueError("Nonfinite log density other than -inf")
        return lp

    q, x, p, w, pilot = _pilot(evaluate, len(low), rng, ntrain, rounds, components)
    starts = rng.choice(len(x), nchains, p=w)
    proposals = q.draw((burn + nstep) * nchains, rng)
    lp = np.r_[p[starts], evaluate(proposals)]
    draws = np.vstack((x[starts], proposals))
    ratio = lp.copy()
    valid = np.isfinite(lp)
    ratio[valid] -= np.log(q.density(draws[valid]))
    accepted = np.empty((1 + burn + nstep, nchains), dtype=int)
    accepted[0] = np.arange(nchains)
    logu = -rng.exponential(size=accepted.shape)
    for i in range(1, len(accepted)):
        old = accepted[i - 1]
        new = i * nchains + accepted[0]
        accepted[i] = np.where(ratio[new] - ratio[old] > logu[i], new, old)
    idx = accepted[burn + 1 :].T
    chain = low + draws[idx] * span
    changed = idx != accepted[burn:-1].T
    longest = [np.diff(np.flatnonzero(np.r_[True, row, True])).max() - 1 for row in changed]
    prod = ratio[(burn + 1) * nchains :]
    if not np.isfinite(prod).any():
        raise ValueError("All production proposals were invalid")
    weights, ess = _weights(prod)
    valid_box = low + x[: round(ntrain * pilot[0, 2])] * span
    # Independent importance draws check agreement of the explored mass
    # across pilots. This averages the density over the entire bounding box.
    return dict(
        chain=chain,
        logp=lp[idx],
        acceptance=changed.mean(axis=1),
        max_reject=np.array(longest),
        proposal_ess=ess,
        max_weight=weights.max(),
        log_box=logsumexp(prod) - np.log(prod.size),
        se_log_box=np.sqrt(max(0.0, 1 / ess - 1 / prod.size)),
        calls=calls,
        pilot=pilot,
        valid_box=valid_box,
        **diagnostics(chain)
    )


def run_replicates(logp_batch, bounds, seed, nstep=8192, *, replicas=2, nchains=2, **kwargs):
    """Repeat independent pilot+chain runs and diagnose the combined chains.

    nchains counts chains per pilot. log_box and se_log_box give independent
    importance checks with approximate Monte Carlo errors. They omit any
    adjustment for prior normalization on the valid region or constants
    absent from logp_batch. Agreement cannot exclude undiscovered modes.
    """
    if replicas < 1:
        raise ValueError("At least one replicate required")
    seeds = np.random.SeedSequence(seed).spawn(replicas)
    runs = [run(logp_batch, bounds, s, nstep, nchains=nchains, **kwargs) for s in seeds]
    out = {
        key: np.concatenate([r[key] for r in runs])
        for key in ("chain", "logp", "acceptance", "max_reject", "pilot", "valid_box")
    }
    out["pilot_sizes"] = np.array([len(r["pilot"]) for r in runs])
    out["calls"] = sum(r["calls"] for r in runs)
    for key in ("log_box", "se_log_box"):
        out[key] = np.array([r[key] for r in runs])
    share, _ = _weights(out["log_box"])
    out["max_weight"] = np.max(share * [r["max_weight"] for r in runs])
    out["proposal_ess"] = 1 / np.sum(share**2 / [r["proposal_ess"] for r in runs])
    out.update(diagnostics(out["chain"]))
    return out
