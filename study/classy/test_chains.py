"""Checks with known posterior masses and widths. Run with Python or pytest."""

import numpy as np

from .chains import diagnostics, run, run_replicates


def check_sampling(result):
    print("acceptance", result["acceptance"], "calls", result["calls"])
    print(
        "max Rhat",
        result["rhat"].max(),
        "min bulk/tail ESS",
        result["ess_bulk"].min(),
        result["ess_tail"].min(),
    )
    print("pilot", result["pilot"])
    assert result["rhat"].max() < 1.01
    assert min(result["ess_bulk"].min(), result["ess_tail"].min()) > 400


def test_mixture():
    # Both modes contribute substantial probability. The narrower one has
    # only 1/16 of the other mode's volume. Neither has appreciable truncation.
    def logp(x):
        broad = -0.5 * (((x + 2) / 0.28) ** 2).sum(axis=1)
        narrow = -0.5 * (((x - 2) / 0.07) ** 2).sum(axis=1)
        return np.logaddexp(broad + np.log(0.6), narrow + np.log(0.4 * 16))

    result = run_replicates(logp, [(-4, 4)] * 2, 72)
    check_sampling(result)
    x = result["chain"][:, :, 0]
    mass = (x > 0).mean()
    print("mass", mass)
    assert abs(mass - 0.4) < 0.025
    assert abs(x[x > 0].std() / 0.07 - 1) < 0.05
    np.testing.assert_allclose(logp(result["chain"][0]), result["logp"][0])
    truth = np.log(2 * np.pi * 0.28**2 / 64)
    assert np.all(np.abs(result["log_box"] - truth) < 5 * result["se_log_box"])


def test_banana():
    # One uniform variable, two normal deviations around a curved manifold
    # and one normal variable. Truncation of the normals is negligible.
    def residuals(x):
        a, b, c, d = x.T
        return np.array([(b - 0.8 * a * a) / 0.003, (c - 0.3 * a) / 0.02, d / 0.1])

    def logp(x):
        lp = -0.5 * (residuals(x) ** 2).sum(axis=0)
        lp[x[:, 0] < -0.8] = -np.inf
        return lp

    result = run(logp, [(-1, 1)] * 4, 94)
    check_sampling(result)
    x = result["chain"].reshape(-1, 4)
    print("banana mean, sd", x[:, 0].mean(), x[:, 0].std())
    assert abs(x[:, 0].mean() - 0.1) < 0.04
    assert abs(x[:, 0].std() - 1.8 / np.sqrt(12)) < 0.03
    np.testing.assert_allclose(residuals(x).std(axis=1), 1, atol=0.04)


def test_diagnostics():
    y = np.random.default_rng(19).normal(size=(4, 8192, 2))
    assert diagnostics(y)["rhat"].max() < 1.01
    y[1, :, 0] += 3
    y[1, :, 1] *= 5
    assert diagnostics(y)["rhat"].min() > 1.1
    assert diagnostics(y)["ess_tail"].max() < 100
    stuck = diagnostics(np.ones_like(y))
    assert stuck["ess_bulk"].max() == 0
    assert np.isinf(stuck["rhat"]).all()


def test_correlated_ess():
    # AR(1) covariance summed over all lags gives tau=(1+a)/(1-a).
    y = np.random.default_rng(17).normal(size=(4, 8192, 1))
    for i in range(1, len(y[0])):
        y[:, i] += 0.8 * y[:, i - 1]
    assert abs(diagnostics(y)["ess_bulk"][0] / (y.size / 9) - 1) < 0.15


if __name__ == "__main__":
    test_diagnostics()
    test_correlated_ess()
    test_mixture()
    test_banana()
