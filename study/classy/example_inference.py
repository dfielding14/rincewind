"""Use a different wind law with the CLASSY summary likelihood.

The example takes a constant radial speed and constant mass flux in a
spherical shell. It uses an analytic Gaussian profile and checks the
summary convention against a binned Rincewind column spectrum.
"""
import numpy as np
from scipy.constants import Julian_year, m_p
from scipy.special import ndtr

from .chains import run_replicates
from .fit import Likelihood
from .steady import load_hosts
from rincewind.inference import profile_summary
from rincewind.observables import KPC, MSUN


def column_observables(edges, dnh_dv):
    """Convert one bin-averaged intrinsic H column spectrum to fit observables."""
    s = profile_summary(edges, dnh_dv)
    if (
        s["nh_blue"] <= 0
        or s["blue_truncated"]
        or s["mode_at_edge"]
        or s["n_modes"] != 1
        or not np.isfinite(s["hwhm_kms"])
    ):
        return np.full(3, np.nan)
    return np.array([-s["mode_kms"], s["hwhm_kms"], np.log10(s["nh_blue"])])


def nh_total(host, log_eta, speed):
    """Radial H column in cm^-2 between r50 and 10 r50."""
    mdot = host["sfr"] * 10.0**log_eta * MSUN / Julian_year
    inner = host["r50_kpc"] * KPC
    return 0.75 * mdot * 0.9 / (4 * np.pi * (m_p * 1000) * inner * (speed * 1e5))


def predictor(host):
    def predict(theta):
        log_eta, speed, sigma = theta.T
        blue = nh_total(host, log_eta, speed) * ndtr(speed / sigma)
        return np.column_stack([speed, np.sqrt(2 * np.log(2)) * sigma, np.log10(blue)])

    return predict


def main():
    host = load_hosts()["J1416+1223"]
    model = predictor(host)
    # Speed is positive in the fit and negative on the near side of the wind.
    theta = np.array([[-1.0, 382.25, 80.0]])
    log_eta, speed, sigma = theta[0]
    edges = np.arange(-1500.0, 500.25, 0.5)
    density = np.diff(ndtr((edges + speed) / sigma)) / np.diff(edges)
    column = nh_total(host, log_eta, speed) * density
    np.testing.assert_allclose(column_observables(edges, column), model(theta)[0], rtol=1e-5)
    logp = Likelihood(host, model)
    bounds = [(-3.0, 1.5), (10.0, 700.0), (15.0, 200.0)]
    result = run_replicates(logp, bounds, seed=110, nstep=2048)
    print("16th, 50th, 84th percentiles of log10 eta, speed and sigma [km/s]")
    print(np.percentile(result["chain"], [16, 50, 84], axis=(0, 1)))
    print("Rank R-hat", result["rhat"])
    print("Bulk ESS", result["ess_bulk"], "tail ESS", result["ess_tail"])


if __name__ == "__main__":
    main()
