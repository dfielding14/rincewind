"""Test the data convention and likelihood without compiling a wind."""
import unittest

import numpy as np

from .fit import Likelihood
from .fit_flux import FluxLikelihood
from .flux_data import load_spectrum
from .steady import load_hosts


class DataTest(unittest.TestCase):
    def test_summary(self):
        hosts = load_hosts()
        self.assertEqual(sum(h["sample"] == "CLASSY" for h in hosts.values()), 18)
        fit = Likelihood(hosts["J1416+1223"], lambda x: x)
        np.testing.assert_allclose(fit.value, [382, 111, 20.07])
        np.testing.assert_allclose(fit.lo, [19, 4, 0.02])
        np.testing.assert_allclose(fit.hi, [20, 6, 0.02])
        pred = np.asarray([fit.value, fit.value - fit.lo, fit.value + fit.hi])
        np.testing.assert_allclose(fit(pred), [0.0, -1.5, -1.5])

    def test_continuum_covariance(self):
        for host, count in (("J1144+4012", 28), ("J1416+1223", 19)):
            data = load_spectrum(host + "_red")
            self.assertEqual(len(data["v"]), count)
            np.testing.assert_array_equal(np.unique(data["line"]), [1193, 1526])
            self.assertGreater(np.linalg.eigvalsh(data["cont_cov"]).min(), -1.0e-14)
            fit = FluxLikelihood(None, data)
            pred = np.linspace(0.2, 0.9, count)
            residual = pred - data["flux"]
            cov = np.diag(data["err"] ** 2) + np.diag(pred) @ data["cont_cov"] @ np.diag(pred)
            chi, logdet = fit.chi_det(pred[None, :])
            np.testing.assert_allclose(chi, residual @ np.linalg.solve(cov, residual))
            np.testing.assert_allclose(logdet, np.linalg.slogdet(cov)[1])
            excited = load_spectrum(host + "_excited")
            np.testing.assert_array_equal(excited["line"], [1265, 1309])


if __name__ == "__main__":
    unittest.main()
