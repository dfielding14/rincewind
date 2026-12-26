"""Regression cases from independent DOP853 integration of primitive variables."""
import numpy as np
import unittest

from .steady import HERE, KEYS, Wind, load_hosts

# Peak speed, blue HWHM, log N_H (<0), total cloud hits, log n_e,
# fractions radiated by mixing and by hot gas, outgoing cold and hot fluxes.
FIELDS = (
    "vpeak",
    "hwhm",
    "log_nh",
    "hits",
    "log_ne",
    "mix_fraction",
    "rad_fraction",
    "eta_cool_out",
    "eta_hot_out",
)
EXPECTED = {
    "fb22": [
        272.093499,
        116.237937,
        19.5152360,
        0.0740642683,
        1.40685201,
        0.424281558,
        1.540216e-5,
        0.089276965,
        0.169212355,
    ],
    "fb22-low": [
        140.910638,
        158.734338,
        19.8723772,
        0.120398649,
        1.36350785,
        0.234816862,
        9.665276e-6,
        0.087022577,
        0.171466742,
    ],
    "fb22-net": [
        103.714117,
        182.947331,
        20.7569761,
        14.2564976,
        1.87305324,
        0.328145269,
        0.003625259,
        1.42361304,
        0.209940725,
    ],
    "ng24-loss": [
        292.171718,
        194.123245,
        19.5942937,
        0.123956835,
        1.22054819,
        0.500784884,
        6.871878e-6,
        0.161771459,
        0.096717860,
    ],
}


def check_solution(law):
    host = load_hosts()["J0021+0052"]
    # In the net-transfer case a heating time based on the pre-cancellation
    # rate is needed to avoid falsely rejecting a supersonic wind.
    theta = [-0.223, 0.015, 1.062, 141.35] if law == "fb22-net" else [-1.0, -0.8, 4.0, 50.0]
    expected = np.asarray(EXPECTED[law])
    wind = Wind(host, law=law)
    pred = wind.predict(theta)[0, [KEYS.index(k) for k in FIELDS]]
    np.testing.assert_allclose(pred[:2], expected[:2], rtol=0.0, atol=0.05)
    np.testing.assert_allclose(pred[2:5], expected[2:5], rtol=5.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(pred[5:], expected[5:], rtol=5.0e-5, atol=1.0e-8)
    np.testing.assert_allclose(pred[7] + pred[8], 10.0 ** theta[0] + 10.0 ** theta[1], rtol=1.0e-8)


@unittest.skipUnless(
    (HERE / "references/cooling.npz").exists(), "Run study/classy/references/cooling.py first"
)
class PrimitiveReferenceTest(unittest.TestCase):
    def test_refinement_retains_a_long_integration(self):
        # This nearly sonic trajectory needs >32,768 rows at 2x resolution.
        host = load_hosts()["J0021+0052"]
        theta = [-1.3213761719691401, -0.4550769674286501, 5.759597431460609, 49.778552855918164]
        original = Wind(host).predict(theta)[0]
        refined = Wind(host, resolution=2.0)
        out, status = refined.predict(theta, return_status=True)
        self.assertGreater(status[0], 0)
        self.assertEqual(status[0], len(refined.radial(theta)["r_r50"]))
        np.testing.assert_allclose(out[0, :3], original[:3], atol=1.0e-3, rtol=0.0)

    def test_finite_blue_window(self):
        from scipy.special import ndtr

        host = load_hosts()["J1416+1223"]
        theta = [-0.2904129, -1.17344, 2.12003, 35.0442]
        wind = Wind(host, law="fb22-low", blue_max=700.0)
        rows = wind.radial(theta)
        sigma = theta[-1]
        blue = ndtr(rows["u"] / sigma)
        fast = ndtr((rows["u"] - 700.0) / sigma)
        # This wind has substantial column above 700 km/s, so the test
        # distinguishes a truncated column from the all-blue integral.
        self.assertGreater((rows["dnh"] @ fast) / (rows["dnh"] @ blue), 0.1)
        expected = rows["dnh"] @ (blue - fast)
        value = wind.predict(theta)[0, KEYS.index("log_nh")]
        np.testing.assert_allclose(value, np.log10(expected), rtol=0.0, atol=2e-13)

    def test_wind_remains_supersonic_through_a_narrow_minimum(self):
        # DOP853 gives Mach 1.016792 at 1.302415 r50. With longer RK steps
        # an intermediate stage crossed the sonic surface and lost this wind.
        wind = Wind(load_hosts()["J1144+4012"], law="fb22")
        theta = [-1.3878, -0.53203, 6.32489, 38.96399]
        out = wind.predict(theta)[0]
        np.testing.assert_allclose(out[:2], [160.08846, 99.42473], rtol=0.0, atol=0.02)
        np.testing.assert_allclose(out[2], 20.2217341, rtol=0.0, atol=3e-6)
        t = wind.radial(theta)
        # At launch the Mach number equals one. Exclude that first minimum.
        mach = (t["v"] / t["v"][0]) * np.sqrt(t["T"][0] / t["T"])
        i = np.argmin(np.where(t["r_r50"] > 1.15, mach, np.inf))
        self.assertAlmostEqual(mach[i], 1.016792, delta=0.0003)
        self.assertAlmostEqual(t["r_r50"][i], 1.302415, delta=0.002)

    def test_first_half_height_crossing_between_samples(self):
        # The minimum between two peaks dips to 0.49991 of maximum. The
        # two crossings in the dip fit within one velocity bin.
        theta = [
            -0.29041290804970865,
            -1.1734400363955828,
            2.1200280704241603,
            35.044199270759364,
        ]
        wind = Wind(load_hosts()["J1416+1223"], law="fb22-low", resolution=2)
        np.testing.assert_allclose(
            wind.predict(theta)[0, :2], [366.35828, 115.64913], atol=0.03, rtol=0.0
        )

    def test_metal_weight_changes_only_apparent_summaries(self):
        from scipy.special import ndtr

        host = load_hosts()["J0021+0052"]
        theta = [-1.0, -0.8, 4.0, 50.0]
        gas = Wind(host, law="fb22-low")
        tracer = Wind(host, law="fb22-low", metal_weight=True)
        radial = gas.radial(theta)
        expected = (radial["dnh"] * radial["zc"] / host["Zcool"]) @ ndtr(radial["u"] / theta[3])
        h = gas.predict(theta)[0]
        si = tracer.predict(theta)[0]
        self.assertGreater(si[2], h[2])
        np.testing.assert_allclose(si[2], np.log10(expected), rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(si[3:], h[3:], rtol=1e-13)

    def test_flux_solver(self):
        for law in EXPECTED:
            with self.subTest(law=law):
                check_solution(law)


if __name__ == "__main__":
    unittest.main()
