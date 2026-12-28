"""Selection of temperatures and turbulent speeds by optically thin emission."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import gamma

from rincewind.line_moments import Compression, Fluctuations


class LineMoments(unittest.TestCase):
    def test_isothermal(self):
        gas = Fluctuations.polytrope(2., 1.)
        q = gas.line([1., 9.], [2., 4.], temperature=3., dispersion=14.)
        assert_allclose([q.coefficient, q.temperature, q.dispersion, q.coverage],
                        [6., 3., 14., 1.])

    def test_isobaric_constant_coefficient(self):
        gas = Fluctuations.polytrope(1.5, 0.)
        q = gas.line([.001, 1000.], [1., 1.], temperature=3.)
        assert_allclose([q.coefficient, q.temperature, q.dispersion], [1.5, 2., 0.])

    def test_correlated_power_laws(self):
        gas = Fluctuations(1.5, 2., 1.6, 1.1, 1.4)
        t = np.geomspace(.01, 1000., 5001)
        power = np.array([-.7, 0., 1., 2.])
        lines = gas.line(t, t[:, None]**power, temperature=4., dispersion=30.)
        mean = 4. * 1.6 / 1.5
        v = 1.5 * 2. / 1.6**2
        assert_allclose(lines.coefficient, 1.5*mean**power*v**(.5*power*(power-1.)),
                        rtol=2.e-6)
        assert_allclose(lines.temperature, mean*v**power, rtol=2.e-6)
        assert_allclose(lines.dispersion**2, 900.*1.1*(1.4/1.1)**power, rtol=2.e-6)

    def test_line_in_tail_of_distribution(self):
        # ln(T) has unit variance and zero mean. Count even a faint line at 9 sigma.
        gas = Fluctuations(pressure2=np.e)
        t = np.array([8.99, 9., 9.01])
        line = gas.line(np.exp(t), [0., 1., 0.], temperature=np.exp(.5))

        def integral(m):
            return quad(lambda x: (1. - 100.*abs(x-9.)) * np.exp(m*x - x*x/2.),
                        t[0], t[-1], points=[9.])[0] / np.sqrt(2.*np.pi)

        assert_allclose(line.coefficient, integral(0), rtol=1.e-9)
        assert_allclose(line.temperature, integral(1)/integral(0), rtol=1.e-9)
        self.assertLess(line.coverage, 1.e-17)

    def test_zero_signal_and_bounded_emission(self):
        q = Fluctuations().line([1., 2.], [1., 1.], temperature=3.)
        self.assertEqual(q.coefficient, 0.)
        self.assertEqual(q.coverage, 0.)
        self.assertTrue(np.isnan(q.temperature) and np.isnan(q.dispersion))

        # Physical raw moments can violate the joint lognormal assumption.
        # Preserve the measured mean and variance of temperature in that case.
        gas = Fluctuations(1.2, 1.8, 1.4)
        q = gas.line([.01, 10.], [1., 1.], temperature=2.)
        assert_allclose(q.temperature, 2.*1.4/1.2, rtol=1.e-5)

    def test_invalid_moments_and_tables(self):
        for args in ((.5,), (1., 1., 2.), (2., 1., 1., 1., 2.), (2., 2., 2., 1., 2.)):
            with self.assertRaises(ValueError):
                Fluctuations(*args)
        for t, r in (([0., 1.], [1., 1.]), ([1., 2.], [1.]), ([1., 2.], [1., -1.])):
            with self.assertRaises(ValueError):
                Fluctuations().line(t, r, temperature=1.)

    def test_extra_velocity_moments(self):
        rho = np.array([.7, 1.3, 1., .9])
        p = np.array([2., 3., 2., 4.])
        volume = np.array([.5, .4, .3, 1.2])
        v2 = np.array([3., 4., 2., 10.])
        gas = Fluctuations.from_samples(rho, p, speed2=v2, weight=volume)
        fast = Fluctuations.from_samples(rho, p, weight=v2*volume)
        T = (volume @ p) / (volume @ rho)
        sigma = np.sqrt(np.average(v2, weights=volume*rho))
        grid = np.geomspace(.01, 1.e3, 5001)
        # Absolute light and mean square speed of any quadratic response are fixed.
        weight = volume[:, None] * np.column_stack((rho**2, rho*p, p**2))
        power = weight.sum(0) * volume.sum() / (volume @ rho)**2
        for limit in (None, np.sqrt(v2.max()), 5.):
            lines = gas.line(grid, grid[:, None]**[0, 1, 2], temperature=T,
                             dispersion=sigma, speed_weighted=fast, speed_limit=limit)
            assert_allclose(lines.coefficient, power, rtol=2.e-6)
            assert_allclose(lines.dispersion**2, (v2 @ weight)/weight.sum(0), rtol=2.e-6)
        self.assertEqual(Fluctuations.from_samples(1.5e-25, 2.1e-10, speed2=0.,
                                                  weight=volume), Fluctuations())

    def test_speed_limit_resolves_separate_temperature_peaks(self):
        # Half the volume is at rest. Both signs of unit velocity
        # occur at the higher temperature. Select each peak with a narrow line.
        T = [1., 1., 4., 4.]
        v2 = [0., 0., 1., 1.]
        gas = Fluctuations.from_samples(1., T, speed2=v2)
        fast = Fluctuations.from_samples(1., T, weight=v2)
        grid = np.exp([-.01, 0., .01, np.log(4.)-.01, np.log(4.), np.log(4.)+.01])
        response = np.eye(6)[:, [1, 4]]
        options = dict(temperature=2.5, dispersion=np.sqrt(.5), speed_weighted=fast)
        self.assertGreater(gas.line(grid, response, **options).dispersion[1], 10.)
        line = gas.line(grid, response, **options, speed_limit=1.)
        assert_allclose(line.coefficient, [.5, .5], atol=1.e-12)
        assert_allclose(line.temperature, [1., 4.])
        assert_allclose(line.dispersion, [0., 1.])
        assert_allclose(line.coverage, 1.)
        for speed in (.1, .9, np.inf):
            with self.assertRaises(ValueError):
                gas.line(grid, response, **options, speed_limit=speed)

    def test_constant_speed_including_zero(self):
        gas = Fluctuations.polytrope(2.)
        for v in (0., 12.):
            q = gas.line([.01, 1.e3], [1., 1.], temperature=1.,
                         dispersion=v, speed_limit=v)
            assert_allclose(q.coefficient, 2.)
            assert_allclose(q.dispersion, v)
        # A semidefinite residual can assign light to gas of zero mass.
        with self.assertRaisesRegex(ValueError, "remaining light"):
            Fluctuations(2., 2., 2.).line([.5, 2.], [1., 1.], temperature=1.,
                                         dispersion=1., speed_limit=1., speed_weighted=Fluctuations())


class CompressiveLight(unittest.TestCase):
    def test_smooth_and_weak_limits(self):
        grid = [1., 3., 9.]
        for b in (0., 1.e-15, 1.e-9, 1.e-5):
            gas = Compression(b, .7)
            line = gas.line(grid, grid, temperature=3., dispersion=20.)
            assert_allclose(line.coefficient, 3.*(1.+5./3.*gas.variance))
            self.assertAlmostEqual(line.coverage, 1.)
        dark = Compression(0.).line(grid, grid, temperature=10.)
        self.assertEqual(dark.coefficient, 0.)
        self.assertTrue(np.isnan(dark.temperature))

    def test_analytic_moments(self):
        g = 2./3.
        for b in (5.e-5, 6.e-5, .02, .4, .9, 1.-1.e-12):
            gas = Compression(b, 1.)
            u = gas.variance
            line = gas.line([1.e-10, 100.], [1., 1.], temperature=1., dispersion=1.)
            assert_allclose(line.coefficient, 1.+u)
            assert_allclose(line.temperature, 1.+g*u/(1.+u))
            assert_allclose(line.dispersion**2, 1.-g*u/(1.+u))
            assert_allclose(line.coverage, 1.)

    def test_integrate_individual_emitter_speeds(self):
        # Exponential density of mean one gives a gamma shape of one.
        g, f = 2./3., .41
        grid = np.array([.1, .75, 1.4, 2.])
        response = [.2, 4., 7., .3]
        gas = Compression(1.-1./gamma(2.+g), f)
        assert_allclose(gas.variance, 1., rtol=2.e-12)
        q = gas.line(grid, np.column_stack([response, np.zeros(4)]),
                     temperature=gamma(2.+g), dispersion=1.)

        def total(s):
            def integrand(r):
                return r**s * np.exp(-r) * np.interp(r**g, grid, response)
            edges = grid**(1./g)
            return quad(integrand, edges[0], edges[-1], points=edges[1:-1])[0]

        light = total(2.)
        speed = 1.-f + f*total(2.-g)/gamma(2.-g)/light
        assert_allclose(q.coefficient, [light, 0.], rtol=2.e-12)
        assert_allclose(q.temperature[0], total(2.+g)/light, rtol=2.e-12)
        assert_allclose(q.dispersion[0]**2, speed, rtol=2.e-12)
        self.assertTrue(0. < q.coverage < 1.)
        self.assertTrue(np.isnan(q.dispersion[1]))

    def test_faint_hot_tail(self):
        # Under exponential density, the tail integral of r² has a closed form.
        T = gamma(8./3.)
        r = np.array([55., 58.])
        grid = r**(2./3.)
        q = Compression(1.-1./T).line(grid, [1., 1.], temperature=T)
        tail = np.exp(-r)*(r*r + 2.*r + 2.)
        assert_allclose(q.coefficient, tail[0]-tail[1], rtol=5.e-10, atol=0.)
        self.assertTrue(grid[0] < q.temperature < grid[1])

    def test_weak_cold_tail(self):
        gas = Compression(5.e-9, 1.)
        u, g = gas.variance, 2./3.
        sd = np.sqrt(u)

        # Integrate in density, r = 1 + sd*x, between -6 and -5 rms.
        def temp(x):
            return (1. - gas.recoverable)*(1. + sd*x)**g

        lo, hi = temp(-6.), temp(-5.)
        line = gas.line([lo, hi], [1., 0.], temperature=1., dispersion=1.)

        def light(x):
            d = sd*x
            pdf = np.exp((np.log1p(d)-d)/u - u/12.)/np.sqrt(2.*np.pi)
            return (1.+d)*pdf * (hi-temp(x))/(hi-lo)

        flux = quad(light, -6., -5.)[0]
        mean = quad(lambda x: light(x)*temp(x), -6., -5.)[0]/flux
        speed = quad(lambda x: light(x)*(1.+sd*x)**(-g), -6., -5.)[0]/flux
        # E[r**(1-g)] = 1 - g*(1-g)*u/2 + O(u²).
        speed /= 1. - g*(1.-g)*u/2.
        assert_allclose([line.coefficient, line.temperature, line.dispersion**2],
                        [flux, mean, speed], rtol=1.e-10, atol=0.)

    def test_narrow_ramp_at_mean(self):
        for b in (1.e-16, 5.56e-13):
            gas = Compression(b, 1.)
            hi = 1. + 2./3.*np.sqrt(gas.variance)
            line = gas.line([1., hi], [0., 1.], temperature=1., dispersion=1.e-170)
            self.assertTrue(1. < line.temperature < hi)
            self.assertTrue(1.e-170/np.sqrt(hi) < line.dispersion < 1.e-170)
            # In the weak limit the integral tends to phi(0)-phi(1).
            assert_allclose(line.coefficient, -np.expm1(-.5)/np.sqrt(2.*np.pi), rtol=1.e-6)

    def test_subnormal_and_dark_bands(self):
        gas = Compression(5.e-13, .5)
        grid = 1. + 2./3.*np.sqrt(gas.variance)*np.array([36.8, 37.8])
        response = [[1., 1.e-24, 1.e-50]]*2
        line = gas.line(grid, response, temperature=1., dispersion=1.)
        self.assertTrue(0. < line.coefficient[1] < np.finfo(float).tiny)
        self.assertTrue(grid[0] < line.temperature[1] < grid[1])
        assert_allclose(line.temperature[1], line.temperature[0], rtol=1.e-12)
        assert_allclose(line.dispersion[1], line.dispersion[0], rtol=1.e-12)
        self.assertEqual(line.coefficient[2], 0.)
        self.assertTrue(np.isnan(line.temperature[2]) and np.isnan(line.dispersion[2]))

    def test_bounds(self):
        for b, f in [(-.1, .5), (1., .1), (np.nan, 0.), (.1, 1.1)]:
            with self.assertRaises(ValueError):
                Compression(b, f)
