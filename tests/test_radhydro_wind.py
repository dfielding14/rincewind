"""End-to-end tests of the spherical gas, light and ion inventories."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jax
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rincewind.radhydro import AdvanceError, Wind, columns, hydrogen, intensity, plasma
from rincewind.radhydro import coupling, gas, material, rays
from rincewind.radiation.atoms import EV, K_B


def absorber(energy=13.6, alpha=0.):
    """Pure hydrogen. Optional recombinations emit below the modeled band."""
    rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=[2., 8.],
                 energy=[energy], threshold=[13.6, 0.], sigma=[[1.e-18], [0.]],
                 impact=np.zeros((2, 2)), recombination=[[0., alpha], [0., alpha]])
    emission = np.zeros((2, 2, 2))
    emission[:, 1, -1] = alpha*13.6*EV
    return plasma(rates, emission)


RADII = np.linspace(0., 3.e18, 7)


class RadiationHydrodynamics(unittest.TestCase):
    def check_budget(self, wind, state):
        residual = wind.residuals(state)
        scale = np.asarray(state.initial + state.source)
        self.assertLess(abs(residual["mass"])/scale[0], 5.e-12)
        self.assertLess(abs(residual["wind"])/scale[0], 5.e-12)
        self.assertLess(abs(residual["momentum"])/np.sqrt(scale[0]*scale[2]), 5.e-12)
        self.assertLess(abs(residual["energy"])/(scale[2]+scale[4]), 5.e-12)
        light = state.photons.sum(axis=0)+1.
        assert_allclose(residual["photons"]/light, 0., atol=5.e-12)

    def test_photons_at_the_edge_do_not_heat(self):
        wind = Wind(RADII, 1.e18, absorber(), photons=1.e48, field_tol=1.e-10)
        s = wind.advance(wind.initial(10., 1.e4, ions=[1., 0.]), 1.e8)
        q = wind.profile(s)
        self.assertGreater(q["fractions"][0, 1], .9)
        # Ionization increases the number of particles, lowering T even
        # at fixed pressure. Radiation momentum drives a small flow.
        assert_allclose(q["pressure"], 10.*1.e4*K_B, rtol=2.e-6)
        self.assertLess(q["temperature"][0], .53e4)
        self.assertGreater(float(s.energy[2]), 0.)
        self.check_budget(wind, s)

    def test_excess_energy_heats_and_accelerates(self):
        wind = Wind(RADII, 1.e18, absorber(30.), photons=1.e48, field_tol=1.e-10)
        start = wind.initial(10., 1.e4, ions=[1., 0.])
        s = wind.advance(start, 1.e8)
        heat = s.U[:, 2].sum()-start.U[:, 2].sum()+s.out[2]
        assert_allclose(heat, 16.4*EV*s.photons[2, 0], rtol=5.e-8)
        q = wind.profile(s)
        self.assertGreater(q["temperature"][0], 5.e4)
        self.assertGreater(q["velocity"].max(), 0.)
        self.check_budget(wind, s)

    def test_opaque_shell_loses_one_atom_per_absorbed_photon(self):
        # Fully ionized source, one partially neutral shell. All stars
        # illuminate the same annulus. Check the nonlinear chemistry
        # step before the shell can move or change its column density.
        edges = [0., 1.e17, 1.e18]
        w = Wind(edges, edges[1], absorber(), annuli=edges, field_tol=1.e-8)
        p = w.inputs
        tau = 1.e4
        neutral = tau / (p.chords.length[1, 0]*p.plasma.sigma[0, 0])
        s = w.initial([1., neutral/.01], 1.e4, ions=[[0., 1.], [.01, .99]])
        rho, _, pressure, _ = gas.primitive_gas(p.grid, s.U).T
        x = s.ions / s.U[:, :1]
        dt = 1.e8
        solve = jax.jit(coupling.illuminated, static_argnames=("options",))
        for photons_per_atom in (.8, 1., 1.5):
            stars = np.array([photons_per_atom*neutral*p.grid.volume[1]/dt])
            y, _, error, _ = solve(p.grid, p.plasma, p.chords, w.options,
                                    rho, pressure, x, s.flux, dt, stars, p.background)
            remaining = float(y[1, 0]/x[1, 0])
            absorbed = photons_per_atom * -np.expm1(-tau*remaining)
            self.assertLessEqual(error, w.options.field_tol)
            assert_allclose(1.-remaining, absorbed, rtol=1.e-8)

    def test_opaque_distributed_source_stays_in_balance(self):
        # Light originating *inside* a thick source responds differently
        # to opacity than incident light. Perturb a known equilibrium.
        n, neutral, alpha = 100., .005, 2.6e-13
        radius = 4./(n*neutral*1.e-18)
        edges = [0., radius, 2.*radius]
        w = Wind(edges, radius, absorber(alpha=alpha), annuli=edges)
        p = w.inputs
        s = w.initial([n, 1.e-13], 1.e4, ions=[[neutral, 1.-neutral], [0., 1.]])
        rho, _, pressure, _ = gas.primitive_gas(p.grid, s.U).T
        x = s.ions/s.U[:, :1]
        k = (x*p.plasma.weight*rho[:, None]) @ p.plasma.sigma
        unit = coupling.rays.transport(p.chords, k, p.grid.source[:, None], p.background)
        flux = unit.path/p.grid.volume[:, None]
        rec = n*(1.-neutral)*alpha
        stars = rec*(1.-neutral)/(neutral*1.e-18*flux[0])
        solve = jax.jit(coupling.illuminated, static_argnames=("options",))
        y, _, error, _ = solve(p.grid, p.plasma, p.chords, w.options, rho, pressure,
                                x, flux*stars*1.00001, .1/rec, stars, p.background)
        self.assertLessEqual(error, w.options.field_tol)
        assert_allclose(y[0, 0], neutral, rtol=1.e-6)

    def test_material_surface_protects_injected_mass(self):
        k = 8
        edges = np.linspace(0., 5.e18, 5*k+1)
        w = Wind(edges, 1.e18, absorber(15.), material_face=k,
                 focus=(1.05e18, 1.45e18, 4.), annuli=8, photons=3.e47,
                 power=1.e36, mass=1.e20, injected=[0., 1.])
        start = w.initial(100., 1.e4, ions=[1., 0.])
        middle = w.advance(start, 1.e11)
        end = w.advance(middle, 3.e11)
        g = w.grid(end)
        self.assertGreater(float(end.contact_radius), 1.45e18)
        assert_allclose(g.edge[k], end.contact_radius)
        dx = np.diff(g.edge)
        assert_allclose(dx[-1]/dx[k], 4.)
        # The enclosed mass can change only by injection.
        delta = np.sum(end.U[:k, 0])-np.sum(start.U[:k, 0])
        assert_allclose(delta, end.source[0], rtol=1.e-10)
        assert_array_equal(end.U[k:, 3], 0.)
        self.check_budget(w, end)
        q = w.profile(end)
        assert_allclose(q["radius"], g.center)
        assert_allclose(columns(w, end, [0.]).sum(), 2*dx @ q["nH"])
        self.assertGreater(float(intensity(w, end, [0.])["stars"][0, 0]), 0.)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"moving.npz"
            w.save(middle, path)
            restarted = w.advance(w.resume(path), 3.e11)
            assert_array_equal(end.contact_radius, restarted.contact_radius)
            assert_array_equal(end.U, restarted.U)
            assert_array_equal(end.ions, restarted.ions)
            assert_array_equal(end.photons, restarted.photons)

    def test_material_waves_meet_on_both_sides(self):
        from rincewind.radhydro import riemann

        # Manufacture two shocks, two rarefactions and a mixed pair.
        target = np.array([5., .5, 2.])
        def state(density, pressure, sign):
            c = np.sqrt((5./3.)*pressure/density)
            shock = (target-pressure)*np.sqrt(.75/density/(target+pressure/4.))
            rare = 3.*c*((target/pressure)**.2-1.)
            speed = 7. + sign*np.where(target > pressure, shock, rare)
            return np.column_stack((np.full(3, density), speed, np.full(3, pressure)))
        left = state(.0001, 1., 1.)
        right = state(100., 3., -1.)
        p, v = riemann.star(left, right)
        assert_allclose(p, target, rtol=1.e-12)
        assert_allclose(v, 7., rtol=1.e-12)

        # c = 1 on each side. The vacuum threshold is a separation of 6.
        a, b = np.array([1., -3., .6]), np.array([1., 3., .6])
        p, _ = riemann.star(a, b)
        assert_array_equal(p, 0.)
        b[1] -= 6.*2.**-24
        p, _ = riemann.star(a, b)
        assert_allclose(p, .6 * (2.**-24)**5, rtol=1.e-7, atol=0.)

    def test_swept_cells_keep_mass_as_they_compress(self):
        k, count = 9, 12
        edges = np.linspace(0., 5.e18, 41)
        w = Wind(edges, 1.e18, absorber(15.), material_face=k,
                 material_cells=count, power=1.e36, mass=1.e20, injected=[0., 1.],
                 light_travel=True, annuli=8, photons=3.e47,
                 focus=(1.15e18, 1.45e18, 4.),
                 potential=lambda r: 1.e11*np.log1p(r/1.e18))
        start = w.initial(100., 1.e4, ions=[1., 0.])
        assert_allclose(w.grid(start).edge, edges, rtol=1.e-14)
        middle = w.advance(start, 1.e11)
        end = w.advance(middle, 3.e11)
        g = w.grid(end)
        assert_array_equal(g.edge[k+1:k+1+count], end.layer_edges)
        swept = slice(k, k+count)
        dx = np.diff(g.edge)
        self.assertLess(dx[swept].min(), .5*(edges[1]-edges[0]))
        assert_allclose(dx[-1]/dx[k+count], 4.)
        assert_array_equal(end.U[swept, 0], start.U[swept, 0])
        assert_array_equal(end.U[swept, 3], 0.)
        self.check_budget(w, end)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"shell.npz"
            w.save(middle, path)
            final = w.advance(w.resume(path), 3.e11)
            for field in ("contact_radius", "layer_edges", "U", "ions", "photons"):
                assert_array_equal(getattr(final, field), getattr(end, field))
            for a, b in zip(final.stored, end.stored):
                assert_array_equal(a, b)

    def test_invalid_material_layers(self):
        for k, count in [(None, 1), (2, 4), (2, -1), (2, 1.5), (2, True)]:
            with self.assertRaisesRegex(ValueError, "material"):
                Wind(RADII, 1.e18, absorber(), material_face=k, material_cells=count)

    def test_material_grid_potential_and_initial_geometry(self):
        potential = lambda r: 1.e11*np.log1p(r/1.e18)
        w = Wind(RADII, 1.e18, absorber(), material_face=3,
                 mode="cie", potential=potential)
        start = w.initial(1., 1.e4)
        assert_allclose(w.grid(start).edge, RADII, rtol=1.e-14)
        end = w.advance(start, 1.e11)
        self.assertLess(float(end.contact_radius), 1.5e18)
        g = w.grid(end)
        assert_allclose(g.phi, potential(g.center), rtol=1.e-6)
        self.check_budget(w, end)

    def test_material_splits_starlight_at_the_source_edge(self):
        sky = [0, 10**18, 2*10**18, 3*10**18]  # Products overflow int64.
        wind = Wind(RADII, 1.e18, absorber(), material_face=2, annuli=sky, photons=1.e47)
        s = wind.initial(1., 1.e4, ions=[0., 1.])
        mesh = wind.inputs.mesh
        for radius in [1.e18, np.nextafter(1.e18, np.inf), 2.2e18]:
            state = s._replace(contact_radius=radius)
            g = wind.grid(state)
            part = rays.split(g, mesh.source)
            path = rays.geometry(part.edge, mesh.annuli)
            assert_allclose(2*path.length @ path.area, part.fraction*g.volume[part.parent],
                            rtol=1.e-13, atol=1.e-14*float(g.volume.max()))
            self.assertTrue(np.all((path.radial >= 0.) & (path.radial <= path.length)))
            # No ray outside the source disk can see stars.
            total = (part.stars[:, None]*path.fraction).sum(axis=0)
            assert_allclose(total, [.5, 0., 0.])
            light = intensity(wind, state, [0., 1.01e18])["stars"]
            assert_allclose(light[0], 3.e47/(8*np.pi**2*1.e36))
            assert_array_equal(light[1], 0.)

    def test_material_surface_in_two_rarefactions(self):
        # Both gases move away from the face at their initial sound speed.
        c = np.sqrt(5./3.)
        states = np.array([[1., -c, 1.], [1., c, 1.]])
        p, v = material.contact(states, states, 1)
        assert_allclose(p, (2./3.)**5)
        assert_allclose(v, 0., atol=1.e-14)

    def test_material_gravity_in_a_cold_retreat(self):
        wind = Wind(RADII+1.e18, 2.e18, absorber(), material_face=2,
                    potential=lambda r: 1.e13*np.log(r/1.e18))
        dt = 1.e6
        s = wind.initial(1., 100., -1.e8, ions=[1., 0.])
        g = wind.grid(s)
        h, F, force, valid = material.stage(wind.inputs.mesh, g, s.U, dt)
        self.assertTrue(valid)
        mass = s.U[:, 0] + dt*(F[:-1, 0]-F[1:, 0])
        potential_flux = F[:, 0]*g.face_phi
        work = -np.diff(potential_flux) - (mass*h.phi-s.U[:, 0]*g.phi)/dt
        pressure = gas.reconstruct(g, s.U)[2]
        assert_allclose((-1.e8*(force-pressure))[1:-1], work[1:-1], rtol=1.e-8)

    def test_no_injection_when_the_clock_cannot_advance(self):
        age = 1.e14
        w = Wind(RADII, 1.e18, absorber(), mode="cie", mass=1.e20,
                 max_step=.4*np.spacing(age))
        s = w.initial(1., 1.e4, time=age)
        with self.assertRaises(AdvanceError) as stopped:
            w.advance(s, age+1., limit=8)
        result = stopped.exception.state
        self.assertEqual(float(result.time), age)
        self.assertEqual(int(result.steps), 0)
        assert_array_equal(result.U, s.U)
        assert_array_equal(result.source, s.source)

    def test_material_rejects_large_swept_volumes(self):
        edges = 1.e18*np.r_[np.linspace(0., 1.1, 13)[:-1], np.linspace(1.1, 3.1, 22)]
        w = Wind(edges, 1.e18, absorber(), mode="cie", material_face=12,
                 focus=(edges[12], edges[12]+1.e16, 2.))
        i = np.arange(len(edges)-1)
        n = 1.+.02*np.sin(3.*i)
        v = np.where(abs(i+.5-12)<4., 4.5e5, 0.)
        s = w.initial(n, 1.e4/n, v, ions=[1., 0.])
        end = w.advance(s, 3.e10)
        self.assertGreater(int(end.rejected), 0)
        self.assertLess(np.max(abs(w.profile(end)["nH"][20:]-1.)), .021)
        self.check_budget(w, end)

    def test_photons_stay_on_their_rays_when_faces_move(self):
        sky = np.array([0., .1, .7, .99, 1., 3.])
        # A coincident pair of faces arises when the source ends at a gas face.
        x = np.array([.1, .2, .5, 1., 1., 2., 3.])
        y = np.array([.1, .9, 1., 1.1, 1.2, 1.4, 3.])
        def counts(edge):
            return rays.isotropic(rays.geometry(edge, sky, np), np.array([2., 5.]))

        for old, new in ((x, y), (y, x), (x, x)):
            initial = counts(old)
            moved = rays.remap(initial, old, new, sky)
            for a, b in zip(moved, counts(new)):
                assert_allclose(a, b, rtol=1.e-12, atol=1.e-24)
            # A nonuniform field must conserve each direction and group.
            beam = np.arange(len(old)-1)[:, None, None]
            source = initial[0]*beam, initial[1]*beam[::-1], initial[2]
            target = rays.remap(source, old, new, sky)
            for a, b in zip(source, target):
                self.assertTrue(np.all(b >= 0.))
                assert_allclose(a.sum(axis=0), b.sum(axis=0), rtol=2.e-14)

    def test_moving_gas_can_store_and_restart_a_light_pulse(self):
        w = Wind(RADII, 1.e18, absorber(20.), material_face=2, light_travel=True,
                 age=[0., 1.e7, 2.e7], photons=[[0.], [1.e44], [0.]], background=1.)
        s = w.initial(1., 1.e5, velocity=1.e7, ions=[1., 0.])
        middle = w.advance(s, 1.e7)
        self.assertGreater(float(middle.contact_radius), float(s.contact_radius))
        self.assertGreater(float(rays.inventory(middle.stored)[0]), 1.e49)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"pulse.npz"
            w.save(middle, path)
            resumed = w.advance(w.resume(path), 1.e10)
        end = w.advance(middle, 1.e10)
        self.check_budget(w, end)
        for a, b in zip(resumed.stored, end.stored):
            assert_array_equal(a, b)
        assert_array_equal(resumed.U, end.U)

    def test_material_grid_limits(self):
        for options in (dict(material_face=0), dict(material_face=1),
                        dict(material_face=6), dict(focus=(1.e18, 2.e18, 3.)),
                        dict(material_face=2, focus=(1.e18, 2.e18, .5)),
                        dict(material_face=2, screen=np.zeros((6, 1)))):
            with self.assertRaises(ValueError):
                Wind(RADII, 1.e18, absorber(), **options)

    def test_temperature_floor_supplies_measurable_heat(self):
        w = Wind(RADII, 1.e18, absorber(), mode="cie", temperature_floor=1.e3,
                 cie_curve=([100., 1.e4], [1.e-22, 1.e-22]))
        with self.assertRaisesRegex(ValueError, "colder"):
            w.initial(2., 900.)
        s = w.advance(w.initial(2., 1.e3, ions=[1., 0.]), 1.e9)
        assert_allclose(w.profile(s)["temperature"], 1.e3, rtol=1.e-12)
        self.assertGreater(float(s.floor_heat), 0.)
        assert_allclose(s.floor_heat, s.energy[0], rtol=1.e-12)
        assert_allclose(s.source[2], 0.)
        self.check_budget(w, s)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cold.npz"
            w.save(s, path)
            assert_array_equal(w.resume(path).floor_heat, s.floor_heat)

    def test_restart_detects_changes_in_dust_and_radiation(self):
        net = absorber()
        wind = Wind(RADII, 1.e18, net)
        read = Path.read_bytes
        with TemporaryDirectory() as folder:
            path = Path(folder)/"run.npz"
            wind.save(wind.initial(1., 1.e4), path)
            for module in ("dust/change.py", "radiation/clouds.py"):
                def changed(file):
                    return read(file) + (b"\n" if file.as_posix().endswith(module) else b"")

                with patch.object(Path, "read_bytes", changed):
                    with self.assertRaisesRegex(ValueError, "same solver"):
                        Wind(RADII, 1.e18, net).resume(path)

    def test_short_pulse_is_resolved_and_restartable(self):
        # The gas crossing time exceeds the entire pulse.
        def setup(stars):
            return Wind(RADII, 1.e18, absorber(20.), age=[0., 1.e7, 2.e7],
                        photons=[[0.], [stars], [0.]], light_travel=True, max_step=1.e7)

        wind = setup(1.e46)
        before = wind.advance(wind.initial(1., 1.e4), 2.e7)
        assert_allclose(before.photons[0], 1.e53)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"wind.npz"
            wind.save(before, path)
            recovered = wind.resume(path)
            with self.assertRaisesRegex(ValueError, "setup"):
                setup(1.e47).resume(path)
        direct = wind.advance(before, 3.e8)
        resumed = wind.advance(recovered, 3.e8)
        for a, b in zip(jax.tree_util.tree_leaves(direct), jax.tree_util.tree_leaves(resumed)):
            assert_array_equal(a, b)
        self.assertGreater(float(direct.photons[2, 0]), float(before.photons[2, 0]))
        self.check_budget(wind, direct)

    def test_passive_screen_absorption_is_separate(self):
        wind = Wind(RADII, 1.e18, absorber(20.), photons=1.e44,
                    screen=np.full((6, 1), 1.e-16))
        start = wind.initial(1., 1.e4, ions=[1., 0.])
        end = wind.advance(start, 1.e7)
        self.assertGreater(float(end.shielded[0]), .98*1.e51)
        assert_allclose(end.energy[1], 20*EV*end.photons[2, 0], rtol=1.e-13)
        self.check_budget(wind, end)

    def test_background_and_distributed_light_on_pencil_beams(self):
        R = RADII[-1]
        photons = 1.e45
        wind = Wind(RADII, R, absorber(20.), photons=photons, background=.1)
        state = wind.initial(.3, 1.e4, ions=[1., 0.])
        b = np.array([0., .5*R, R, 2*R])
        chord = 2*np.sqrt(np.maximum(0., R**2-b**2))
        k = .3e-18
        assert_allclose(columns(wind, state, b)[:, 0], .3*chord)
        measured = intensity(wind, state, b)
        assert_allclose(measured["wind"], 0.)
        assert_allclose(measured["background"][:, 0], .1*np.exp(-k*chord))
        source = photons/(4*np.pi*wind.inputs.grid.volume.sum())
        assert_allclose(measured["stars"][:, 0], source*(-np.expm1(-k*chord))/k)

    def test_curve_units(self):
        wind = Wind(RADII, 1.e18, hydrogen(), mode="cie",
                    cie_curve=([1.e4, 1.e7], [2.e-22, 2.e-22]))
        rho, stop = 4., 1.e9
        s = wind.advance(wind.initial(rho, 1.e6), stop)
        expected = 4*np.pi/3*RADII[-1]**3 * rho**2 * 2.e-22 * stop
        assert_allclose(s.energy[0], expected, rtol=1.e-12)
        assert_allclose(s.photons, 0.)
        self.assertLess(wind.profile(s)["temperature"].max(), 1.e6)
        self.check_budget(wind, s)

    def test_wind_photons_ionize_outer_gas(self):
        net = hydrogen([14., 17., 30., 60.])
        results = []
        for on in [False, True]:
            wind = Wind(RADII, 1.e18, net, self_light=on)
            initial = wind.initial(10., [1.e6, 1.e6, 8.e3, 8.e3, 8.e3, 8.e3])
            s = wind.advance(initial, 1.e8)
            q = wind.profile(s)
            self.check_budget(wind, s)
            self.assertEqual(np.any(q["flux"] > 0.), on)
            results.append(q["fractions"][3, 1])
        self.assertGreater(results[1], results[0])

    def test_injection_separates_momentum_and_kinetic_power(self):
        for moving in (False, True):
            wind = Wind(RADII, 1.e18, absorber(), mass=1.e20, power=1.e34,
                        injected=[0., 1.], comoving=moving)
            v = 5.e6
            start = wind.initial(1., 1.e6, v, ions=[1., 0.])
            s = wind.advance(start, 1.e5)
            assert_allclose(s.source[0], 1.e25)
            self.assertGreater(float(s.source[4]), 0.)
            if moving:
                assert_allclose(s.boost, 1.e25*np.array([v, .5*v**2]), rtol=1.e-4)
            else:
                assert_array_equal(s.boost, [0., 0.])
            self.check_budget(wind, s)

    def test_cold_supersonic_gravity_matches_energy_flux(self):
        edges = RADII + 1.e18
        wind = Wind(edges, 2.e18, absorber(), potential=lambda r: 1.e13*np.log(r/1.e18))
        grid = wind.inputs.grid
        v = 1.e8
        state = wind.initial(1., 100., v, ions=[1., 0.])
        flux, source = gas.fluxes(grid, state.U)
        pressure = wind.profile(state)["pressure"]
        gravity = source - pressure*np.diff(grid.area)
        work = (flux[:-1, 0]*(grid.face_phi[:-1]-grid.phi)
                - flux[1:, 0]*(grid.face_phi[1:]-grid.phi))
        assert_allclose(v*gravity[1:-1], work[1:-1], rtol=1.e-8)

    def test_invalid_options(self):
        for options in [dict(mode="cie", photons=1.), dict(age=[1., 1.]),
                        dict(mode="pie", light_travel=True), dict(max_step=0.),
                        dict(mode="nei", cie_curve=([1., 2.], [1., 1.])),
                        dict(injected=[1., .2])]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                Wind(RADII, 1.e18, absorber(), **options)

    def test_photoionization_equilibrium_is_instantaneous(self):
        # With photoionization and no recombination the equilibrium
        # gas is fully ionized, even with a tiny photon supply.
        for mode in ("pie", "nei"):
            wind = Wind(RADII, 1.e18, absorber(), mode=mode, annuli=8, photons=1.e36)
            state = wind.initial(1., 1.e4, ions=[1., 0.])
            final = wind.advance(state, 1.e6)
            ionized = wind.profile(final)["fractions"][:, 1]
            if mode == "pie":
                assert_allclose(ionized, 1.)
                self.assertGreater(float(final.energy[4]), 0.)
            else:
                self.assertLess(ionized.max(), 1.e-10)
                self.assertEqual(float(final.energy[4]), 0.)
            self.check_budget(wind, final)

    def test_recover_last_accepted_step(self):
        wind = Wind(RADII, 1.e18, absorber(), max_step=1.e4)
        start = wind.initial(1., 8000.)
        with self.assertRaisesRegex(AdvanceError, "Step limit") as context:
            wind.advance(start, 4.e4, limit=2)
        midway = context.exception.state
        self.assertEqual(float(midway.time), 2.e4)
        continued = wind.advance(midway, 4.e4)
        whole = wind.advance(start, 4.e4)
        assert_array_equal(continued.U, whole.U)

    def test_stretching_length_and_time_preserves_ionic_columns(self):
        # At fixed temperature, n -> n/a and r -> a*r preserve optical
        # depths. Binary reaction times and flow times both grow by a.
        net = hydrogen()

        def stretch(a):
            w = Wind(a*RADII, a*1.e18, net, mass=a*4.e19, power=a*2.e33,
                     photons=a*1.e41, background=5.e3/a, light_travel=True)
            initial = w.initial(2./a, 1.e4, ions=[.3, .7])
            s = w.advance(initial, a*1.e10)
            self.check_budget(w, s)
            q = w.profile(s)
            return (q["temperature"], a*q["pressure"], q["velocity"],
                    columns(w, s, a*np.array([0., 1.e18])))

        for original, larger in zip(stretch(1.), stretch(1.7)):
            assert_allclose(larger, original, rtol=1.e-8)
