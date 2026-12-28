"""H₂ and moving grains compete for filtered light in a flared lobe."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from dust_inputs import plasma
from rincewind import dust, radhydro as rh
from rincewind.clouds import Clouds
from rincewind.geometry import Flared
from rincewind.radhydro import charge, coupling, irradiance, matter, rays, rotation
from rincewind.radiation.atoms import EV


def lobe(layers=1, euv=True):
    # Only H₂ and grains absorb. Partly ionized clouds also emit.
    net = plasma(np.array([12.4, 18.])*EV)
    net.bands[:, 0] = [1.e-14, euv*4.e-16]
    net.power[:, 0] = net.bands[:, 0] @ net.photon
    k = np.ones((1, 2, 2))*[1.e6, 8.e5]
    grains = dust.mixture(net, sizes=[1.e-5], optics=([1.e-5], .4*k, 2*k, k),
                          pe=0., cooling=0., sputter=0., sticking=0.)
    x = (net.electrons == 0.).astype(float)
    x[:2] = .9, .1
    clouds = Clouds(0., 0., 1.e29, 8.e9, f_mix=0., f_cool=0., c_drag=0.)
    model = rh.Medium(clouds=clouds, cloud_ions=tuple(x), layers=layers, implicit=True,
                      molecular=rh.Molecular(fraction=.6, efficiency=0.),
                      dust=grains, ambient_dust=1., scattering=True)
    R = 3.e18
    w = rh.Wind([0., R, 2.*R], R, net, medium=model, geometry=Flared(R, R), tube=4,
                photons=[1.e47, euv*1.e45], background=[1.e6, euv*1.e4],
                screen=np.full((2, 2), .01/R), field_tol=1.e-10)
    x[:2] = 0., 1.
    return w, w.initial(.5, 1.e6, 1.e8, ions=x, clouds=rh.CloudSeed(2.e-23, 6.e7, 100.))


def dense(p, eta, extinction, scatter, born, opacity, beta):
    """Solve for isotropic sources in all phases at once, separately per subgroup."""
    sub = p.medium.molecular
    volume = np.asarray(p.grid.volume)[:, None, None]
    stars, sky = map(sub.split, (p.history[1][0, 2:], p.background))

    def sweep(q, primary=False):
        beam, _ = coupling.transport(p.grid, p.chords, opacity, primary*stars,
                                     (eta*q).sum(1), primary*sky)
        J = eta*np.asarray(beam.path)[:, None]/volume + (1.-eta)*q/extinction
        H = eta*np.asarray(beam.radial)[:, None]/volume
        return J, H

    def source(q, primary=False):
        J, H = sweep(q, primary)
        return (scatter*(J-beta*H)).reshape(-1, len(stars)).T

    eye = np.eye(np.prod(born.shape[:2]))
    kernel = np.stack([source(col.reshape(*born.shape[:2], 1)) for col in eye], axis=-1)
    extra = np.linalg.solve(eye-kernel, source(born, True)[..., None])
    return sweep(born + extra[..., 0].T.reshape(born.shape), True)


class MolecularScattering(unittest.TestCase):
    def test_independent_subgroup_solution(self):
        w, start = lobe()
        p, model = w.inputs, w.options.medium
        net, g, sub = p.plasma, p.grid, p.medium.molecular
        a = matter.phases(g, start.U, start.ions, start.medium, model.layers)
        y = matter.fractions(net, a)
        ne, T = matter.thermal(net, a, y)
        fixed = irradiance.optics(p, model, a, start.medium)
        field = irradiance.field(p, w.options, g, p.chords, a, start.medium, fixed, 0.,
                                 p.history[1][0, 2:], None, y.reshape(-1, len(net.weight)),
                                 ne.ravel(), charge.interval(net.logT, T.ravel()))
        self.assertLessEqual(field.scattering.error, w.options.field_tol)

        # Analytic disk-averaged exposure in each uniform spherical cloud.
        grain, vol, d, _, _ = fixed
        area = np.asarray(grain)[..., sub.parent]
        scatter = area/.4
        N = np.asarray(a.mass[..., None]*y*net.weight)
        extinction = area+scatter+N[..., -1:]*np.asarray(sub.sigma)
        tau = extinction[:, 1]*np.asarray(d[0, :, None]/vol[0])
        eta = np.ones_like(extinction)
        eta[:, 1] = 1.5/tau*(1.-2.*(1.-(1.+tau)*np.exp(-tau))/tau**2)
        opacity = (eta*extinction).sum(1)/np.asarray(g.volume)[:, None]+p.screen[:, sub.parent]
        born = np.asarray(sub.split(N[..., :1]*ne[..., None]*net.bands[0, 0]))
        self.assertGreater(born[:, 1].sum(), 0.)
        args = p, eta, extinction, scatter, born, opacity
        number, _ = dense(*args, 0.)
        beta = np.asarray(a.velocity)[..., None]/rays.C
        energy, radial = dense(*args, beta)
        photon = np.asarray(net.photon[sub.parent])
        force = radial*photon/rays.C
        intercepted = ((extinction-scatter)*number).sum((0, 1))
        assert_allclose(field.photons[2], sub.join(intercepted, 2), rtol=1.e-9)
        assert_allclose(field.flux, sub.join(number, 2).reshape(-1, 2), rtol=1.e-9)
        assert_allclose(field.dust_power, sub.join(area*energy*photon, 2), rtol=1.e-9)
        assert_allclose(field.dust_force, (area*force).sum(-1), rtol=1.e-9)
        assert_allclose(field.force, (extinction*force).sum(-1).ravel(), rtol=1.e-9)
        assert_allclose(field.scattering.work, (scatter*radial*beta) @ photon, rtol=1.e-9)
        # The axial momentum ledger includes the stationary screen.
        deposited = (opacity*radial[:, 0]*g.volume[:, None]).sum(0)
        assert_allclose(field.light_boundary[4], sub.join(deposited, 2), rtol=1.e-9)
        rates = sub.join(number*sub.sigma, 2).reshape(-1, 2)
        power = sub.join(energy*photon*sub.sigma, 2).reshape(-1, 2)
        assert_allclose(field.h2[:, :2], rates, rtol=1.e-9)
        assert_allclose(field.h2[:, 2:4], power, rtol=1.e-9)
        assert_allclose(field.h2[:, 4], sub.join(force*sub.sigma, 2)[..., 0].ravel(), rtol=1.e-9)
        self.assertGreater(abs(power/(rates*net.photon)-1.).max(), 1.e-6)

        # Trace the scattered photon source up the axis of the lobe.
        view = dict(view=rh.CircularLobe(0.), transmission=True)
        fine = rh.intensity(w, start, (0., 0.), subgroups=True, **view)
        coarse = rh.intensity(w, start, (0., 0.), **view)
        depth = np.diff(g.edge)[:, None]*opacity
        glow = (eta*scatter*number).sum(1)/(4.*np.pi*g.volume[:, None])
        emit = glow*(-np.expm1(-depth))/opacity
        assert_allclose(fine["scattered"][0], emit[0]*np.exp(-depth[1])+emit[1], rtol=1.e-9)
        assert_allclose(fine["transmission"][0], np.exp(-depth.sum(0)), rtol=1.e-12)
        for name, values in fine.items():
            weight = sub.weight if name == "transmission" else 1.
            assert_allclose(coarse[name], sub.join(weight*values, 2), rtol=1.e-12)

    def test_lw_heat_and_work_in_moving_layers(self):
        w, start = lobe(layers=2, euv=False)
        s = w.advance(start, 1.e6)
        t = w.transfers(s)
        absorbed = t["h2_absorbed"].sum()
        pumped = t["h2_pumped"].sum()
        self.assertGreater(abs(absorbed/(12.4*EV*pumped)-1.), 1.e-6)
        assert_allclose(t["h2_lw"].sum(), .12*pumped, rtol=1.e-9)
        assert_allclose(s.energy[1], absorbed+t["dust_absorbed"]+t["scattering_work"], rtol=1.e-12)
        heat = absorbed-(t["h2_emitted"]-t["h2_cooling"]+t["h2_lw_work"]).sum()
        assert_allclose(heat, .12*pumped*(rotation.D0+.4*EV), rtol=1.e-9)
        r = w.residuals(s)
        scale = s.photons[0] @ w.inputs.plasma.photon
        assert_allclose(r["energy"]/s.initial[2], 0., atol=2.e-12)
        assert_allclose(r["photons"]/s.photons[0, 0], 0., atol=2.e-12)
        assert_allclose(r["light_energy"]/scale, 0., atol=2.e-12)
        assert_allclose(r["light_momentum"]*rays.C/scale, 0., atol=2.e-12)
