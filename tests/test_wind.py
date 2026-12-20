import jax.numpy as jnp
import numpy as np
import pytest

from movingmesh.physics import GAMMA, Cooling, conduct, cooling_flow, potential
from movingmesh.radial import centers, primitives, rate, stage, volumes
from movingmesh.riemann import conserved
from movingmesh.wind import contact_law, mesh, simulate


def test_cooling_crosses_breaks_and_stops_at_cutoff():
    # From 4 to 2, Lambda = T. Below 2, Lambda = 2.
    cooling = Cooling([1., 2., 4.], [2., 2., 4.])
    t = jnp.array([4., 4., 1., .5])
    dt = (np.log(2) + .25) / (GAMMA - 1)
    actual = cooling.cooled(t, jnp.array([1., 10., 1., 1.]), dt)
    np.testing.assert_allclose(actual, [1.5, 1., 1., .5], atol=1.e-13)
    square = Cooling.power_law(2., 2., .1)
    np.testing.assert_allclose(square.cooled(t, jnp.ones_like(t), .15), t/(1+.2*t))
    with pytest.raises(ValueError):
        Cooling([1., 1., 2.], [1., 2., 3.])


def test_stiff_conduction_conserves_heat_and_respects_insulation():
    edges = jnp.array([.1, .2, .4, .8, .9, 1.])
    r = centers(edges)
    mass = volumes(edges)
    t = jnp.array([5., 1., 1., 2., 4.])
    v = jnp.arange(5.)
    def kappa(temp, speed, radius):
        return jnp.where(speed == 2., 0., temp + speed + radius)
    new = conduct(t, v, mass, edges, r, 100., kappa)
    np.testing.assert_allclose(mass @ new, mass @ t, rtol=1.e-10)
    np.testing.assert_allclose(mass[:2] @ new[:2], mass[:2] @ t[:2], rtol=1.e-10)
    assert 1. < new[0] < 5. and new[2] == pytest.approx(1.) and 2. < new[-1] < 4.
    uniform = conduct(jnp.ones_like(t), v, mass, edges, r, .5, 1.)
    np.testing.assert_allclose(uniform, 1., atol=1.e-13)


def test_truncated_potential_and_steady_flow():
    vc, mdot, rt = 1., .003, 3.
    np.testing.assert_allclose(potential(jnp.array([rt/np.e, rt, 2*rt]), vc, rt), [-2., -1., -.5])
    cooling = Cooling.power_law(3., -.5, .0025)
    profile, _ = cooling_flow(.01, rt, vc, mdot, cooling)
    r = np.geomspace(.01, rt, 4097)
    rho, v, p = profile(r).T
    np.testing.assert_allclose(4*np.pi*r**2*rho*v, -mdot, rtol=1.e-13)
    assert np.all(v**2 < GAMMA*p/rho)
    def derivative(f):
        return np.gradient(f, np.log(r), edge_order=2)
    np.testing.assert_allclose(v*derivative(v) + derivative(p)/rho, -vc**2, atol=3.e-6)
    np.testing.assert_allclose(v*derivative(np.log(p/rho**GAMMA)),
                               -(GAMMA-1)*r*rho**2*cooling(p/rho)/p, atol=3.e-7)
    assert p[-1]/rho[-1] == pytest.approx(2*vc**2/3)
    assert abs(derivative(np.log(p/rho))[0]) < 1.e-6


def test_hydrostatic_balance_and_swept_volume():
    x = mesh(48, .01, .04, 1., .5)
    r = centers(x)
    rho = jnp.exp(-potential(r, 1., 1.))
    halo = jnp.column_stack((rho, 0*r, rho, 0*r))
    rhs, _, _ = rate(halo, x, 4*jnp.pi*x**2, jnp.zeros_like(x), 1., None)
    np.testing.assert_allclose(rhs, 0., atol=1.e-12)
    xn = mesh(48, .01, .04, 1., .51)
    q = jnp.tile(jnp.array([2., 0., .5, .3]), (len(r), 1))
    U = volumes(x)[:, None]*jnp.column_stack((conserved(q[:, :3], GAMMA), q[:, 0]*q[:, 3]))
    updated, _, _ = stage(U, q, x, x, xn, .01, 0., None, jnp.zeros_like(U))
    np.testing.assert_allclose(primitives(updated, xn, 0.), q, atol=1.e-13)


def test_thermal_wind_and_contact():
    a = simulate(n=64, end=.2, frames=4, pdot=0., cooling=None)
    coeff, eta = contact_law(1., 1., 0.)
    assert eta == pytest.approx(.6)
    assert coeff**5 == pytest.approx(125/(154*np.pi))
    np.testing.assert_allclose(a['edges'][:, 32], np.maximum(a['analytic'], .08))
    assert np.all(a['edges'][:, :3] == a['edges'][0, :3])
    assert np.isnan(a['contact'][0])
    assert a['contact'][-1] == pytest.approx(a['analytic'][-1], rel=.1)
    np.testing.assert_allclose(a['U'][:, :, 3].sum(1), .01*a['t'], atol=1.e-13)
    np.testing.assert_allclose(a['U'][:, :, 2].sum(1), a['U'][0, :, 2].sum()+a['t'], atol=1.e-12)
    np.testing.assert_allclose(a['residual'], 0., atol=1.e-11)


def test_inflow_wind_budgets():
    table = Cooling([.0025, .5, 1., 4.], [1., 3., 3., 1.])
    a = simulate(n=64, end=.2, frames=4, inflow=.003, cooling=table,
                 conductivity=lambda t, v, r: 1.e-5*(1+jnp.sqrt(t)+abs(v)+r))
    assert np.all(a['q'][:, :, ::2] > 0.)
    assert np.all(np.diff(a['radiated']) > 0.)
    assert np.all(np.diff(a['edges'], axis=1) > 0.)
    np.testing.assert_allclose(a['outward'][:, 0], -.003*a['t'], atol=1.e-14)
    np.testing.assert_allclose(a['source'][[0, 1, 3]], [.01, .14, .01])
    mass = a['U'][:, :, 0].sum(1)
    np.testing.assert_allclose(mass-mass[0], .013*a['t'], atol=1.e-13)
    assert a['source'][2] < a['injection'][2]
    np.testing.assert_allclose(a['residual'], 0., atol=1.e-11)


@pytest.mark.parametrize('options', [dict(pdot=.2), dict(rsrc=.01), dict(conductivity=-1.),
                                     dict(inflow=.003, cooling=None), dict(end=30.)])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        simulate(**options)
