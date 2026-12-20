import jax
import jax.numpy as jnp
import numpy as np
import pytest

from movingmesh.physics import GAMMA, Cooling, conduct, cooling_flow, potential
from movingmesh.radial import centers, primitives, rate, reconstruct, volumes
from movingmesh.riemann import conserved
from movingmesh.wind import contact_law, hydro_step, mesh, simulate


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


@pytest.mark.parametrize("reconstruction,integrator", [("plm", "rk2"), ("ppm", "rk3")])
def test_hydrostatic_balance_and_swept_volume(reconstruction, integrator):
    x = mesh(48, .01, .04, 1., .5)
    r = centers(x)
    rho = jnp.exp(-potential(r, 1., 1.))
    halo = jnp.column_stack((rho, 0*r, rho, 0*r))
    rhs, _, _ = rate(halo, x, 4*jnp.pi*x**2, jnp.zeros_like(x), 1., None, reconstruction)
    np.testing.assert_allclose(rhs, 0., atol=1.e-12)
    xn = mesh(48, .01, .04, 1., .51)
    q = jnp.tile(jnp.array([2., 0., .5, .3]), (len(r), 1))
    U = volumes(x)[:, None]*jnp.column_stack((conserved(q[:, :3], GAMMA), q[:, 0]*q[:, 3]))
    speed = (xn-x)/.01
    updated, _, _, ok = hydro_step(U, x, xn, .01, 0., None, 0., reconstruction, integrator, speed, speed)
    assert ok
    np.testing.assert_allclose(primitives(updated, xn, 0.), q, atol=1.e-13)


def test_parabola_reproduces_spherical_quadratic_averages():
    x = jnp.geomspace(.1, 3., 40)
    rho = 1+.6*jnp.diff(x**5)/jnp.diff(x**3)
    q = jnp.column_stack((rho, 0*rho, rho, 0*rho))
    lo, hi, _ = reconstruct(q, x, centers(x), jnp.zeros((4, len(rho))), "ppm")
    np.testing.assert_allclose(lo[1:-1, 0], 1+x[1:-2]**2, rtol=1.e-13)
    np.testing.assert_allclose(hi[1:-1, 0], 1+x[2:-1]**2, rtol=1.e-13)


@pytest.mark.parametrize("method,order", [("rk2", 2), ("rk3", 3)])
def test_time_order_on_accelerating_mesh(method, order):
    # Static gas with linear density is exact in space where the faces move.
    x = jnp.linspace(1., 2., 25)
    shape = jnp.sin(jnp.pi*jnp.clip((x-1.125)/.75, 0., 1.))**2

    def grid(t):
        return x+shape*(t+3*t*t)

    def exact(edges):
        r = centers(edges)
        q = jnp.column_stack((1+r, 0*r, .1+0*r))
        return jnp.column_stack((conserved(q, GAMMA), 0*r))*volumes(edges)[:, None]

    @jax.jit
    def step(u, t, dt):
        return hydro_step(u, grid(t), grid(t+dt), dt, 0., None, 0., "ppm", method,
                          shape*(1+6*t), shape*(1+6*(t+dt)))[0]

    errors = []
    for count in (8, 16):
        u, dt = exact(x), .05/count
        for i in range(count):
            u = step(u, i*dt, dt)
        errors.append(jnp.sum(abs(u[:, 0]-exact(grid(.05))[:, 0])))
    assert np.log2(errors[0]/errors[1]) == pytest.approx(order, abs=.05)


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
                                     dict(inflow=.003, cooling=None), dict(end=30.),
                                     dict(cool_limit=-.1), dict(conduct_limit=1.), dict(integrator="rk5"),
                                     dict(reconstruction="unknown"), dict(diffusion="unknown")])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        simulate(**options)


@pytest.mark.parametrize("scheme,order", [("be", 1), ("sdirk2", 2)])
def test_nonlinear_conduction_order(scheme, order):
    x = jnp.array([.2, .4, .7, 1.])
    r, mass = centers(x), volumes(x)
    initial = jnp.array([2., 1.5, 1.])

    @jax.jit
    def step(t, h):
        return conduct(t, t*0, mass, x, r, h, lambda temp, v, radius: temp**2, scheme)

    def solve(n):
        t = initial
        for _ in range(n):
            t = step(t, .01/n)
        np.testing.assert_allclose(mass@t, mass@initial, rtol=1.e-13)
        return t

    a, b, c = (solve(n) for n in (16, 32, 64))
    ratio = np.linalg.norm(a-b)/np.linalg.norm(b-c)
    assert np.log2(ratio) == pytest.approx(order, abs=.1)


def test_thermal_controls_and_parabolic_wind():
    result = simulate(n=64, frames=3, end=.3, reconstruction="ppm", integrator="rk3",
                      conductivity=1.e-5, diffusion="sdirk2", cool_limit=.03, conduct_limit=.04)
    assert np.all(result["thermal_peak"] <= result["thermal_limits"])
    assert np.all(result["thermal_peak"] > .01)
    assert result["q"][:, :, 3].min() >= -1.e-10
    assert result["q"][:, :, 3].max() <= 1.+1.e-10
    np.testing.assert_allclose(result["residual"], 0., atol=1.e-11)


def test_cooling_alone_retries_without_double_counting():
    # The far field cools isochorically long before the wind reaches it.
    a = simulate(n=32, frames=1, end=.002, p0=1., cooling=Cooling.power_law(300., 0., .1),
                 cool_limit=.01, conduct_limit=0.)
    assert a["retries"][-1] > 0
    assert 0. < a["thermal_peak"][0] <= .01 and a["thermal_peak"][1] == 0.
    assert a["q"][-1, -1, 2] == pytest.approx(.6, abs=1.e-12)
    np.testing.assert_allclose(a["residual"], 0., atol=1.e-11)
