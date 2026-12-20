import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from movingmesh.physics import GAMMA, Cooling, conduct
from movingmesh.radial import centers, volumes
from movingmesh.riemann import conserved
from movingmesh.wind import contact_law, evolve, mesh, simulate
from studies.shell_formation import collapse, follow, rkl2, run
from studies.subcycle import subcycle


def test_rkl2_time_order_and_large_diffusion_step():
    x = jnp.linspace(1., 2., 12)
    r, mass = centers(x), volumes(x)
    t = 1.+.2*jnp.cos(2*jnp.pi*r)
    g = 4*np.pi*x[1:-1]**2/jnp.diff(r)
    D = np.diff(np.eye(len(t)), axis=0)
    operator = -(D.T*g) @ D / (mass[:, None]/(GAMMA-1))
    limit = 1./np.max(-np.diag(operator))

    def error(h):
        new = rkl2(t, 0., mass, x, r, h, 1.)
        np.testing.assert_allclose(mass@new, mass@t, rtol=2.e-14)
        assert np.all(new > 0.)
        return np.linalg.norm(new-expm(h*operator)@t)

    # Third-order single-step error and a bounded super-step beyond the explicit limit.
    assert error(.05*limit)/error(.025*limit) == pytest.approx(8., rel=.05)
    assert error(12*limit) < np.linalg.norm(t-t.mean())


def test_refine_before_first_cold_gas():
    def kappa(t, v, r):
        return 1.e-5*(1+2*t/(.05+t))

    base = simulate(n=128, end=.068, frames=1, conductivity=kappa, diffusion=rkl2)
    with pytest.raises(ValueError, match="cold shell"):
        follow(base, [.068, .07], 'shell', rkl2, 16, kappa)
    shell = collapse(base, .14, rkl2, kappa, children=4)
    assert shell['hi'] > shell['lo'] and len(shell['q'][0]) > 128
    # Original moving faces still follow the analytic trajectory after subdivision.
    y = shell['edges'][0]
    old = np.searchsorted(y, base['edges'][-1])
    np.testing.assert_array_equal(y[old], base['edges'][-1])
    coeff, eta = contact_law(1., 1., 0.)
    expected = mesh(128, .01, .04, 3., coeff*.14**eta)
    np.testing.assert_allclose(shell['edges'][-1, old], expected, atol=1.e-14)
    final = follow(shell, np.array([.14, .140006]), 'shell', rkl2, 16, kappa, children=8)
    assert final['substeps'][-1] > final['steps'][-1]
    for before, after in [(base, shell), (shell, final)]:
        np.testing.assert_allclose(after['U'][0].sum(0), before['U'][-1].sum(0), rtol=1.e-12)
        np.testing.assert_allclose(after['residual'], 0., atol=1.e-12)
        assert after['thermal_peak'].max() <= .05


@pytest.mark.parametrize('diffusion', [conduct, rkl2])
def test_moving_patch_reflux(diffusion):
    # Heat and advected tracer cross the cut while every interior face moves.
    x = np.linspace(.5, 1.5, 49)
    x = jnp.asarray(np.r_[x[:23], np.linspace(x[23], x[25], 25), x[26:]])
    r = centers(x)
    q = jnp.stack([1.+0*r, .1+0*r, 1.+.2*jnp.sin(6*r)], axis=1)
    U = volumes(x)[:, None]*jnp.column_stack([conserved(q, GAMMA), .5+.1*jnp.cos(5*r)])
    src = jnp.zeros_like(U).at[0].set(jnp.array([.01, 0., .01, .01]))
    speed = .08*jnp.sin(jnp.pi*(x-.5))
    def drift(edges, state):
        return speed
    times = np.array([0., .012])
    cooling = Cooling.power_law(.1, 0., .1)
    local = subcycle(times, U, src, x, drift, (23, 47), cooling, .01, .3, diffusion, 8, 8)
    ref = evolve(times, U, src, lambda t: (x, 0.), np.sqrt(2.), 0., None, cooling, .01, .3, drift, diffusion)
    assert local['substeps'][-1] > 4*local['steps'][-1]
    assert np.all(local['thermal_peak'] <= .05)
    np.testing.assert_allclose(local['edges'][-1], x+times[-1]*speed, atol=1.e-14)
    np.testing.assert_allclose(local['residual'], 0., atol=1.e-12)
    np.testing.assert_allclose(local['q'][-1, 12:-12], ref['q'][-1, 12:-12], rtol=3.e-4)
    np.testing.assert_allclose(local['radiated'], ref['radiated'], rtol=1.e-5)


def test_invalid_shock_subdivision():
    with pytest.raises(ValueError, match="child"):
        run('fast', 'shell', rkl2, 16, .175, shock=0)
