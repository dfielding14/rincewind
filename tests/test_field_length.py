import numpy as np

from movingmesh.physics import GAMMA
from movingmesh.radial import volumes
from movingmesh.riemann import conserved
from movingmesh.wind import contact_law, mesh
from studies.field_length import luminosities, run


def test_refined_restart_preserves_integrals_and_separates_losses():
    # Impose a hot interior, a cold shell, and a warm outer shock.
    n, start = 128, .94
    coeff, eta = contact_law(1., 1., 0.)
    radius = coeff*start**eta
    x = np.asarray(mesh(n, .01, .04, 3., radius))
    q = np.tile([1., 0., .0025, 0.], (n, 1))
    q[:50] = [.5, .44, .15, 1.]
    q[50:69] = [60., .44, .15, 0.]
    q[69:71] = [4., .33, .15, 0.]
    U = volumes(x)[:, None]*np.column_stack((conserved(q[:, :3], GAMMA), q[:, 0]*q[:, 3]))
    base = dict(edges=x[None], q=q[None], U=U[None], analytic=[radius], rsrc=.04, cfl=.35,
                cooling=np.array([[.0025, 3.], [.005, 3.]]), conductivity=1.e-5, inflow=0.,
                injection=[.01, .14, 1.], source=np.array([.01, .14, 1., .01]))
    times = np.array([start, start+1.e-6])
    result = run(base, 0, 4, times, shock=2)
    k = result['k']
    y = result['edges'][0]
    np.testing.assert_array_equal(y[np.searchsorted(y, x)], x)
    np.testing.assert_allclose(result['U'][0].sum(0), U.sum(0), rtol=1.e-13)
    assert result['length'] == np.sqrt(1.e-5*.0025**3/3.)/.15
    assert np.all(np.diff(y)[k-1:k+1] <= result['length']/4)
    assert np.all(np.diff(result['edges']) > 0.)
    assert result['thermal_peak'].max() <= .05
    np.testing.assert_allclose(result['residual'], 0., atol=1.e-11)
    luminosity = luminosities(result)
    assert np.all(luminosity[:2] > 0.)
    np.testing.assert_allclose(luminosity.sum(0)*np.diff(times), np.diff(result['radiated']))
