"""Steady adiabatic Chevalier–Clegg wind with optional turbulent pressure."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .cascade import Cascade


def _density(v):
    """Interior density in sonic units as a function of v/v_sonic."""
    return (9./(2.+7.*v*v))**(9./14.)


def _center(model, length):
    """Regular central k and L in units of sonic speed squared and source radius."""
    def state(h):
        k = 1.2*model.fraction*h
        a = _density(0.)*h*np.sqrt(2.*k)
        L = (5.*length + model.growth*a)/(5.-h)
        return k, L, 5.*(1.-h) - 3.*model.ejecta_drag*h - 2.*model.decay*a/L

    h = brentq(lambda h: state(h)[-1], 0., 1.)
    return state(h)[:2]


def _eddies(v, z, model, length):
    """Integrate inside the source in ln(v), regular at the sonic point."""
    k0, L0 = _center(model, length)

    def rhs(t, y):
        k, L = y
        v = np.exp(t)
        w = (1.-v*v)/(1.+3.5*v*v)  # d ln(r) / d ln(v)
        strain = (1.+2.*w)/3.
        travel = _density(v)*w*np.sqrt(2.*k)
        injection = 6.*w*model.fraction
        loading = (1.+model.ejecta_drag)*3.*w
        return (injection-k*(loading+2.*strain+2.*model.decay*travel/L),
                injection*(length-L)/k + strain*L+model.growth*travel)

    sol = solve_ivp(rhs, (-16., 0.), (k0, L0), method="Radau", dense_output=True,
                    rtol=1.e-9, atol=1.e-11*np.array([k0, L0]))
    if not sol.success:
        raise RuntimeError(sol.message)
    k, L = sol.sol(np.log(np.clip(v, np.exp(-16.), 1.)))
    # Exterior expansion multiplies k by z^4, L by z^-2 and changes
    # the elapsed time for free decay to the integral of z^4 dt.
    b = model.decay+model.growth
    if b > 0. and np.any(z < 1.):
        def clock(x, y):
            return -12.*(1.-x**4)/(4.-3.*x**4)**1.75

        tau = solve_ivp(clock, (1., 0.), [0.], dense_output=True, rtol=1.e-10, atol=1.e-12)
        t = np.log1p(b*np.sqrt(2.*k)*tau.sol(z)[0]/L)/b
        k *= np.exp(-2.*model.decay*t)
        L *= np.exp(model.growth*t)
    return k*z**4, L/z**2


def profile(r, radius, mass, power, turbulence=None):
    """Steady spherical wind in consistent units, e.g. cm, g/s and erg/s.

    Inject mass at rest and power uniformly within radius. Assume no
    cooling, gravity, clouds or radial diffusion. Returns thermal and
    total pressure, density, velocity, specific turbulent energy k,
    eddy length and one-dimensional dispersion sigma at radii r.
    """
    r = np.asarray(r, float)
    if (not r.size or not np.isfinite(r).all() or r.min() < 0.
            or not all(0. < x < np.inf for x in (radius, mass, power))):
        raise ValueError("Need nonnegative radii and a positive source radius, mass rate and power")
    model = Cascade() if turbulence is None else turbulence
    if not isinstance(model, Cascade) or model.mixing:
        raise ValueError("Use Cascade without radial mixing for the steady solution")

    # Mass conservation determines v inside and z=(rho/rho_sonic)^(1/6)
    # outside. Solving for z avoids subtracting v^2 from 4 far downstream.
    x = r.ravel()/radius
    v, z = np.empty_like(x), np.ones_like(x)
    for i, a in enumerate(x):
        if a <= 1.:
            v[i] = brentq(lambda u: u*_density(u)-a, 0., 1., xtol=1.e-15)
        else:
            z[i] = brentq(lambda u: a*u**3*(4.-3.*u**4)**.25-1., 0., 1., xtol=1.e-15)
            v[i] = np.sqrt(4.-3.*z[i]**4)
    k, L = np.zeros_like(x), np.zeros_like(x)
    if model.fraction:
        k, L = _eddies(v, z, model, model.length/radius)
    sonic = np.sqrt(.5*power/mass)
    rho = mass/(4.*np.pi*radius**2*sonic)*np.where(x <= 1., _density(v), z**6)
    total = rho*sonic**2*np.where(x <= 1., 4.-v*v, 3.*z**4)/5.
    k *= sonic**2
    state = dict(rho=rho, velocity=v*sonic, pressure=total-2.*rho*k/3.,
                 pressure_total=total, k=k, length=L*radius, sigma=np.sqrt(2.*k/3.))
    return {name: value.reshape(r.shape) for name, value in state.items()}
