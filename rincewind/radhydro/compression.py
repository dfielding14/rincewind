"""Mechanical adjustment with independent pressures and complementary volumes.

At the implicit endpoint all layer surfaces work against the wind pressure.
Layer records carry gamma times the physical energies. See
docs/cloud-compression.md for the forward step and its limitations.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .. import cascade, cold_flow
from ..physics import GAMMA
from . import internal, matter, medium, response

G = GAMMA-1.


def prepare(model, a, extra, dt, pressure):
    """Starting physical energy and participation of wind and cloud layers."""
    rate, _ = response.prepare(model, a, extra, dt, pressure)
    f = rate.fraction.reshape(a.mass.shape).at[:, 0].set(1.)
    energy = a.heat.at[:, 1:].divide(GAMMA)
    k = None
    if model.internal is not None or model.turbulence is not None:
        K = internal.support(extra, a.mass)
        energy += K
        k = (K/jnp.where(a.mass > 0., a.mass, 1.)).ravel()
    return rate._replace(fraction=f.ravel(), support=k), energy


def trial(rate, a, thermal):
    """Invert step at trial thermal energies per gram.

    Return the required initial energies plus heat [erg/g], approximate
    log-temperature derivatives at fixed pressure and relative volumes.
    The relative pressure p is shared by all phases within a shell.
    """
    f, w, k = rate
    shape = a.mass.shape

    def sum_active(e):
        return ((f*e).reshape(shape)*a.mass).sum(1, keepdims=True)

    PV = sum_active(w)

    def relative(e):
        return jnp.broadcast_to(G*sum_active(e)/PV, shape).ravel()

    p = relative(thermal)
    if k is not None:
        # Newton iteration in log pressure. Each adiabatic K changes
        # with volume. The log slope of relative(e) is at most G/GAMMA.
        def improve(_, p):
            current = rate._replace(work=p*w)
            required, _, volume = response.target(current, thermal)
            e = required/(1.+G*f)
            b = G*G*f*(e-thermal)
            derivative = e*b/(p*w*volume+b)
            ratio = relative(e)
            return p*(ratio/p)**(1./(1.-relative(derivative)/ratio))
        p = jax.lax.fori_loop(0, 5, improve, relative(thermal+k))
    required, capacity, volume = response.target(rate._replace(work=p*w), thermal)
    return required-f*p*w, capacity, volume


def step(rate, mass, available, minimum, has_floor):
    """Adjust positive energies after heating, freezing the response times.

    Return relative wind pressure, physical energies [erg], relative
    volumes and floor heat [erg]. All ratios use the initial state.
    """
    f = rate.fraction.reshape(mass.shape)
    pv = mass*rate.work.reshape(mass.shape)
    active = GAMMA*f/(1.+G*f)  # dt/(dt + tau), including tau = 0 for wind
    total = (active*pv).sum(1, keepdims=True)

    def pressure(energy):
        return G*(active*energy).sum(1, keepdims=True)/total

    cost = jnp.zeros_like(available)
    if has_floor:
        limit = (minimum/jnp.where(mass > 0., mass, 1.)).ravel()

        def required(p):
            price = rate.work.reshape(mass.shape)*p
            threshold = response.target(rate._replace(work=price.ravel()), limit)[0]
            need = mass*threshold.reshape(mass.shape)-f*p*pv-available
            return jnp.where(minimum > 0., jnp.maximum(need, 0.), 0.)

        # Required endpoint energy grows at most as P^((gamma-1)/gamma).
        lo = jnp.maximum(pressure(available), 1.e-30)

        def solve():
            bound = pressure(jnp.maximum(available, 0.)+required(1.)+f*pv)
            hi = jnp.maximum(bound, 1.)**GAMMA

            def bisect(_, interval):
                a, b = interval
                p = jnp.sqrt(a*b)
                more = p < pressure(available+required(p))
                return jnp.where(more, p, a), jnp.where(more, b, p)
            p, _ = jax.lax.fori_loop(0, 52, bisect, (lo, hi))
            return required(p)
        cost = jax.lax.cond(jnp.any(required(lo) > 0.), solve, lambda: cost)

    p = pressure(available+cost)
    energy = (available+cost+f*p*pv)/(1.+G*f)
    ratio = (1.-f)+G*f*energy/jnp.where(mass > 0., pv*p, 1.)
    return p, energy, ratio, cost


def deposit(rate, a, extra, model, available, minimum, has_floor):
    """Apply pressure work to all phases and restore the wind's energy B."""
    m = a.mass
    limit = minimum.at[:, 1:].divide(GAMMA)
    p, energy, ratio, cost = step(rate, m, available, limit, has_floor)
    transfer = (p-1.)*rate.work.reshape(m.shape)*m
    transfer = transfer.at[:, 0].set(-transfer[:, 1:].sum(1))
    scale = matter.streams(ratio[:, 1:], model.layers)
    # Difference from adding heat first, then compressing the wind
    # reversibly to this volume. Factor 1-(gamma*r-G)*r**(-gamma)
    # at gamma = 5/3 to avoid cancellation for r close to one.
    x = jnp.cbrt(ratio[:, 0])
    fraction = (x-1.)**2*(3.*x**3+6.*x*x+4.*x+2.)/(3.*x**5)
    error = extra.compression_bias+(fraction*energy[:, 0]).sum()
    extra = extra._replace(cloud_V=extra.cloud_V*scale, compression_bias=error)
    H = energy.at[:, 1:].multiply(GAMMA)
    thermal = H
    if model.internal is not None:
        K = extra.cloud_K*scale**(-G)
        extra = medium.record(extra, internal_work=K-extra.cloud_K)._replace(cloud_K=K)
        thermal = thermal.at[:, 1:].add(-GAMMA*matter.flatten(K))
    if model.turbulence is not None:
        KL = cascade.adiabatic(extra.KL, 1./ratio[:, 0])
        extra = medium.record(extra, eddy_work=cascade.energy(KL-extra.KL))._replace(KL=KL)
        thermal = thermal.at[:, 0].add(-cascade.energy(KL))
    return extra, cost, H, thermal, abs(ratio-1.), transfer


def pressure_block(speed, fraction, c2, viscosity, k, delay, diffusivity=0.):
    """Equilibrated linear pressure modes with one volume mode per cloud."""
    c = np.sqrt(c2[0])
    n = len(speed)
    drift = ((speed-speed[0])/c)[:, None]
    I = np.eye(3*n)
    # Perturb mass, velocity, cloud volume per mass and wind entropy.
    mass, velocity, volume = I[:n], I[n:2*n], I[2*n:-1]
    entropy = I[-1]
    q = (fraction@mass+fraction[1:]@volume)/fraction[0]+entropy
    acceleration = (c2/c**2)[:, None]*q
    relax = (1j/(c*k*delay))[:, None]*(q+volume)
    matrix = np.vstack((drift*mass+velocity,
                        (drift-1j*viscosity*k/c)*velocity+acceleration,
                        drift[1:]*volume-relax,
                        (-1j*diffusivity*k/(c*GAMMA))*(entropy+G*q)))
    if diffusivity == 0.:
        matrix = matrix[:-1, :-1]
    return speed[0]+c*np.linalg.eigvals(matrix)


def modes(g, state, model, wavelength, diffusivity):
    """Freeze the measured volumes and clocks, then linearize at pressure balance."""
    length = np.broadcast_to(wavelength, g.center.shape)
    if not np.all(np.isfinite(length) & (length > 0.)):
        raise ValueError("Supply positive finite wavelengths [cm]")
    extra, C = state.medium, state.medium.cold
    a = matter.phases(g, state.U, state.ions, extra, model.layers, True)
    V = jnp.vstack((a.mass[:, 0]/a.density[:, 0], extra.cloud_V.sum(-1)))
    P = a.pressure[:, 0]+G*cascade.energy(extra.KL)/V[0]
    delay = response.duration(model, a, extra, P)[..., 0]
    speed = jnp.vstack((a.velocity[:, 0], cold_flow.velocity(C)))
    mass = jnp.vstack((a.mass[:, 0], C[..., 0]))
    c2 = GAMMA*P*V/jnp.where(mass > 0., mass, 1.)
    rows = [np.asarray(x).T for x in (speed, V/g.volume, c2, delay)]
    D = np.broadcast_to(diffusivity, length.shape)
    results = []
    for u, f, power, tau, k, d in zip(*rows, 2.*np.pi/length, D):
        use = f > 0.
        results.append(pressure_block(u[use], f[use], power[use], model.displacement.viscosity,
                                      k, tau[use[1:]], d))
    return results
