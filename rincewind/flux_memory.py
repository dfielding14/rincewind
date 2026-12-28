"""Finite-speed radial transport in a gamma = 5/3 turbulent gas.

J stores signed heat and eddy fluxes per density j = <u'_r y'> times
M/rho. Each remaining column is M f (j_kL - L j_k) / rho**(2/3)
for a population with energy fraction f and length L. J contains no
additional energy. With cloud displacement, use the transport density
and the length scaled to that density. See docs/flux-memory.md.
"""

import jax.numpy as jnp

from . import cascade

SIGNAL = 1.28   # Upper characteristic speed in units of the total sound speed.
INTERIOR = 1.-1.e-12


def _ratio(a, b):
    return a/jnp.where(b > 0., b, 1.)


def _compression(rho, width):
    """Adiabatic scalings of sigma times e, k and kL."""
    moment = jnp.cbrt(rho)**2
    return jnp.column_stack((rho, rho)+(moment,)*(width-2))


def carry(axial, energy, moved):
    """Transfer the donor axial share with wake energy, at most one face."""
    f = jnp.pad(axial, 1)
    sent = moved*jnp.where(moved >= 0., f[:-1], f[1:])
    wake = energy-jnp.diff(moved)
    x = _ratio(energy*axial-jnp.diff(sent), wake)
    return jnp.where(wake > 0., jnp.clip(x, 0., 1.), 1./3.)


def shares(f, power):
    """Donor fractions on shared channels. Bound reverse moment transfers."""
    forward = power[:, None] >= 0.
    lo, hi = f[:-1], f[1:]
    donor, receiver = jnp.where(forward, lo, hi), jnp.where(forward, hi, lo)
    weights = jnp.minimum(donor, 2.*receiver)
    total = weights.sum(1)
    # Keep the heat conductance continuous if the eddy flux reverses.
    support = jnp.minimum(total, jnp.minimum(receiver, 2.*donor).sum(1))
    return _ratio(weights, total[:, None]), support


def _index(f, axial):
    """Axial turbulent pressure per unit turbulent energy density."""
    return None if axial is None else (2./3.)*f[:, 0]+2.*axial*f[:, 1]


def _imbalance(d, y, index=None):
    """Bound directional heat and k by y, and their sum by (e+k)/3."""
    d, y = d[:, :2], y[:, :2]
    h = jnp.maximum(_ratio(abs(d), y).max(1), _ratio(3.*abs(d.sum(1)), y.sum(1)))
    if index is not None:
        # Opposing heat and wake fluxes can cancel in total energy
        # without cancelling in pressure waves. See docs/wake-stress.md.
        pressure = (2./3.)*d[:, 0]+index*d[:, 1]
        modulus = (4./9.)*y[:, 0]+index**2*y[:, 1]
        h = jnp.maximum(h, _ratio(2.*abs(pressure), modulus))
    return jnp.where(jnp.any((y <= 0.) & (d != 0.), axis=1), jnp.inf, h)


def _relax(d, y, path, distance, index=None):
    """Relax with tau_eff = tau (1+h_old)(1-h_new)."""
    h = _imbalance(d, y, index)
    # The smaller root of h_new*(1+dt/tau_eff) = h lies below one.
    t = _ratio(path, path+distance)
    z = t*jnp.minimum(h, 1.e100)
    root = jnp.sqrt((1.-z)**2 + 4.*z*_ratio(distance, path+distance))
    factor = jnp.minimum(2.*t/(1.+z+root), INTERIOR/jnp.maximum(h, 1.e-12))
    return factor[:, None]*d


def _lengths(y, d, after, flux, offset=None):
    """Bound the emerging lengths and store only flux in excess of L*d_k."""
    def length(z):
        return _ratio(z[:, 2:], z[:, 1:2])

    a, b = length(y+d), length(y-d)
    left = jnp.vstack((a[:1], a[:-1]))
    right = jnp.vstack((b[1:], b[-1:]))
    if offset is not None:
        # Compare the same adiabatically rescaled lengths as in the
        # driving term. Equal physical lengths can still transport a
        # moment when the response to compression varies in space.
        delta = jnp.diff(offset)/3.
        left *= jnp.exp(jnp.r_[0., delta])[:, None]
        right *= jnp.exp(jnp.r_[-delta, 0.])[:, None]
    left, right = jnp.where(left > 0., left, a), jnp.where(right > 0., right, b)
    L = length(after)
    lo = jnp.maximum(0., L-jnp.minimum(jnp.minimum(a, b), jnp.minimum(left, right)))
    hi = jnp.maximum(0., jnp.maximum(jnp.maximum(a, b), jnp.maximum(left, right))-L)
    plus, minus = after[:, 1:2]+flux[:, 1:2], after[:, 1:2]-flux[:, 1:2]
    base = L*flux[:, 1:2]
    # Both (kL +/- d_kL)/(k +/- d_k) must lie between L-lo and L+hi.
    low = -jnp.minimum(lo*plus, hi*minus)
    high = jnp.minimum(hi*plus, lo*minus)
    excess = jnp.clip(flux[:, 2:]-base, low, high)
    if offset is not None:
        # Store the excess over L* j_k, where L* = L (rho/rho*)^(1/3).
        excess -= base*jnp.expm1(-offset[:, None]/3.)
    return flux.at[:, 2:].set(excess)


def _fields(mass, heat, KL):
    K = cascade.energy(KL)
    f = _ratio(KL[:, ::2], K[:, None])
    return jnp.column_stack((heat, K/mass, _ratio(KL[:, 1::2], mass[:, None]*f))), f


def _jump(y, d, offset):
    """Compare inventories after a virtual compression to transport density."""
    jump = jnp.diff(y, axis=0)
    flux = d[:-1]+d[1:]
    if offset is None:
        return jump, flux-jump
    exponent = jnp.asarray([2./3., 2./3.]+[1./3.]*(y.shape[1]-2))
    t = jnp.tanh(.5*jnp.diff(offset)[:, None]*exponent)
    jump += t*(y[:-1]+y[1:])
    # The left inventory gets (1-t)/(1+|t|) and the right gets
    # (1+t)/(1+|t|). Both factors lie between zero and one.
    return jump, (flux+t*jnp.diff(d, axis=0)-jump)/(1.+abs(t))


def _waves(model, g, U, KL, J, dt, allowed, axial=None, offset=None):
    """Directional inventories. The optional offset is log(rho* / rho)."""
    y, link, cap = cascade.links(model, g, U, KL, allowed)
    mass = U[:, 0]
    y, f = _fields(mass, y[:, 0], KL)
    k = y[:, 1]
    shared = jnp.minimum(f[:-1], f[1:])
    active = shared.sum(1)
    share = _ratio(shared, active[:, None])
    carrier = _ratio(cap[:, 1], jnp.maximum(k[:-1], k[1:]))
    # y +/- d are the directional inventories per mass. Reject excess
    # imbalance after cooling, advection or abrupt changes of driving.
    density = mass/g.volume
    if offset is not None:
        density *= jnp.exp(offset)
    scale = (mass*jnp.sqrt(2.*k/3.))[:, None]/_compression(density, J.shape[1])
    local = scale.at[:, 2:].multiply(f)
    d = jnp.where(local > 0., _ratio(J, local), 0.)
    # Recover a full moment flux even if injection changed the population mix.
    length = _ratio(KL[:, 1::2], KL[:, ::2])
    if offset is not None:
        length *= jnp.exp(-offset[:, None]/3.)
    d = d.at[:, 2:].add(length*d[:, 1:2])
    h = _imbalance(d, y, _index(f, axial))
    clipped = (h > INTERIOR) | jnp.any(abs(d[:, 2:]) > INTERIOR*y[:, 2:], axis=1)
    d /= jnp.maximum(1., h/INTERIOR)[:, None]
    bound = INTERIOR*y[:, 2:]
    d = d.at[:, 2:].set(jnp.clip(d[:, 2:], -bound, bound))
    jump, drive = _jump(y, d, offset)
    supply = jnp.minimum(mass[:-1], mass[1:])
    if f.shape[1] > 1:
        # A pressureless composition mode moves at j_k/k. Upwind
        # both the population and its axial fraction at that speed.
        share, support = shares(f, drive[:, 1])
        weight = _ratio(support, active)
        carrier, link, cap = carrier*weight, link*weight, cap*weight[:, None]
        # In counterflow the length moment may have the other donor.
        # dt*carrier*share must fit the inventory M*f on either side.
        fraction = _ratio(shared, share)
        supply *= jnp.min(jnp.where(share > 0., fraction, 1.), axis=1)
    else:
        supply *= active
    carrier *= _ratio(supply, jnp.maximum(supply, dt*carrier))
    # Correct the leading excess in slow diffusion from spatial upwinding.
    rate = carrier*_ratio(2.*link, carrier+2.*link)
    power = .5*rate[:, None]*drive
    return y, d, scale, carrier, share, jnp.minimum(h, INTERIOR), clipped, cap, jump, power


def powers(model, g, U, KL, J, allowed=None, *, axial=None, offset=None):
    """Instantaneous outward face powers and cell limits on stored fluxes."""
    y, d, _, rate, _, h, clipped, cap, _, flux = _waves(model, g, U, KL, J, 0., allowed, axial, offset)
    out = dict(turbulent_blocked=jnp.pad(rate == 0., 1, constant_values=True),
               turbulent_heat_cap=jnp.pad(cap[:, 0], 1), turbulent_k_cap=jnp.pad(cap[:, 1], 1),
               turbulent_power=jnp.pad(flux[:, 0], 1), turbulent_k_power=jnp.pad(flux[:, 1], 1),
               turbulent_flux_ratio=h, turbulent_flux_clipped=clipped)
    if offset is not None:
        out["turbulent_signed_ratio"] = _ratio(d[:, :2].sum(1), y[:, :2].sum(1))
    return out


def _pad(z):
    return jnp.pad(z, ((1, 1), (0, 0)))


def _transport(model, g, U, KL, J, dt, allowed, axial=None, offset=None):
    mass = U[:, 0]
    y, d, scale, R, share, h, _, _, jump, power = _waves(model, g, U, KL, J, dt, allowed, axial, offset)
    H = dt*_pad(power[:, :2])
    change = -jnp.diff(H, axis=0)
    U = U.at[:, 2].add(change.sum(1))
    # Send eddy energy and its moment only where the population is shared.
    moved = dt*_pad(share*power[:, 1:2])
    moment = dt*_pad(share*power[:, 2:])
    new = KL.at[:, ::2].add(-jnp.diff(moved, axis=0))
    new = new.at[:, 1::2].add(-jnp.diff(moment, axis=0))

    channel = jnp.column_stack((R, R, jnp.where(share > 0., R[:, None], 0.)))
    grad = _pad(.5*channel*jump)
    smooth = _pad(.5*channel*jnp.diff(d, axis=0))
    driving = jnp.diff(smooth, axis=0)-grad[:-1]-grad[1:]
    trial = d+dt*driving/mass[:, None]
    # Normalize by the updated inventories and dispersion.
    after, f = _fields(mass, y[:, 0]+change[:, 0]/mass, new)
    bound = after*jnp.sqrt(_ratio(after[:, 1], y[:, 1]))[:, None]
    path = jnp.sqrt(3.)*model.mixing*cascade.fields(mass, KL)[1]
    distance = dt*jnp.sqrt(2.*y[:, 1]/3.)
    if axial is not None:
        axial = carry(axial, KL[:, 2], moved[:, 1])
    flux = _relax(trial, bound, (1.+h)*path, distance, _index(f, axial))
    flux = _lengths(y, d, bound, flux, offset)
    opened = jnp.pad(R > 0., 1)
    flux = jnp.where((opened[:-1] & opened[1:])[:, None], flux, 0.)
    return U, new, scale.at[:, 2:].multiply(f)*flux, H


def _heating(J, kept):
    """Convert lost eddy covariance into thermal covariance and rescale sigma."""
    flux = jnp.column_stack((J[:, 0]+(1.-kept[:, 0])*J[:, 1], J[:, 1:]*kept))
    return jnp.sqrt(kept[:, :1])*flux


def pressure_limit(J, KL, heat):
    """After hydro, account for the share of eddy energy converted to heat."""
    K = cascade.energy(KL)
    return _heating(J, _ratio(K, K+heat)[:, None])


def decayed(J, KL, new):
    """Rescale signed fluxes after a local change of eddy energy and size."""
    kept = jnp.column_stack((_ratio(cascade.energy(new), cascade.energy(KL)),
                             _ratio(new[:, 1::2], KL[:, 1::2])))
    return _heating(J, kept)


def _decay(model, mass, KL, J, dt):
    new, heat = cascade.decay(model, mass, KL, dt)
    return new, decayed(J, KL, new), heat


def step(model, g, U, KL, J, dt, allowed=None, *, axial=None):
    """Return gas, eddies, flux state, heat/K face transfers and dissipated K."""
    KL, J, first = _decay(model, U[:, 0], KL, J, .5*dt)
    U, KL, J, H = _transport(model, g, U, KL, J, dt, allowed, axial)
    KL, J, last = _decay(model, U[:, 0], KL, J, .5*dt)
    return U, KL, J, H, first+last


def passive(J, mass, stage_mass, F, G):
    """Carry signed inventories with two ALE mass transfers. Inflow adds none."""
    def stage(z, m, moved):
        y = _pad(z/m[:, None])
        donor = jnp.where(moved[:, None] >= 0., y[:-1], y[1:])
        return z-jnp.diff(moved[:, None]*donor, axis=0)

    pred = stage(J, mass, F)
    final = stage(pred, stage_mass, G)
    return .5*(J+final)


def advect(J, mass, stage_mass, F, G, added):
    """Advect the energy and length fluxes and dilute them on injection."""
    # Injected mass increases density without compressing the old eddies.
    return passive(J, mass, stage_mass, F, G)*_compression(mass/(mass+added), J.shape[1])


def exchange(J, mass, final, grow, loss, *, density=None, KL=None):
    """Retain the currents in survivors. Added mass carries no current.

    For delayed opening, supply the initial intrinsic density and KL.
    """
    keep = 1.-grow/(mass+.5*loss)
    kept = J*keep[:, None]
    if density is not None:
        # Removing wind volume at fixed perceived opening increases L*
        # by keep^(-1/3). Keep the surviving full length current fixed.
        shift = (keep-jnp.cbrt(keep)**2)*jnp.cbrt(density)
        weighted_length = _ratio(KL[:, 1::2], cascade.energy(KL)[:, None])
        kept = kept.at[:, 2:].add((J[:, 1]*shift)[:, None]*weighted_length)
    return kept*_compression(mass/final, J.shape[1])
