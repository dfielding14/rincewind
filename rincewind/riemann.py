"""Ideal-gas Euler variables and radial flux through a moving face."""

import jax.numpy as jnp


def conserved(q, gamma):
    rho, v, p = q.T
    momentum = rho*v
    return jnp.stack((rho, momentum, p/(gamma-1) + .5*momentum*v), axis=-1)


def primitive(u, gamma):
    rho, momentum, energy = u.T
    v = momentum/rho
    return jnp.stack((rho, v, (gamma-1)*(energy-.5*momentum*v)), axis=-1)


def hllc(left, right, speed, gamma, *, probes=None, eos=None):
    """Solve in the face frame. Optionally sample pressure, lab velocity and HLLE use."""
    def face_state(q, side):
        rho, v, p = q.T
        v = v-speed
        # The active pressure mixes isotropic gas (gamma) with axial
        # stress (index 3). Transverse energy follows the mass separately.
        energy_p, index = p, gamma
        if eos is not None:
            index = eos[side]
            energy_p = p*(1.-.5*(index-gamma))
        u = conserved(jnp.stack((rho, v, energy_p), axis=-1), gamma)
        flux = jnp.stack((rho*v, rho*v*v+p, (u[..., 2]+p)*v), axis=-1)
        return u, flux, v, jnp.sqrt(index*p/rho)

    ul, fl, vl, cl = face_state(left, 0)
    ur, fr, vr, cr = face_state(right, 1)
    sl, sr = jnp.minimum(vl-cl, vr-cr), jnp.maximum(vl+cl, vr+cr)
    al, ar = ul[..., 0]*(sl-vl), ur[..., 0]*(sr-vr)
    pl, pr = left[..., 2], right[..., 2]
    contact = (pr-pl+al*vl-ar*vr)/(al-ar)
    pstar = pl+al*(contact-vl)

    def star_flux(u, flux, v, wave, p):
        gap = jnp.where(wave != contact, wave-contact, 1.)
        rho = u[..., 0]*(wave-v)/gap
        energy = ((wave-v)*u[..., 2]-p*v+pstar*contact)/gap
        star = jnp.stack((rho, rho*contact, energy), axis=-1)
        return flux + wave[..., None]*(star-u)

    middle = jnp.where((contact >= 0)[..., None], star_flux(ul, fl, vl, sl, pl),
                       star_flux(ur, fr, vr, sr, pr))
    valid = (sl < contact) & (contact < sr) & (pstar > 0)
    sl, sr = sl[..., None], sr[..., None]
    hlle = (sr*fl-sl*fr+sl*sr*(ur-ul))/(sr-sl)
    flux = jnp.where(sl >= 0, fl, jnp.where(sr <= 0, fr, jnp.where(valid[..., None], middle, hlle)))
    mass, momentum, energy = flux.T
    work = speed*(momentum+.5*mass*speed)
    result = jnp.stack((mass, momentum+mass*speed, energy+work), axis=-1)
    if probes is None:
        return result

    # Use the same wave branch as the numerical flux. HLLE has no contact
    # pressure. Estimate its pressure from the conservative HLL intermediate
    # state and flag that split. Its velocity in the face frame equals contact.
    i = probes
    L, R = sl[i, 0], sr[i, 0]
    middle_v = contact[i]
    hll_e = (R*ur[i, 2] - L*ul[i, 2] + fl[i, 2] - fr[i, 2])/(R-L)
    hll_rho = (ar[i]-al[i])/(R-L)
    hll_p = jnp.maximum(0., (gamma-1)*(hll_e-.5*hll_rho*middle_v**2))
    fallback = (L < 0.) & (R > 0.) & ~valid[i]
    p = jnp.where(L >= 0., pl[i], jnp.where(R <= 0., pr[i], pstar[i]))
    v = jnp.where(L >= 0., vl[i], jnp.where(R <= 0., vr[i], middle_v))
    return result, (jnp.where(fallback, hll_p, p), v+speed[i], fallback)
