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


def hllc(left, right, speed, gamma):
    """Solve in the face frame, falling back to HLLE for a nonphysical star state."""
    def face_state(q):
        rho, v, p = q.T
        v = v-speed
        u = conserved(jnp.stack((rho, v, p), axis=-1), gamma)
        flux = jnp.stack((rho*v, rho*v*v+p, (u[..., 2]+p)*v), axis=-1)
        return u, flux, v, jnp.sqrt(gamma*p/rho)

    ul, fl, vl, cl = face_state(left)
    ur, fr, vr, cr = face_state(right)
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
    return jnp.stack((mass, momentum+mass*speed, energy+work), axis=-1)
