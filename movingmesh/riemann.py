"""Ideal-gas Euler variables and flux through a moving face."""

import jax.numpy as jnp


def conserved(q, gamma):
    rho, velocity, pressure = q[..., :1], q[..., 1:-1], q[..., -1:]
    momentum = rho * velocity
    energy = pressure / (gamma - 1) + 0.5 * jnp.sum(momentum * velocity, axis=-1, keepdims=True)
    return jnp.concatenate((rho, momentum, energy), axis=-1)


def primitive(u, gamma):
    rho, momentum, energy = u[..., :1], u[..., 1:-1], u[..., -1:]
    velocity = momentum / rho
    pressure = (gamma - 1) * (energy - 0.5 * jnp.sum(momentum * velocity, axis=-1, keepdims=True))
    return jnp.concatenate((rho, velocity, pressure), axis=-1)


def hllc(left, right, normal, speed, gamma):
    """Return the lab-frame ALE flux per unit area along a unit face normal."""
    boost = jnp.asarray(speed)[..., None] * normal

    def face_state(q):
        rho, velocity, pressure = q[..., :1], q[..., 1:-1] - boost, q[..., -1:]
        vn = jnp.sum(velocity * normal, axis=-1, keepdims=True)
        sound = jnp.sqrt(gamma * pressure / rho)
        u = conserved(jnp.concatenate((rho, velocity, pressure), axis=-1), gamma)
        flux = jnp.concatenate((rho * vn, u[..., 1:-1] * vn + pressure * normal,
                                (u[..., -1:] + pressure) * vn), axis=-1)
        return u, flux, vn, sound

    ul, fl, vl, cl = face_state(left)
    ur, fr, vr, cr = face_state(right)
    sl = jnp.minimum(vl - cl, vr - cr)
    sr = jnp.maximum(vl + cl, vr + cr)
    al = ul[..., :1] * (sl - vl)
    ar = ur[..., :1] * (sr - vr)
    pl, pr = left[..., -1:], right[..., -1:]
    contact = (pr - pl + al * vl - ar * vr) / (al - ar)
    pstar = pl + al * (contact - vl)

    def star_flux(u, flux, vn, wave, pressure):
        gap = wave - contact
        divisor = jnp.where(gap != 0, gap, 1)
        density = u[..., :1] * (wave - vn) / divisor
        momentum = density * (u[..., 1:-1] / u[..., :1] + (contact - vn) * normal)
        energy = ((wave - vn) * u[..., -1:] - pressure * vn + pstar * contact) / divisor
        star = jnp.concatenate((density, momentum, energy), axis=-1)
        return flux + wave * (star - u)

    middle = jnp.where(contact >= 0, star_flux(ul, fl, vl, sl, pl),
                       star_flux(ur, fr, vr, sr, pr))
    hlle = (sr * fl - sl * fr + sl * sr * (ur - ul)) / (sr - sl)
    valid = (sl < contact) & (contact < sr) & (pstar > 0)
    flux = jnp.where(sl >= 0, fl, jnp.where(sr <= 0, fr, jnp.where(valid, middle, hlle)))

    mass, momentum, energy = flux[..., :1], flux[..., 1:-1], flux[..., -1:]
    work = jnp.sum(boost * (momentum + 0.5 * mass * boost), axis=-1, keepdims=True)
    return jnp.concatenate((mass, momentum + mass * boost, energy + work), axis=-1)
