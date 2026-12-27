"""Solve for the pressure and speed on material faces of a monatomic gas."""

import jax
import jax.numpy as jnp


def star(left, right):
    """The two wave curves intersect at a common pressure and velocity.

    Use P**(1/5) as the independent variable. Rarefactions are linear
    in this coordinate. Both curves are increasing and convex.
    """
    states = jnp.stack((left, right))
    density, speed, pressure = states[..., 0], states[..., 1], states[..., 2]
    # gamma = 5/3. On the shocked side the velocity increment
    # is (P - Pi) sqrt(3 / (4 rho_i (P + Pi/4))).
    sound = jnp.sqrt((5./3.)*pressure/density)
    shock = jnp.sqrt(.75/density)
    fifth = pressure**.2
    slope = 3.*sound/fifth
    jump = speed[0]-speed[1]
    # On side i the velocity increment plus 3*c_i is bounded
    # below by both slope_i*x and shock_i*sqrt(P). Their inverses
    # bound the intersection from above. Nonpositive width means vacuum.
    width = jnp.maximum(0., jump + 3.*(sound[0]+sound[1]))
    rare = width/(slope[0]+slope[1])
    strong = (width/(shock[0]+shock[1]))**.4
    x = jnp.minimum(rare, strong)

    def wave(x):
        p = x**5
        denom = p+.25*pressure
        a = shock/jnp.sqrt(denom)
        f = a*(p-pressure)
        d = 5.*x**4*(a-.5*f/denom)
        return (jnp.where(x>fifth, f, slope*(x-fifth)),
                jnp.where(x>fifth, d, slope))

    def step(_, x):
        f, d = wave(x)
        return jnp.maximum(0., x-(f[0]+f[1]-jump)/(d[0]+d[1]))

    # Starting above the root keeps Newton steps on the convex curves.
    x = jax.lax.fori_loop(0, 6, step, x)
    # Keep the analytic two-rarefaction pressure, especially near vacuum.
    x = jnp.where(rare <= jnp.minimum(fifth[0], fifth[1]), rare, x)
    f, _ = wave(x)
    return x**5, .5*(speed[0]+speed[1]+f[1]-f[0])
