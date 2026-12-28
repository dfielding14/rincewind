"""Periodic illumination of a fixed, absorbing lobe or sphere."""

import jax
import jax.numpy as jnp

from . import rays, tube


@jax.jit
def harmonic(paths, opacity, emitted, background, omega):
    """Return complex amplitudes of (light, incident rate, photons in flight).

    Supply tube.Paths or rays.Chords in cm. Use nonnegative opacity [1/cm] and
    isotropic emission [photons/s] per radiation cell and group. The sky
    intensity [photons/cm²/s/sr] and omega [rad/s] can vary by group.
    A rate varies as Re[amplitude exp(i omega t)]. A photon traveling
    distance s therefore contributes a phase factor exp(-i omega s/c).
    Use opacity * light.path for the absorption rate in each cell.
    """
    k, q = jnp.asarray(opacity), jnp.asarray(emitted)
    omega = jnp.asarray(omega)
    if k.ndim != 2 or q.ndim != 2 or jnp.ndim(background) > 1:
        raise ValueError("Give opacity and emission by cell and group, sky by group")
    if len(k) != len(paths.length) or len(q) != len(paths.length):
        raise ValueError("Supply opacity and emission on the split radiation grid")
    if jnp.iscomplexobj(k) or jnp.iscomplexobj(omega) or omega.ndim > 1:
        raise ValueError("Use real opacity and one real angular frequency per group")
    shift = 1j*omega/rays.C
    columns = jnp.broadcast_shapes(k.shape[1:], q.shape[1:], jnp.shape(background), omega.shape)
    sky = jnp.broadcast_to(jnp.asarray(background, complex), columns)
    if isinstance(paths, tube.Paths):
        light, incident = tube.transport(paths, k+shift, q, sky)
        # Momentum transferred to matter depends only on real absorption.
        boundary = light.boundary.at[4].set((k*light.radial).sum(0))
        return light._replace(boundary=boundary), incident, light.path.sum(0)/rays.C

    # Add the vacuum as an innermost shell. Each sweep crosses half the
    # cavity, so it contributes to the delay and the inventory only.
    def prepend_zero(x):
        return jnp.concatenate((jnp.zeros_like(x[:1]), x))

    full = paths._replace(length=jnp.concatenate((paths.bridge[None]/2, paths.length)),
                          radial=prepend_zero(paths.radial), fraction=prepend_zero(paths.fraction),
                          bridge=jnp.zeros_like(paths.bridge))
    light = rays.transport(full, prepend_zero(k)+shift, prepend_zero(q), sky)
    incident = 4*jnp.pi*paths.area.sum()*sky
    gas = light._replace(path=light.path[1:], radial=light.radial[1:])
    return gas, incident, light.path.sum(0)/rays.C
