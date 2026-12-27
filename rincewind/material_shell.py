"""Let swept cells compress with the gas when a shell starts to cool."""

import jax
import jax.numpy as jnp

from . import radial
from .outer_contact import contact_speed
from .physics import COLD, GAMMA, potential


def speeds(x, q, gravity):
    """Velocity of each reconstructed contact. Release strong compressions."""
    r = radial.centers(x)
    offset, _, _ = radial.halo_offsets(q, potential(r, *gravity), potential(x, *gravity))
    lo, hi, _ = radial.reconstruct(q, x, r, offset)
    speed, valid = contact_speed(hi[:-1, :3], lo[1:, :3])
    rho, v, p, _ = q.T
    sound = jnp.sqrt(GAMMA*p/rho)
    incoming = jnp.where(rho[1:] > rho[:-1], sound[:-1], sound[1:])
    valid &= (v[:-1]-v[1:] < .25*incoming)
    valid &= (p[:-1] < 2*p[1:]) & (p[1:] < 2*p[:-1])
    velocity = jnp.where(valid, speed, .5*(v[:-1]+v[1:]))
    return jnp.pad(velocity, 1), jnp.pad(valid, 1), sound


def motion(t, x, q, w, rsrc, ref, cooling, gravity, shock, *, start=None, tau=0., pturb=0.):
    """Follow the gas between the wind tracer and the cooling peak's far side."""
    n = len(q)
    k = n//2
    i = jnp.arange(n+1)
    rho, _, p, wind = q.T
    compression = rho/ref
    dense = (i[:-1] >= k) & (i[:-1] < shock) & (wind < .5) & (compression > 4.1)
    # Check the outermost maximum too, so a flat maximum reaching
    # the forward shock cannot initiate material motion.
    peak = n-1-jnp.where(dense, compression, 0.)[::-1].argmax()
    T = (p-pturb)[peak]/rho[peak]
    cooling_time = T/((GAMMA-1)*rho[peak]*cooling.rate_at(T, jnp))
    active = dense[peak] & ((T < COLD*cooling.cutoff) | (cooling_time < t))
    active &= (wind[k-1] >= .5) & (wind[k] < .5)
    # Include three neighbors beyond the compressed band, staying clear
    # of the forward shock. Stretch the grid on either side in radius.
    end = jnp.where((i[:-1] > peak) & ~dense, i[:-1], n).min()
    active &= peak < shock-6
    last = jnp.clip(end+3, k+1, jnp.maximum(k+1, shock-5))
    material = (i >= k) & (i <= last)
    velocity, valid, sound = speeds(x, q, gravity)

    # Release both faces of very narrow cells. At half the width floor
    # each face gets a push of one local sound speed. Limit stronger pushes.
    dx = jnp.diff(x)
    floor = .02*jnp.maximum(dx[k], jnp.minimum(dx[k-1], dx[k+1]))
    push = jnp.clip(floor/dx-1., 0., 8.)*sound
    valid &= (jnp.pad(push, (1, 0)) == 0.) & (jnp.pad(push, (0, 1)) == 0.)
    left = (x-rsrc)/(x[k]-rsrc)*velocity[k]
    right = (x[-1]-x)/(x[-1]-x[last])*velocity[last]
    adjust = -jnp.diff(jnp.pad(push, 1))
    trial = jnp.where(material, velocity, jnp.where(i < k, left, right)) + adjust
    # Keep opening squeezed cells even if the cooling peak is lost.
    ordinary = w + adjust
    if start is not None:
        # Allow room for the largest permitted stage correction at k.
        margin = .25*tau*jnp.minimum(sound[k-1], sound[k])
        moved = x[k]+tau*trial[k]
        active &= (moved > start+margin) & (moved < .5*(x[-1]+x[k])-margin)
        clipped = jnp.clip(ordinary[k], (start-x[k])/tau, .5*(x[-1]-x[k])/tau)
        ordinary = ordinary.at[k].set(clipped)
    faces = (active & material & valid).astype(w.dtype)
    speed = jnp.where(active, trial, ordinary)
    return jnp.where((x > rsrc) & (i < n), speed, w), faces


def stage_motion(x, q, w, faces, gravity):
    """Refresh contact velocities with the same safety checks at both stages."""
    velocity, valid, sound = speeds(x, q, gravity)
    signal = jnp.pad(jnp.minimum(sound[1:], sound[:-1]), 1)
    use = (faces > 0.) & valid & (abs(velocity-w) < .25*signal)
    # Keep the exact contact speed for a full fit. For a partial fit,
    # apply only the allowed fraction of the correction to the prediction.
    weighted = jnp.where(faces == 1., velocity, w+faces*(velocity-w))
    speed = jnp.where(use, weighted, w)
    return speed, speed-w


def recover_spacing(x, q, bulk, w, faces, source, cutoff):
    """Open a compressed group even if the local width estimate collapses."""
    n, k = len(q), len(q)//2
    i = jnp.arange(n+1)
    # Rounding the two radii can leave only half the digits in the width.
    width = jnp.finfo(x.dtype).eps**.5 * x[source+1:]
    # Hot gas can impose the same short sound-crossing time in wider cells.
    width *= jnp.sqrt(jnp.maximum(1., q[source:, 2]/(q[source:, 0]*cutoff)))
    ratio = jnp.diff(x[source:])/width
    cell = jnp.pad(jnp.clip(2.-ratio, 0., 1.), (source, 0))

    def release():
        # Stretch with the tracer and relax toward equal spacing on each
        # side. The second term separates nearby faces even in a retreat.
        length = jnp.where(i <= k, x[k]-x[source], x[-1]-x[k])
        place = (x-x[k])/length
        uniform = (i-k)/jnp.where(i <= k, k-source, n-k)
        fastest = jnp.sqrt(GAMMA*q[:, 2]/q[:, 0]).max()
        opening = bulk*(1.-abs(place))+(abs(bulk)+fastest)*(uniform-place)
        # Neighbors share a face. Use the common part of their request
        # to open the grid together. Include cells touching an anchor.
        left = jnp.pad(cell, (1, 0))
        right = jnp.pad(cell, (0, 1))
        adjacent = jnp.maximum(left, right)
        interior = (i > source) & (i < n)
        anchored = ~interior | (i == k)
        shared = jnp.where(anchored, adjacent, jnp.minimum(left, right)).max()
        speed = jnp.where(interior, (1.-shared)*w+shared*opening, w)

        # The remaining cells have two free faces and share none with
        # each other. Increase their separation without changing the
        # speed of their midpoint.
        extra = jnp.maximum(cell-shared, 0.)
        push = .5*extra*jnp.maximum(jnp.diff(opening)-jnp.diff(w), 0.)
        speed -= jnp.diff(jnp.pad(push, 1))
        # At full release neither stage can undo the opening. The tracer
        # correction shrinks with its margin from the launch limits.
        return speed, (1.-adjacent.at[k].set(shared))*faces

    return jax.lax.cond(cell.max() > 0., release, lambda: (w, faces))
