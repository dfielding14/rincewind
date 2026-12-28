"""Conservative transfer at the last of several fixed cloud mass fractions."""

import jax
import jax.numpy as jnp

from .physics import GAMMA


def records(x, weights):
    """View flat inventories as [layer, material fields followed by heat]."""
    return x.reshape(*x.shape[:-1], len(weights), x.shape[-1]//len(weights))


def diffuse(x, weights):
    """Pack one diffuse inventory, leaving its passive heat slot empty."""
    row = x.at[..., -1].set(0.)[..., None, :]*jnp.asarray(weights)[:, None]
    return row.reshape(*x.shape[:-1], len(weights)*x.shape[-1])


def temperatures(C, weights, fallback):
    """Bulk and surface P/rho from layer thermal enthalpies [erg/g]."""
    M = C[..., 0]
    heat = records(C[..., 5:], weights)[..., -1]
    scale = ((GAMMA-1.)/GAMMA)/jnp.where(M > 0., M, 1.)
    return (jnp.where(M > 0., scale*heat.sum(-1), fallback),
            jnp.where(M > 0., scale*heat[..., -1]/weights[-1], fallback))


def _divide(x, mass):
    return x/jnp.where(mass > 0., mass, 1.)


def _weights(m, dm, incoming, outgoing):
    """Initial concentration weights in mean outflow and retained material.

    Integrate dz/dt = incoming * (z_in - z) / (m + dm*t) over one
    normalized step with constant fluxes and incoming concentration.
    """
    u = _divide(dm, m)
    a = jnp.log1p(jnp.where(u > -1., u, 0.))/jnp.where(u != 0., u, 1.)
    a = jnp.where(u == 0., 1., a)
    q = a*_divide(outgoing, m)
    mean = a*jnp.where(q > 0., _divide(-jnp.expm1(-q), q), 1.)
    mean = jnp.where(incoming > 0., jnp.minimum(mean, 1.), 1.)
    mean = jnp.where(u <= -1., _divide(m, outgoing), mean)
    q = a*_divide(incoming, m)
    return mean[..., None], jnp.exp(-q)[..., None], -jnp.expm1(-q)[..., None]


def _sweep(start, source, fraction, reverse=False):
    """Propagate mean donor concentrations across successive layer boundaries."""
    def cross(donor, row):
        next_donor = row[0] + row[1]*donor
        return next_donor, next_donor

    rows = jnp.moveaxis(source, -2, 0), jnp.moveaxis(fraction, -2, 0)
    _, result = jax.lax.scan(cross, start, rows, reverse=reverse)
    return jnp.moveaxis(result, 0, -2)


def _outward(weights, Mc, record, G, L):
    f = jnp.asarray(weights)
    m, dm = Mc[..., None]*f, (G-L)[..., None]*f
    # Mass crossing a moving interior boundary is its enclosed share of
    # net growth. Gross exchange acts only at the external boundary.
    through = (G-L)[..., None]*jnp.cumsum(f)[:-1]
    up, down = jnp.maximum(-through, 0.), jnp.maximum(through, 0.)
    zero = jnp.zeros_like(G[..., None])
    left = jnp.concatenate((zero, up), -1)
    right = jnp.concatenate((down, G[..., None]), -1)
    outgoing = jnp.concatenate((zero, down), -1) + jnp.concatenate((up, L[..., None]), -1)
    incoming = left+right
    w, old, new = _weights(m, dm, incoming, outgoing)
    left, right = (_divide(x, incoming)[..., None] for x in (left, right))
    initial = _divide(record, m[..., None])
    base = _sweep(jnp.zeros_like(initial[..., 0, :]), w*initial, (1-w)*left)
    # The skin donor is base + (1-own)*boundary. The thermal boundary
    # equals the mean skin enthalpy, so it can be eliminated immediately.
    own = (w+(1-w)*left)[..., -1, :]
    heat = _divide(base[..., -1, -1:], own)
    return heat, own, base, initial, w, old, new, left, right


def thermal(weights, C, G, L):
    """Mean and final skin enthalpies for the thermal stopping search."""
    H = records(C[..., 5:], weights)[..., -1:]
    heat, _, base, initial, _, old, new, left, right = _outward(weights, C[..., 0], H, G, L)
    incoming = left[..., -1, :]*base[..., -2, :] + right[..., -1, :]*heat
    final = old[..., -1, :]*initial[..., -1, :] + new[..., -1, :]*incoming
    return heat[..., 0], final[..., 0]


def _inward(boundary, base, initial, w, old, new, left, right):
    """Propagate the outer boundary and mix the two incoming streams."""
    mean = _sweep(boundary, base, (1-w)*right, reverse=True)
    outer = jnp.concatenate((mean[..., 1:, :], boundary[..., None, :]), -2)
    incoming = left*jnp.roll(mean, 1, -2) + right*outer
    return mean[..., -1, :], old*initial + new*incoming


def retained_donors(weights, C, G, L, boundary):
    """Separate surviving hot and skin material from the original interior.

    Evolve one label for each initial layer and one for the hot donor.
    Either donor can end up in several layers. Return the two surviving
    masses, their concentrations by destination and the protected record.
    """
    M = C[..., 0]
    f = jnp.asarray(weights)[:, None]
    mass = M[..., None, None]*f
    labels = jnp.eye(len(weights)+1)
    donor = jnp.broadcast_to(labels[-1], (*M.shape, len(labels)))
    _, _, *path = _outward(weights, M, mass*labels[:-1], G, L)
    _, shares = _inward(donor, *path)
    tagged = (M+(G-L))[..., None, None]*f*shares
    received, resident = tagged[..., -1], tagged[..., -2]
    hot, skin = received.sum(-1), resident.sum(-1)
    original = _divide(records(C[..., 5:], weights), mass)
    h = _divide(received, hot[..., None])[..., None]*boundary[..., None, :]
    c = _divide(resident, skin[..., None])[..., None]*original[..., -1:, :]
    core = tagged[..., :-2] @ original[..., :-1, :]
    shape = C[..., 5:].shape
    return hot, skin, h.reshape(shape), c.reshape(shape), core.reshape(shape)


def exchange(weights, U, C, G, L, *, donors=False):
    """Return changes in hot carriers, new cloud records and donor enthalpy.

    Diffuse gas is shared by all streams. Condensation contributes to the
    skin at its mean specific enthalpy. Ions carry binding separately.
    Optionally include the hot and cold records crossing the surface per gram.
    """
    Mh, Mc = U[:, 0], C[..., 0]
    record = records(C[..., 5:], weights)
    heat, own, base, initial, w, old, new, left, right = _outward(weights, Mc, record, G, L)
    h = records(U[:, 4:], weights)[..., :-1].sum(-2)/Mh[:, None]
    hot_w, _, _ = _weights(Mh, (L-G).sum(0), L.sum(0), G.sum(0))
    share = (1-hot_w)*_divide(L, L.sum(0))[..., None]
    # Eliminate the skin donors from the equation for the common hot donor.
    donor = (hot_w*h + (share*base[..., -1, :-1]).sum(0))/(hot_w + (share*own).sum(0))
    boundary = jnp.concatenate((jnp.broadcast_to(donor, base[..., -1, :-1].shape), heat), -1)
    skin, final = _inward(boundary, base, initial, w, old, new, left, right)
    f = jnp.asarray(weights)[:, None]
    cloud = (Mc+(G-L))[..., None, None]*f*final
    cloud = jnp.where((G+L)[..., None, None] > 0., cloud, record)
    change = L[..., None]*skin - G[..., None]*boundary
    # Hot thermal energy lives in U[:, 2]. The passive heat slot is empty.
    result = diffuse(change, weights), cloud.reshape(C[..., 5:].shape), heat[..., 0]
    return (*result, boundary, skin) if donors else result
