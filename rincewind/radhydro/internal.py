"""Budget for the turbulent subset of cloud enthalpy in the wind solver."""

import jax.numpy as jnp

from .. import cascade, cloud_internal
from ..physics import GAMMA
from . import matter, medium


def phase(K):
    """Flatten kinetic energy, prepending an empty diffuse slot."""
    return jnp.column_stack((jnp.zeros(K.shape[1]), matter.flatten(K)))


def support(extra, mass):
    """Extensive energy in isotropic motions of the wind and each layer."""
    K = jnp.zeros_like(mass) if extra.cloud_K is None else phase(extra.cloud_K)
    return K.at[:, 0].set(cascade.energy(extra.KL))


def shift(C, energy, weights, *, fixed_volume=False):
    """Add energy to each layer and the stream total at fixed P or fixed V."""
    C = C.at[..., 2].add(energy.sum(-1))
    dH = GAMMA*energy if fixed_volume else energy
    layers = matter.layers(C[..., 5:], weights).at[..., -1].add(dH)
    return C.at[..., 5:].set(layers.reshape(C[..., 5:].shape))


def separate(extra, child, K, H, debit, weights):
    """Pay binding work using only the newly released layers' internal motions."""
    fixed = extra.cloud_V is not None
    change = -debit
    if not fixed:
        # At fixed pressure, removing enthalpy compresses the layer.
        # Preserve its thermal adiabat and account for the work on K.
        change = cloud_internal.stirring_gain(K, H, -debit)
        extra = medium.record(extra, internal_work=change+debit)
    streams = shift(extra.cold[child], -debit, weights, fixed_volume=fixed)
    return extra._replace(cold=extra.cold.at[child].set(streams),
                          cloud_K=extra.cloud_K.at[child].add(change),
                          separation_work=extra.separation_work+debit.sum())


def pressure(extra, new, weights):
    """Preserve the partition during reversible pressure work."""
    H = matter.layers(extra.cold[..., 5:], weights)[..., -1]
    after = matter.layers(new[..., 5:], weights)[..., -1]
    K = extra.cloud_K*(after/jnp.where(H>0., H, 1.))
    return medium.record(extra, internal_work=K-extra.cloud_K)._replace(cloud_K=K)


def exchange(g, model, extra, U, C, book, skin, radius, chi, dt):
    """Restore surviving K and stir it with donor drag and capture work.

    The thermal mass exchange already counted enthalpy, binding, momentum,
    prompt interface losses and any hot eddy injection. At fixed external
    pressure the stripped kinetic energy carries its own pressure work.
    """
    law, weights = model.internal, model.layers
    K = book.cloud_K
    alive = C[..., 0] > 0.
    K = jnp.where(alive[..., None], K, 0.)
    lost = extra.cloud_K-K
    C = shift(C, GAMMA*K, weights)
    H = matter.layers(C[..., 5:], weights)[..., -1]
    work, free = jnp.moveaxis(book.work, -1, 0)
    drive = jnp.where(alive, law.drive(chi, work, free), 0.)
    # A thermal stopping event may have already spent some prompt heating.
    # Leave at least the temperature of any cloud requesting drag power.
    thermal = H-GAMMA*K
    active = thermal.sum(-1) if skin is None else thermal[..., -1]/skin[-1]
    theta = (GAMMA-1.)/GAMMA*active/jnp.where(alive, C[..., 0], 1.)
    limit = jnp.max(jnp.where(drive>0., theta, 0.), axis=0)
    bound = U[:, 2] - U[:, 0]*(g.phi+limit/(GAMMA-1.)) - .5*U[:, 1]**2/U[:, 0]
    if book.KL is not None:
        bound -= cascade.energy(book.KL)
    amount = drive.sum(0)
    drive *= jnp.clip(bound/jnp.where(amount>0., amount, 1.), 0., 1.)
    capture = 0. if book.stirring is None else book.stirring
    gain = (drive+capture)[..., None]*jnp.asarray(weights)
    mass = C[..., 0, None]*jnp.asarray(weights)
    if extra.cloud_V is None:
        after, work, heat = cloud_internal.advance(law, K, H, gain, mass, radius[..., None], dt)
    else:
        # Stir at fixed volume. The radiation step adjusts each volume
        # and charges its reversible work on the internal motions.
        heat = law.heat(K, mass, radius[..., None], .5*dt)
        heat += law.heat(K+gain-heat, mass, radius[..., None], .5*dt)
        after, work = K+gain-heat, jnp.zeros_like(K)
    change = jnp.maximum(gain/jnp.where(H>0., H, 1.), heat/jnp.where(K+gain>0., K+gain, 1.))
    if model.cloud_trace:
        ratio = C[..., 0]/(model.cloud_trace*U[:, 0])
        change *= jnp.minimum(1., ratio)[..., None]
    C = shift(C, gain, weights, fixed_volume=extra.cloud_V is not None)
    U = U.at[:, 2].add(-drive.sum(0))
    if book.carried is not None:
        # The entering mass brought this share of the restored K. Its
        # pressure work is distinct from adding heat to existing gas.
        lost += book.carried/GAMMA
        gain += book.carried
        work -= ((GAMMA-1.)/GAMMA)*book.carried
        capture += book.carried.sum(-1)
    extra = medium.record(extra, internal_shed=lost, internal_drive=gain, internal_capture=capture,
                          internal_work=work, internal_decay=heat)
    return U, C, extra._replace(cloud_K=after), change.max()


def radiate(extra, weights, original, thermal, minimum, floors):
    """Isobaric deposit with adiabatic work and an exact thermal floor cost."""
    K = phase(extra.cloud_K)
    H = original+GAMMA*K
    trial = thermal+GAMMA*K
    target = cloud_internal.equilibrium(minimum, cloud_internal.lower(K, H))
    cost = jnp.where(floors>0., jnp.maximum(0., target-trial), 0.)
    total = trial+cost
    after = cloud_internal.compressed(K, H, total)
    stored = matter.streams(after[:, 1:], weights)
    extra = medium.record(extra, internal_work=stored-extra.cloud_K)
    return extra._replace(cloud_K=stored), cost, total, total-GAMMA*after
