"""Release cloud fragments as their internal motions expose more area."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..clouds import Sizes, sphere_measure
from ..cold_flow import velocity
from ..physics import GAMMA
from . import gravity, internal, matter


@dataclass(frozen=True)
class FamilyBreakup:
    """Disperse compact cloud families into independent daughter streams.

    Each pair gives two indices in Sizes. Their launch mass ratio sets
    the number of daughters per parent. Coherence is the fraction of the
    transverse rms internal speed available for separation after start [s].
    Set binding="escape" to pay the work of complete separation from
    those motions, or "stretch" to pay up to a finite transverse extent.
    """

    pairs: tuple = ((0, 1),)
    coherence: float = 1.
    start: float = 0.
    binding: str | None = None

    def __post_init__(self):
        pairs = np.asarray(self.pairs)
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or not pairs.size
                or pairs.dtype.kind not in "iu" or pairs.min() < 0
                or np.unique(pairs).size != pairs.size):
            raise ValueError("Give disjoint pairs of parent and daughter stream indices")
        object.__setattr__(self, "pairs", tuple(tuple(row) for row in pairs.tolist()))
        if not (0. <= self.coherence <= 1. and 0. <= self.start < np.inf):
            raise ValueError("Choose coherence in [0, 1] and a nonnegative start time")
        if self.binding not in (None, "stretch", "escape"):
            raise ValueError('Choose binding=None, "stretch" or "escape"')

    def check(self, model):
        clouds = model.clouds
        if (clouds is None or clouds.population != "fixed"
                or not isinstance(clouds.mass, Sizes) or model.internal is None
                or model.stripped is not None):
            raise ValueError("Family breakup requires fixed cloud streams and internal motions")
        if self.binding and model.displacement and model.response is None:
            raise ValueError("Separation work with displacement requires finite pressure response")
        sizes = clouds.mass
        for parent, daughter in self.pairs:
            if max(parent, daughter) >= len(sizes.masses):
                raise ValueError("Family index exceeds the number of cloud streams")
            number = sizes.masses[parent]/sizes.masses[daughter]
            if sizes.weights[daughter] or not (2. <= number < np.inf):
                raise ValueError("Reserve an unlaunched stream for at least two daughters")


def probabilities(opened, x):
    """Fraction released in one step and opening fraction among survivors.

    Two successive transitions have integrated rate x each. From rest
    the release probability starts at x²/2. Avoid cancellation near zero.
    """
    first = -jnp.expm1(-x)
    second = jnp.where(x < 1.e-3, x*x*(.5-x*(1./3.-x*(1./8.-x/30.))),
                       -jnp.expm1(jnp.log1p(x)-x))
    release = opened*first+(1.-opened)*second
    new = (1.-opened)*x
    return release, (opened+new)/(1.+new)


def advance(g, gas, ions, extra, model, time, dt):
    """Transfer every layer, including its grains and turbulent support."""
    law = model.breakup
    parent, child = jnp.asarray(law.pairs).T
    sizes = jnp.asarray(model.clouds.mass.masses)
    count = (sizes[parent]/sizes[child])[:, None]
    area = jnp.cbrt(count)
    cold = extra.cold
    mass, number = cold[parent, :, 0], cold[parent, :, 4]
    phases = matter.phases(g, gas, ions, extra, model.layers, model.displacement)
    volume, radius = matter.cloud_volumes(phases, extra, model.layers)
    radius = radius[parent]
    reserve = extra.cloud_K[parent]
    sigma2 = (GAMMA-1.)*reserve.sum(-1)/jnp.where(mass > 0., mass, 1.)
    elapsed = jnp.clip((time-law.start)+dt, 0., dt)
    distance = law.coherence*jnp.sqrt(2.*sigma2)*elapsed
    # The pairwise overlap of distant opaque disks sets a separation
    # scale. Place halfway exposure there: (1+x) exp(-x) = 1/2.
    half = .5*jnp.sqrt(area-1.)*(1.+1./area+1./area**2)
    if law.binding:
        cost = gravity.separation(mass, number, volume[parent], model.layers, area, half, law.binding)
        speed2 = 2.*jnp.maximum(law.coherence**2*sigma2-cost, 0.)
        distance = jnp.sqrt(speed2)*elapsed
    x = 1.67834699001666*distance/(jnp.where(radius > 0., radius, 1.)*half)
    opened = extra.opening[parent]/jnp.where(number > 0., number, 1.)
    moved, opening = probabilities(jnp.clip(opened, 0., 1.), x)

    def transfer(row, factor=1.):
        part = moved if row.ndim == 2 else moved[..., None]
        donor = row[parent]
        return row.at[parent].set((1.-part)*donor).at[child].add(factor*part*donor)

    # Keep one velocity per daughter stream. Account separately for the
    # unresolved relative energy when it already contains faster fragments.
    new = transfer(cold)
    splits = (count-1.)*moved*number
    speed = velocity(cold)
    total = new[child, :, 0]
    share = cold[child, :, 0]/jnp.where(total > 0., total, 1.)
    loss = .5*share*moved*mass*(speed[parent]-speed[child])**2
    new = new.at[child, :, 4].add(splits).at[child, :, 2].add(-loss)
    extra = extra._replace(cold=new, cloud_K=transfer(extra.cloud_K),
                           opening=extra.opening.at[parent].set(new[parent, :, 4]*opening))
    if law.binding:
        K = moved[..., None]*reserve
        H = moved[..., None]*matter.layers(cold[parent, :, 5:], model.layers)[..., -1]
        # Only moving parents pay. All layers spend the same fraction of K.
        fraction = (GAMMA-1.)*jnp.minimum(cost, sigma2)/jnp.where(sigma2 > 0., sigma2, 1.)
        extra = internal.separate(extra, child, K, H, K*fraction[..., None], model.layers)
    if model.clouds.stretching:
        surface = transfer(extra.surface, area)
        extra = extra._replace(surface=jnp.maximum(surface, sphere_measure(new)))
    if extra.retained_mass is not None:
        extra = extra._replace(retained_mass=transfer(extra.retained_mass))
    if extra.cloud_V is not None:
        extra = extra._replace(cloud_V=transfer(extra.cloud_V))

    # Resolve the projected area increase and the lost share of each
    # parent. Negligible streams need not set the wind timestep.
    change = jnp.maximum(area-1., 1.)*moved
    if model.cloud_trace:
        change *= jnp.minimum(1., mass/(model.cloud_trace*gas[:, 0]))
    valid = jnp.all((opened >= 0.) & (opened <= 1.+1.e-12))
    peak = jnp.where(valid, change.max()/model.clouds.step_fraction, jnp.inf)
    return extra, splits, loss, peak
