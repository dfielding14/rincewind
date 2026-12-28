"""H₂ in the evolving wind. The last gas carrier counts paired hydrogen nuclei."""

from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .. import dust
from ..radiation.atoms import EV, K_B, M_H
from . import fine, lyman_werner as lw, matter, rotation


@dataclass(frozen=True)
class Molecular:
    """Reduced H₂ chemistry in implicit NEI. See docs/molecular-wind.md.

    fraction sets the share of all H nuclei initially paired in seeded
    and injected clouds. Subtract these nuclei from the supplied H I.
    efficiency is the catalytic yield on surviving grain area. Sticking
    uses a prescribed grain_temperature [K]. formation_heat [erg per
    molecule] goes directly into the gas.
    """

    fraction: float = 0.
    efficiency: float = 1.
    grain_temperature: float = 20.
    formation_heat: float = .2*EV

    def __post_init__(self):
        if not (0. <= self.fraction <= 1. and 0. <= self.efficiency <= 1.
                and 0. <= self.grain_temperature < np.inf
                and 0. <= self.formation_heat <= rotation.D0):
            raise ValueError("Check molecular and catalytic fractions, grain T and formation heat")


class Groups(NamedTuple):
    """Internal transfer groups. Public fluxes retain the input photon grid."""

    parent: np.ndarray
    weight: np.ndarray
    sigma: np.ndarray           # cm² per H₂
    moments: np.ndarray         # LW and ionizing cross sections, then each times energy

    def split(self, light):
        return light[..., self.parent]*self.weight

    def join(self, light, size):
        zero = jnp.zeros((*light.shape[:-1], size))
        return zero.at[..., self.parent].add(light, indices_are_sorted=True)


def groups(photon):
    """Assign each LW group the same opacity distribution at b = 2 km/s."""
    from . import h2_rates

    photon = np.asarray(photon)
    weights, cross = lw.subgroups()
    parent, fraction, sigma = [], [], []
    for i, (energy, ion) in enumerate(zip(photon, h2_rates.euv(photon))):
        uv = 11.2*EV <= energy < 13.6*EV
        parent.extend([i]*(len(weights) if uv else 1))
        fraction.extend(weights if uv else [1.])
        sigma.extend(cross if uv else [ion])
    energy = photon[parent]
    sigma = np.asarray(sigma)
    pump = np.where(energy < 13.6*EV, sigma, 0.)
    ion = sigma-pump
    return Groups(np.asarray(parent), np.asarray(fraction), sigma,
                  np.column_stack((pump, ion, pump*energy, ion*energy)))


def setup(net, model, data):
    """Keep atomic indices intact and append one neutral carrier for H₂."""
    ni = len(net.weight)
    paired = model.fraction
    if data.collisions is not None:
        raise ValueError("Radiative cloud sticking requires a fixed atomic composition")
    if data.grains is not None and np.any(data.grains.nuclei[:, 0] != 0.):
        raise ValueError("Molecular chemistry requires hydrogen-free grains")
    source = np.insert(data.composition, ni, paired)
    if paired > source[0]:
        raise ValueError("The molecular fraction exceeds the cloud source H I fraction")
    source[0] -= paired

    def pad(table, axis=1):
        return np.insert(table, ni, 0., axis=axis)

    exchange = net.exchange
    if exchange is not None:
        exchange = exchange._replace(up=pad(exchange.up), down=pad(exchange.down),
                                     escape_up=pad(exchange.escape_up, 0),
                                     escape_down=pad(exchange.escape_down, 0))
    number = .5*net.nuclei[0]
    net = net._replace(element=np.append(net.element, 0),
                       members=np.vstack((net.members, net.members[0])),
                       weight=np.append(net.weight, number),
                       electrons=np.append(net.electrons, 0.),
                       binding=np.append(net.binding, -rotation.D0*number),
                       impact=pad(net.impact), alpha=pad(net.alpha),
                       power=pad(net.power), bands=pad(net.bands),
                       sigma=pad(net.sigma, 0), double=pad(net.double, 0),
                       exchange=exchange, fine_structure=fine.molecular(net))
    return net, data._replace(composition=source, collisional=pad(data.collisional),
                              molecular=groups(net.photon))


def rates(p, model, a, y, ne, T, light):
    """H I loss on grains and H₂ destruction frequencies in s⁻¹."""
    from . import h2_rates

    net = p.plasma
    rho = a.density.ravel()
    formed = jnp.zeros_like(T)
    if p.medium.grains is not None:
        grains = matter.unpack(net, a.material, p.medium.grains)[1]
        area = dust.surface(p.medium.grains, grains)[1].sum(-1).ravel()
        volume = a.mass.ravel()/rho
        t = T/100.
        sticking = 1./(1. + .4*jnp.sqrt(t + model.grain_temperature/100.) + .2*t + .08*t*t)
        speed = jnp.sqrt(8.*K_B*T/(jnp.pi*M_H))
        formed = model.efficiency*sticking*speed*area/jnp.where(volume > 0., volume, 1.)
    n = rho*net.nuclei[0]
    args = T, n*y[:, 0], n*y[:, 1], ne, .5*n*y[:, -1]
    helium = 0.
    if len(net.nuclei) > 1:
        helium = jnp.where(net.members[:, 1].sum() == 3., rho*net.weight[2]*y[:, 2], 0.)
    collision = h2_rates.collisions(*args)
    cool = h2_rates.cooling(*args, helium)
    return formed, lw.YIELD*light[:, 0], light[:, 1], collision, cool


EVENTS = ("formed", "lw", "euv", "collisional", "pumped", "ionized",
          "absorbed", "emitted", "cooling", "lw_work")
TOTALS = ("initial", "source", "export", "transfer") + EVENTS


def radiation(model, pairs, y, z, rates, light, velocity):
    """Book actual intercepted photons at y and backward-Euler events at z.

    pairs is the number of H₂ if all reference H nuclei paired. Only the
    converged field is deposited. The energy solver separately charges
    the change in chemical binding, including collisional breakup.
    """
    from . import h2_rates

    form, uv, ion, collide, cool = rates
    pump, ionize, lw_power, ion_power, force = light.T
    count = pairs*z[:, -1]
    seen = pairs*y[:, -1]
    formed = pairs*z[:, 0]*form
    absorbed = seen*(lw_power+ion_power)
    excess = uv*(rotation.D0+.4*EV) + ion_power - ionize*(h2_rates.IP-rotation.D0)
    emitted = (rotation.D0-model.formation_heat)*formed + count*cool
    emitted += seen*(lw_power-uv*(rotation.D0+.4*EV) + ionize*(h2_rates.IP-rotation.D0))
    # Fluorescence pays the bulk work so each LW breakup heats the gas
    # by 0.4 eV in its own frame. Ionizing photons pay from excess heat.
    work = seen*force*velocity
    emitted -= work
    events = jnp.column_stack((formed, count*uv, count*ion, count*collide,
                               seen*pump, seen*ionize, absorbed, emitted, count*cool, work))
    slope = count*(3.*cool+2.*rotation.D0*collide)
    return events, emitted, (count-seen)*excess, slope


def cold(net, weights, C):
    """Molecules in a cloud inventory, injection rate or net export."""
    return matter.layers(C[..., 5:], weights)[..., len(net.weight)-1].sum()*net.weight[-1]


def inventory(net, weights, ions, C):
    return jnp.stack((ions[:, -1].sum()*net.weight[-1], cold(net, weights, C)))


def record(extra, rate, dt):
    rate = rate.reshape(extra.h2_rate.shape)
    change = jnp.stack((rate[:, 0].sum(0), rate[:, 1:].sum((0, 1))), axis=1)
    return extra._replace(h2_rate=rate, h2_total=extra.h2_total.at[4:].add(dt*change))


def residual(net, weights, state):
    initial, source, export, transfer, formed, uv, ion, collision = state.medium.h2_total[:8]
    now = inventory(net, weights, state.ions, state.medium.cold)
    return now-(initial+source-export+transfer+formed-uv-ion-collision)
