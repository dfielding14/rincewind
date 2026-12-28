"""Flux and momentum carried by ions incident on a cloud. See docs/beam.md."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.special import i0e, i1e
import numpy as np

from .. import cascade
from ..clouds import retained_fraction, sphere_measure
from ..physics import GAMMA
from ..radiation.atoms import K_B, M_H
from . import charge, interface_cx as cx, matter


@dataclass(frozen=True)
class Beam:
    """Add ion stopping and momentum exchange to an InterfaceCX table.

    'exterior' bounds H I by unshielded local ionization balance.
    'skin' uses the mean composition of the outermost layer.
    Return fractions apply to mobile ions *after* charge exchange.
    """

    face: str = "exterior"
    geometry: str = "sphere"
    helium: bool = False
    streams: tuple | None = None
    renewal: float = 0.
    renewal_from: str = "adjacent"
    surface_response: bool = False
    reserve_drag: bool = True
    proton_return: float = 1.
    oxygen_return: float = 1.
    electron_heat: float = 0.
    coulomb_log: float = 20.
    speed_nodes: int = 8
    split_speed: bool = False
    path_nodes: int = 2
    range_intervals: int = 12

    def __post_init__(self):
        if self.streams is not None:
            streams = tuple(self.streams)
            if (not streams or len(set(streams)) != len(streams)
                    or any(not isinstance(i, int) or i < 0 for i in streams)):
                raise ValueError("Use distinct nonnegative stream indices")
            object.__setattr__(self, "streams", streams)
        if not 0. <= self.renewal <= 1.:
            raise ValueError("Choose a surface renewal fraction in [0, 1]")
        if self.renewal_from not in ("adjacent", "core"):
            raise ValueError("Use the adjacent layer or the core for additional renewal")
        if self.geometry not in ("sphere", "random", "aligned"):
            raise ValueError("Choose sphere, random or aligned cloud geometry")
        if self.face not in ("exterior", "skin"):
            raise ValueError("Choose an exterior or skin target for the beam")
        if not (0. <= self.proton_return <= 1. and 0. <= self.oxygen_return <= 1.):
            raise ValueError("Beam return fractions must be in [0, 1]")
        if not 0. <= self.electron_heat <= 1.:
            raise ValueError("Choose a fraction of the wind electron thermal energy in [0, 1]")
        if not isfinite(self.coulomb_log) or self.coulomb_log < 0.:
            raise ValueError("Choose a finite, nonnegative Coulomb logarithm")
        for n in (self.speed_nodes, self.path_nodes, self.range_intervals):
            if not isinstance(n, int) or n < 1:
                raise ValueError("Choose positive integer beam quadrature sizes")

    def active(self, count):
        """Select the cloud streams on which the beam and renewal act."""
        if self.streams is None:
            return np.ones(count)
        return np.array([i in self.streams for i in range(count)])


def _safe(x):
    return jnp.where(x > 0., x, 1.)


def directions(a):
    """Mean cosine and mean squared cosine for density proportional to exp(a μ)."""
    b = jnp.where(abs(a) < .01, 1., a)
    ratio = (1./jnp.tanh(b)-1./b)/b
    small = 1./3. - a*a/45. + 2.*a**4/945.
    ratio = jnp.where(abs(a) < .01, small, ratio)
    return a*ratio, 1.-2.*ratio


class Sample(NamedTuple):
    speed: object
    flux: object
    mean: object
    square: object


def sample(slip, variance, nodes, side=None, threshold=None):
    """Flux-weighted shifted Maxwellian. Weights sum to the exact mean speed."""
    slip, variance = jnp.broadcast_arrays(slip, variance)
    x, w = np.polynomial.legendre.leggauss(nodes)
    sigma = jnp.sqrt(variance)
    mean = cx.mean_speed(slip, variance)
    u = abs(slip)/_safe(sigma)
    width = 6. if nodes >= 20 else 5. if nodes >= 12 else 4.
    lo = jnp.maximum(-u, -width)
    fraction = .5+.5*x
    t = lo[..., None]+fraction*(width-lo[..., None])
    if threshold is not None:
        # Two Gauss panels on either side of the threshold for
        # stopping a fully stripped ion. An empty panel has zero weight.
        cut = jnp.clip((threshold-abs(slip))/_safe(sigma), lo, width)
        lower = (cut-lo)[..., None]
        upper = (width-cut)[..., None]
        t = jnp.concatenate((lo[..., None]+fraction*lower, cut[..., None]+fraction*upper), -1)
        w = jnp.concatenate((w*lower, w*upper), -1)
    v = jnp.maximum(0., abs(slip[..., None])+sigma[..., None]*t)
    if nodes == 1 and threshold is None:
        v = mean[..., None]
    a = slip[..., None]*v/_safe(variance[..., None])
    axial, square = directions(a)
    # Integrate exp[-(v-|slip|)^2/(2 sigma²)] times the angular
    # integral, the volume v² dv, and one more v for interception.
    b = 2.*abs(a)
    angular = jnp.where(b > 0., -jnp.expm1(-b)/_safe(b), 1.)
    weights = w*v**3*jnp.exp(-.5*t*t)*angular
    flux = weights*(mean/_safe(weights.sum(-1)))[..., None]
    if side is not None:
        # An aligned cylindrical side sees transverse speed / π.
        # The angular integral gains sqrt(1-μ²), giving I₁(a)/a.
        side = jnp.asarray(side)
        z = abs(a)
        i1 = i1e(z)
        factor = jnp.where(z > 0., i1/_safe(z), .5)
        ratio = jnp.where(z > .01, (i0e(z)/_safe(i1)-2./_safe(z))/_safe(z),
                          .25-z**2/96.+z**4/1536.)
        weights = w*v**3*jnp.exp(-.5*t*t)*factor
        tail = side*4.*sigma/jnp.sqrt(2.*jnp.pi)
        sides = weights*(tail/_safe(weights.sum(-1)))[..., None]
        head = (1.-side[..., None])*flux
        flux = head+sides
        axial = (head*axial+sides*a*ratio)/_safe(flux)
        square = (head*square+sides*(1.-3.*ratio))/_safe(flux)
    still = variance[..., None] == 0.
    return Sample(v, flux, jnp.where(still, jnp.sign(slip[..., None]), axial),
                  jnp.where(still, 1., square))


def face_neutral(neutral, proton, electrons, photo, impact, recombine):
    """Atomic density at a thin, illuminated face, capped by the layer H I.

    Hold the other ions fixed. Solve x (photo + β ne) = (H−x) α ne
    with ne = ne,layer + x_layer − x on the stable ionized branch.
    """
    H, E = neutral+proton, neutral+electrons
    k = impact+recombine
    b = photo+k*E+recombine*H
    # Expanded discriminant avoids cancellation at low photon flux.
    root = jnp.sqrt((k*E-recombine*H)**2+photo*(2.*b-photo))
    x = 2.*recombine*H*E/_safe(b+root)
    return jnp.where(b > 0., jnp.minimum(neutral, x), neutral)


def surfaces(law, model, a, extra, slip, volume):
    """Physical surface and its share in aligned cylindrical sides."""
    C = extra.cold
    radius = matter.cloud_volumes(a, extra, model.layers)[1]
    area = 4.*jnp.pi*radius**2*C[..., 4]
    if law.geometry == "sphere":
        return area.T, None
    fraction = retained_fraction(C, extra.retained_mass)
    # No surface inventory is stored when cloud stretching is disabled.
    shape = 1.
    if model.clouds.stretching:
        shape = jnp.maximum(1., extra.surface/_safe(sphere_measure(C)))
    mach2 = slip.T**2*a.density[:, 0]/(GAMMA*a.pressure[:, 0])
    exposed = model.clouds.law.capture_area(fraction, shape, mach2, radius, C[..., 4], volume)
    sides = jnp.clip(1.-jnp.cbrt(fraction)**2/_safe(exposed), 0., 1.)
    return (area*exposed).T, sides.T if law.geometry == "aligned" else None


class Target(NamedTuple):
    temperature: object
    hydrogen: object
    neutral: object
    charged: object


def target(net, a, x, T, ne, area, layer, column, photo, face):
    """Limit the traversed column by the gas available over the whole area."""
    n = x[:, layer]*(a.density[:, layer, None]*net.weight)
    h, p = n[..., 0], n[..., 1]
    total = a.density[:, layer]*net.weight[0]*(x[:, layer] @ net.members[:, 0])
    length = jnp.minimum(column/_safe(total), a.mass[:, layer]/_safe(a.density[:, layer]*area))
    length = jnp.where(area*total > 0., length, 0.)
    T, ne = T[:, layer], ne[:, layer]
    if face == "exterior":
        at = charge.interval(net.logT, T.ravel())
        impact = charge.linear(net.impact[:, :1], at).reshape(h.shape)
        recombine = charge.linear(net.alpha[:, 1:2], at).reshape(h.shape)
        exposed = face_neutral(h, p, ne, photo, impact, recombine)
        p, ne = p+h-exposed, ne+h-exposed
        h = exposed
    helium = (net.members.sum(0) == 3.)[net.element] & (net.element != 0)
    ion_charge = net.electrons/_safe(net.weight)
    he = n @ (helium*ion_charge**2)
    return Target(T, length*total, length*h, length[..., None]*jnp.stack((ne, p, he), -1))


def _sample(law, skin, mass, charge, slip, variance, side):
    from . import slowing

    threshold = None
    if law.split_speed:
        threshold = slowing.critical_speed(mass, charge, skin.temperature, skin.charged,
                                           log=law.coulomb_log, grid=law.range_intervals)
    return sample(slip, variance, law.speed_nodes, side, threshold)


class Flux(NamedTuple):
    """Rates per shell and cloud stream, before donor and timestep checks."""

    incident: object                # ions/s, by initial charge
    returned: object                # ions/s, by final charge
    deposited: object               # ions/s, by final charge
    captures: object                # electrons/s, by parent charge
    light: object                   # erg/s and photons/s by line
    motion: object                  # line-weighted axial, axial² and transverse² moments
    mass: object                    # g/s received by cloud
    impulse: object                 # dyne in the cloud frame
    energy: object                  # erg/s in the cloud frame
    eddies: object                  # erg/s taken from unresolved motions
    geometry: object                # cm/s, cm⁻², g/s


def encounters(law, table, skin, slip, temperature, eddies, area, reserved, side, abundance, mass, species):
    """Sum particle histories over a Maxwellian in the cloud rest frame."""
    from . import slowing

    variance = K_B*temperature/mass+eddies
    bare = 8 if species == "oxygen" else 1
    v, weight, mu, mu2 = _sample(law, skin, mass, bare, slip, variance, side)
    mean = weight.sum(-1)
    # area includes the wind density and projection factor 1/4. Reserve
    # ions already assigned to condensation and conventional cloud drag.
    supply = jnp.maximum(0., area*mean-reserved)
    if species == "oxygen":
        path = slowing.oxygen(table, v, skin.temperature[..., None], skin.neutral[..., None],
                              skin.charged[..., None, :], survival=law.oxygen_return,
                              log=law.coulomb_log, nodes=law.path_nodes, grid=law.range_intervals)
    else:
        path = slowing.proton(v, skin.temperature[..., None], skin.neutral[..., None],
                              skin.charged[..., None, :], survival=law.proton_return,
                              log=law.coulomb_log, nodes=law.path_nodes, grid=law.range_intervals)
    incident = supply[..., None]*abundance
    beam = (weight/_safe(mean[..., None]))[..., None]*incident[..., None, :]

    def integrate(value, factor=1.):
        rate = (value*beam[..., None, :]).sum(-1)
        return (rate*jnp.asarray(factor)[..., None]).sum(-2)

    returned = integrate(path.returned)
    deposited = integrate(path.deposited)
    gain = mass*deposited.sum(-1)

    # Differences of probability moments remove the unchanged beam.
    def loss(moment, factor):
        stopped = path.deposited.sum(-2)
        mobile = (path.returned-moment).sum(-2)
        return mass*((beam*(stopped+mobile)).sum(-1)*factor).sum(-1)

    impulse = loss(path.momentum, v*mu)
    energy = .5*loss(path.energy, v**2)
    random_loss = energy-slip*impulse+.5*slip**2*gain
    eddy_loss = jnp.maximum(random_loss, 0.)*eddies/_safe(variance)
    light = integrate(path.light)
    first = integrate(path.light_first, v*mu)
    axial = integrate(path.light_second, v**2*mu2)
    transverse = integrate(path.light_second, .5*v**2*(1.-mu2))
    motion = jnp.stack((first, axial, transverse), -1)/_safe(light[..., None])
    return Flux(incident, returned, deposited, integrate(path.captures), light, motion,
                gain, impulse, energy, eddy_loss, jnp.stack((mean, skin.neutral, supply), -1))


class Helium(NamedTuple):
    mass: object
    impulse: object
    energy: object
    eddies: object
    deposited: object


def helium(law, table, skin, slip, temperature, eddies, area, reserved, side, abundance, mass):
    """Optional He⁺ and He²⁺ stopping at fixed charge. No He captures."""
    from . import slowing

    if not law.helium:
        zero = jnp.zeros_like(slip)
        return Helium(zero, zero, zero, zero, None)
    variance = K_B*temperature/mass+eddies
    v, weight, mu, _ = _sample(law, skin, mass, 2, slip, variance, side)
    mean = weight.sum(-1)
    supply = jnp.maximum(0., area*mean-reserved)
    beam = (weight*(supply/_safe(mean))[..., None])[..., None]*abundance[..., None, :]
    path = slowing.coulomb(mass, v, skin.temperature[..., None], skin.charged[..., None, :],
                           log=law.coulomb_log, grid=law.range_intervals)
    cost = jnp.broadcast_to(jnp.array([1., 4.]), beam.shape)
    ratio = jnp.where(cost < path.total, path.ratio(cost), 0.)
    deposited = (beam*(ratio == 0.)).sum(-2)
    gain = mass*deposited.sum(-1)
    impulse = mass*((beam*(1.-ratio)).sum(-1)*v*mu).sum(-1)
    energy = .5*mass*((beam*(1.-ratio**2)).sum(-1)*v**2).sum(-1)
    drain = jnp.maximum(0., energy-slip*impulse+.5*slip**2*gain)*eddies/_safe(variance)
    return Helium(gain, impulse, energy, drain, deposited)


def _bury(weights, mass, gain, record):
    """Old surface material moves inward as new material lands outside it."""
    if len(weights) == 1:
        return record
    enclosed = jnp.cumsum(jnp.asarray(weights))[:-1]
    moved = (gain/_safe(mass))[..., None]*enclosed/jnp.asarray(weights[1:])
    flow = record[..., 1:, :]*moved[..., None]
    return record.at[..., 1:, :].add(-flow).at[..., :-1, :].add(flow)


def _chemistry(net, weights, table, extra, ions, H, O, He, gain, dt):
    """Move atoms and their charge inventories, including the lost donor electrons."""
    idx = table.oxygen[5:]
    # All H transferred to the cloud increases its proton count. If a
    # proton stopped as H I, it also ionized one H I donor in the skin.
    returned = H.returned[..., 0]
    stopped = H.deposited.sum(-1)
    lost = returned+O.captures.sum(-1)
    factor = dt/net.weight[0]
    donors, protons = factor*lost, factor*stopped
    ions = ions.at[:, 0].add(factor*returned.sum(1))
    ions = ions.at[:, 1].add(-factor*(returned+stopped).sum(1))
    factor = dt/net.weight[idx[0]]
    oxygen = O.deposited*factor
    # A stage absent from the original wind can only gain particles.
    # Adding the returns directly avoids differencing large capture counts
    # for an intermediate charge that no ion brings back.
    delta = factor*(O.returned-O.incident)
    ions = ions.at[:, idx].add(delta.sum(1))

    C = extra.cold
    data = matter.layers(C[..., 5:], weights)
    used = donors.T/_safe(data[..., -1, 0])
    data = data.at[..., -1, 0].add(-donors.T).at[..., -1, 1].add(donors.T)
    data = _bury(weights, C[..., 0], gain.T, data)
    data = data.at[..., -1, 1].add(protons.T)
    data = data.at[..., -1, idx].add(oxygen.swapaxes(0, 1))

    if He.deposited is not None:
        he = He.deposited*(dt/net.weight[3])
        ions = ions.at[:, 3:5].add(-he.sum(1))
        data = data.at[..., -1, 3:5].add(he.swapaxes(0, 1))

    def bury(field):
        if field is not None:
            return _bury(weights, C[..., 0], gain.T, field[..., None])[..., 0]

    extra = extra._replace(cold=C.at[..., 5:].set(data.reshape(C[..., 5:].shape)),
                           cloud_K=bury(extra.cloud_K), cloud_V=bury(extra.cloud_V))
    return ions, extra, used


def _mechanics(g, weights, U, extra, a, H, O, He, dm, dt):
    """Update bulk momentum exactly. Defer heat to the implicit radiative solve."""
    from . import medium

    layer = slice(len(weights), None, len(weights))
    u, v = a.velocity[:, :1], a.velocity[:, layer]
    slip = u-v
    D = dt*(H.impulse+O.impulse+He.impulse)
    B = dt*(H.energy+O.energy+He.energy)
    push = v*dm+D
    mc = extra.cold[..., 0].T
    # Finite recoil subtracts from the local heat. The hot and cold
    # energy equations can now use their *actual* changed bulk energies.
    recoil = .5*D**2/_safe(mc+dm)
    cloud_heat = B-recoil
    cloud_work = v*D+.5*v**2*dm+recoil
    hot_mass = U[:, 0]-dm.sum(1)
    kick = (D-slip*dm).sum(1)
    hot_recoil = .5*kick**2/_safe(hot_mass)
    hot_work = -u[:, 0]*kick-.5*u[:, 0]**2*dm.sum(1)+hot_recoil
    random = slip*D-.5*slip**2*dm-B
    hot_heat = random.sum(1)-hot_recoil
    # Split a net loss of random energy in proportion to the particle
    # thermal and eddy variances. Re-thermalize remaining returned energy.
    K = cascade.energy(extra.KL)
    drain = dt*(H.eddies+O.eddies+He.eddies)
    removed = drain.sum(1)
    keep = 1.-removed/_safe(K)
    extra = medium.record(extra, dropout=removed)._replace(KL=extra.KL*keep[:, None])
    tag = dm*(U[:, 3]/U[:, 0])[:, None]
    potential = dm*g.phi[:, None]
    change = jnp.stack((dm, push, cloud_work+potential, tag), -1)
    extra = extra._replace(cold=extra.cold.at[..., :4].add(change.swapaxes(0, 1)))
    debit = change.sum(1).at[:, 2].set(potential.sum(1)-hot_work+removed)
    U = U-debit
    heat = jnp.zeros_like(a.mass).at[:, layer].set(cloud_heat)
    heat = heat.at[:, 0].set(hot_heat+removed)
    bad = (hot_mass <= 0.) | (keep < 0.) | jnp.any(cloud_heat < -1.e-12*B, axis=1)
    return U, extra, heat, cloud_work, drain, bad


def electron_current(H, O, He):
    """Free electrons/s following ions and neutralizing newly charged donors."""
    count = H.deposited.sum(-1)+H.returned[..., 0]+O.captures.sum(-1)
    count += O.deposited @ jnp.arange(5., 9.)
    if He.deposited is not None:
        count += He.deposited @ jnp.array([1., 2.])
    return count


NAMES = ("beam_mass", "beam_impulse", "beam_work", "beam_heat", "beam_eddy_loss",
         "beam_protons", "beam_hydrogen_returned", "beam_hydrogen_stopped",
         "beam_proton_force", "beam_proton_energy", "beam_helium_mass", "beam_helium_energy",
         "beam_electrons", "beam_electron_heat")
WIDTH = len(NAMES)+8


def budget(values):
    """Interpret integrated transfers or their last rates. O charges run 5 to 8."""
    fields = {key: values[..., i] for i, key in enumerate(NAMES)}
    fields.update(beam_oxygen=values[..., -8:-4], beam_oxygen_stopped=values[..., -4:])
    return fields


def step(p, model, g, U, ions, extra, dt, flux):
    """Split source step. Chemistry and emitted photons use the same events."""
    net, table = p.plasma, p.medium.interface_cx
    law, weights = model.beam, model.layers
    L = len(weights)
    layer = slice(L, None, L)
    a = matter.phases(g, U, ions, extra, weights, model.displacement)
    x = matter.fractions(net, a)
    ne, T = matter.thermal(net, a, x)
    v = a.velocity[:, layer]
    slip = a.velocity[:, :1]-v
    surface, side = surfaces(law, model, a, extra, slip, g.volume)
    area = table.area*surface*law.active(surface.shape[-1])
    photo = (flux @ net.sigma[0])[:, None]
    skin = target(net, a, x, T, ne, area, layer, table.column, photo, law.face)
    reserve = extra.cx_growth
    if law.reserve_drag:
        reserve += extra.beam_reserve
    eddies = (2./3.)*cascade.energy(extra.KL)[:, None]/a.mass[:, :1]
    source = law, table, skin, slip, T[:, :1], eddies, .25*a.density[:, :1]*area, reserve, side
    per_gram = x[:, :1]*net.weight
    H = encounters(*source, per_gram[..., 1:2], M_H*net.atomic_weight[0], "hydrogen")
    O = encounters(*source, per_gram[..., table.oxygen[5:]], table.mass, "oxygen")

    He = helium(*source, per_gram[..., 3:5], M_H*net.atomic_weight[1])
    gain = dt*(H.mass+O.mass+He.mass)
    ions, extra, used = _chemistry(net, weights, table, extra, ions, H, O, He, gain, dt)
    U, extra, heat, work, drain, bad = _mechanics(g, weights, U, extra, a, H, O, He, gain, dt)
    # Binding energy already changed when H donated to O. Irradiance
    # debits the subsequent cascade once from the diffuse heat equation.
    electrons = electron_current(H, O, He)
    electron_power = (1.5*K_B*law.electron_heat)*T[:, :1]*electrons
    heat = heat.at[:, layer].add(dt*electron_power)
    heat = heat.at[:, 0].add(dt*(O.captures @ table.defect-electron_power).sum(1))
    power, lines = O.light[..., :1], O.light[..., 1:]
    missing = jnp.maximum(0., power-(lines @ (table.groups @ net.photon))[..., None])
    rates = jnp.concatenate((O.captures, power, missing, lines), -1)
    first, second, transverse = jnp.moveaxis(O.motion[..., 1:, :], -1, 0)
    motion = jnp.stack((first+v[..., None], jnp.maximum(0., second-first**2), transverse), -1)
    transfers = jnp.stack((gain/dt, O.impulse+H.impulse+He.impulse, work/dt, heat[:, layer]/dt, drain/dt,
                           H.incident[..., 0], H.returned[..., 0], H.deposited.sum(-1),
                           H.impulse, H.energy, He.mass, He.energy, electrons, electron_power), -1)
    record = jnp.concatenate((transfers, O.incident, O.deposited), -1)
    extra = extra._replace(cx_rate=rates, cx_geometry=O.geometry, cx_total=extra.cx_total+dt*rates.sum((0, 1)),
                           beam_motion=motion, beam_rate=record, beam_total=extra.beam_total+dt*record.sum((0, 1)),
                           beam_column=skin.hydrogen)

    hot = dt*jnp.maximum(H.geometry[..., 2], O.geometry[..., 2]).sum(1)/a.mass[:, 0]
    mass = a.mass[:, layer]/weights[-1]
    burial = gain/_safe(mass*min(weights))
    change = jnp.maximum(jnp.max(hot), jnp.max(jnp.maximum(burial, used.T)))
    change = jnp.where(jnp.any(bad), jnp.inf, change)
    return U, ions, extra, heat, change/model.clouds.step_fraction
