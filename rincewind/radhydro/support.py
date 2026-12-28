"""Check whether pressure-confined clouds can neglect self-gravity and sound delays."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .. import clouds
from ..cloud_laws import tail_encounters
from ..physics import GAMMA
from . import events, interface, matter, response

G = 6.6743e-8   # Newtonian constant of gravitation [cm³ g⁻¹ s⁻²]


@partial(jax.jit, static_argnames="opt")
def _rates(p, opt, g, state):
    cfg, extra = opt.medium, state.medium
    material = jnp.column_stack((state.ions, extra.grains))
    record = matter.distribute(material, jnp.zeros(len(state.U)), cfg.layers)
    hot = jnp.column_stack((state.U, record))
    cooling = p.medium.collisions
    fields = partial(interface.cooling_times, p, opt)
    local, _ = events.conditions(g, hot, extra, cfg, cooling, fields)
    moments = {key: getattr(extra, key) for key in clouds._moments(cfg.clouds)}
    s = local(extra.cold, extra.cloud_K, extra.cloud_V, moments, state.time)
    return s, clouds._rates(s, cfg.clouds, cooling)


def cloud_rates(wind, state):
    """Instantaneous local conditions and gross exchange rates in cgs units.

    Return clouds.Local and clouds.Rates, before donor limits, collisions
    and remnant destruction. Rates have axes (stream, radial cell). The
    inverse cooling times in Local.inv_capture can have a leading path
    axis. For the amounts transferred over time use wind.transfers(state).
    """
    cfg = wind.options.medium
    if cfg is None or cfg.clouds is None or cfg.stripped is not None:
        raise ValueError("Supply a cloudy wind without detached streams")
    return _rates(wind.inputs, wind.options, wind.grid(state), state)


def _binding(mass, radius):
    """Positive self-gravitational binding [erg] of concentric uniform layers.

    Give individual masses [g] and outer radii [cm] in order from the
    center. The factorized integral of G M(<r) dm/r works for thin shells.
    """
    inner = np.pad(radius[..., :-1], [(0, 0)]*(radius.ndim-1) + [(1, 0)])
    radius = np.where(radius > 0., radius, 1.)  # empty central layers have no weight
    x = inner/radius
    d = 1.+x*(1.+x)
    inside = np.cumsum(mass, axis=-1) - mass
    cross = inside*(1.+x)/(2.*d)
    layer = mass*(2.+x*(4.+x*(6.+3.*x)))/(10.*d**2)
    return 3.*G*np.sum(mass*(cross+layer)/radius, axis=-1)



def cloud_checks(wind, state, *, previous=None, net_heat=None):
    """Gravity and pressure-balance checks, indexed by [stream, radial cell].

    virial_ratio = 3 P V / |W|, for one cloud. Both thermal and
    internal turbulent pressure support the gas. The ratio omits the
    confining surface term. With internal turbulence, thermal_virial_ratio
    excludes that support and decay_time estimates K divided by its current
    heating rate. Times are in seconds. Motions are surface speed / mean sound speed.

    A single state assumes a steady flow. Supply a previous state to
    include temporal change. inferred_motion uses the measured change in
    radius, which can also reflect changes in mean cloud mass or mixing
    of dissimilar clouds. Optional net_heat [stream, cell] is the
    net rate of heat input in erg/s after recoil and atomic binding costs.
    This estimate assumes constant individual cloud masses and numbers.
    Empty cells and points outside the earlier radial grid return NaN.
    """
    gas = wind.profile(state)
    fields = wind.phases(state)
    gamma = GAMMA
    r, P = gas["radius"], gas["total_pressure"]
    R = fields["cloud_radius"]
    streams, cells = R.shape
    if streams == 0:
        raise ValueError("The acoustic check requires pressure-confined clouds")

    def layers(name):
        return fields[name][:, 1:].reshape(cells, streams, -1).swapaxes(0, 1)

    rho = layers("density")
    mass = layers("mass")
    volumes = np.divide(mass, rho, out=np.zeros_like(mass), where=rho > 0.)
    total = volumes.sum(-1)
    total = np.where(total > 0., total, np.nan)
    radii = R[..., None]*np.cbrt(volumes.cumsum(-1)/total[..., None])
    local = P[None, :, None]
    if "cloud_pressure" in fields:
        local = fields["cloud_pressure"].reshape(cells, streams, -1).swapaxes(0, 1)
        local = np.where(local > 0., local, np.nan)
    inv_sound = np.sqrt(rho/(gamma*local))
    crossing = (np.diff(radii, axis=-1, prepend=0.)*inv_sound).sum(-1)
    u = layers("velocity")[..., 0]
    slope = u*np.gradient(np.log(P), r)
    size = np.log(np.where(R > 0., R, np.nan))
    motion = u*np.gradient(size, r, axis=-1)
    if previous is not None:
        dt = float(state.time-previous.time)
        if dt <= 0.:
            raise ValueError("Supply an earlier snapshot")
        before = wind.profile(previous)
        p0 = np.interp(r, before["radius"], np.log(before["total_pressure"]),
                       left=np.nan, right=np.nan)
        slope += (np.log(P)-p0)/dt
        old = wind.phases(previous)["cloud_radius"]
        for k, row in enumerate(np.log(np.where(old > 0., old, np.nan))):
            x0 = np.interp(r, before["radius"], row, left=np.nan, right=np.nan)
            motion[k] += (size[k]-x0)/dt
    adiabatic = -crossing*slope/(3.*gamma)
    volume = (4.*np.pi/3.)*R**3
    binding = _binding(mass*(volume/total)[..., None], radii)
    ratio = 3.*P*volume/binding
    supported = P*total
    if "cloud_pressure" in fields:
        supported = (local*volumes).sum(-1)
        ratio = 3.*supported*(volume/total)/binding
    freefall = np.sqrt(3.*np.pi*total/(32.*G*mass.sum(axis=-1)))
    result = dict(virial_ratio=ratio, freefall_time=freefall,
                  surface_volume_fraction=volumes[..., -1]/total,
                  sound_time=crossing, adiabatic_motion=adiabatic,
                  inferred_motion=crossing*motion)
    if "cloud_pressure" in fields:
        x = supported/(P*total)
        path = np.diff(radii, axis=-1, prepend=0.)
        sound = (path*np.sqrt(rho/(gamma*P[None, :, None]))).sum(-1)
        lag = wind.options.medium.response*sound*response.impedance(x, xp=np)
        result.update(pressure_ratio=x, response_time=lag,
                      response_motion=crossing*(x-1.)/(3.*gamma*lag))
    if "cloud_dispersion" in fields:
        sigma = fields["cloud_dispersion"].reshape(cells, streams, -1).swapaxes(0, 1)
        support = mass*sigma**2
        fraction = support.sum(-1)/supported
        rate = wind.options.medium.internal.decay*np.sqrt(3.)*(support*sigma).sum(-1)
        lifetime = np.divide(R*support.sum(-1), rate,
                             out=np.full_like(R, np.inf), where=rate > 0.)
        result.update(internal_fraction=fraction, thermal_virial_ratio=ratio*(1.-fraction),
                      decay_time=np.where(support.sum(-1) > 0., lifetime, np.nan))
    if net_heat is not None:
        H = gamma/(gamma-1.)*P*total
        result["required_motion"] = adiabatic+crossing*net_heat/(3.*H)
    if "cloud_tail_length" in fields:
        number = np.asarray(state.medium.cold[..., 4])
        cells_volume = np.asarray(wind.grid(state).volume)
        h = fields["cloud_head_radius"]
        L = np.where((h > 0.) & (number > 0.), fields["cloud_tail_length"], np.nan)
        radius = np.where(number > 0., R, 0.)
        result.update(tail_radius_ratio=L/r,
                      tail_pressure_change=L*abs(np.gradient(np.log(P), r)),
                      tail_encounters=tail_encounters(radius, h, L, number, cells_volume),
                      tail_covering=tail_encounters(radius, 0., L, number, cells_volume))
    return result
