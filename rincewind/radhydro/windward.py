"""Limit cloud uptake when changing the shape at fixed projected area."""

import numpy as np

from .. import cloud_ratios
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import composition, entropy_drive, matter, support

CP = GAMMA/(GAMMA-1.)


def _ionization_cost(wind, local):
    """Bound the cold edge's chemical energy above that of the incident wind."""
    if wind.options.mode != "nei":
        return 0.
    cfg, p = wind.options.medium, wind.inputs
    net, grid = p.plasma, p.medium.capture
    ni = len(net.weight)
    hot = matter.layers(np.asarray(local.passive_hot), cfg.layers)[..., :ni].sum(-2)
    cold = matter.feed(np.asarray(local.passive_cold), cfg.layers, cfg.exchange_depth, ni)
    particles = cold @ np.asarray(net.weight+net.electrons)
    logT = np.log10(np.asarray(local.temperature)/(K_B*np.where(particles > 0., particles, 1.)))
    cost = np.asarray(grid.binding)
    if composition.variable(p):
        # The edge temperature is fixed. Its CIE energy is linear in
        # elemental abundances so one of the two pure donors maximizes it.
        energy = np.stack([np.interp(logT, grid.logT, row) for row in cost.T], axis=-1)
        def value(ions):
            return np.sum((ions @ np.asarray(net.members))*energy, axis=-1)
        edge = np.maximum(value(hot), value(cold))
    else:
        edge = np.interp(logT, grid.logT, cost.sum(-1))
    return np.maximum(0., edge - hot @ np.asarray(net.binding))/CP


def _shock(mu, mach2):
    """Reciprocal compression and downstream speed in units of incident speed."""
    b = .25 + .75/np.maximum(1., mu**2*mach2)
    speed = np.sqrt(1.-mu**2*(1.-b**2))
    return b, speed


def _extra_flux(cfg, s, ambient, correction, intervals):
    """Bound the extra mass per unit *projected* area using angular intervals."""
    clouds = cfg.clouds
    rho, u = np.asarray(s.rho), np.abs(s.slip)
    theta = np.asarray(s.pressure)/rho
    variance = np.asarray(s.shock_variance)
    mach2 = u**2/(GAMMA*(theta+variance))
    rim = 1./np.sqrt(np.maximum(1., mach2))
    sound = clouds.f_cool*rho*np.sqrt(GAMMA*theta)
    face = np.asarray(s.cold_pressure/s.temperature)*np.sqrt(s.face_variance)
    marker = np.asarray(cloud_ratios.blends(s, clouds).hot[0])
    best = np.zeros_like(ambient)

    lo, speed = rim, np.ones_like(u)
    for i in range(1, intervals+1):
        # Stress and the incident flux are largest at the right endpoint.
        # The correction and returning cloud flux use the left endpoint.
        thermal = theta+.5*u**2*(1.-speed**2)/CP
        hi = rim+(1.-rim)*(i/intervals)
        b, speed = _shock(hi, mach2)
        penalty = 1.-correction/(thermal+variance)
        scale = b*u*speed*penalty
        stress = cfg.shear_drive.correlation*rho*variance
        stress = np.divide(stress, scale, out=np.full_like(u, np.inf), where=scale > 0.)
        if clouds.law.donor_ratio == "enthalpy":
            ratio = thermal/np.asarray(s.temperature)
            marker = clouds.f_cool/(clouds.f_cool+clouds.f_mix*np.sqrt(ratio))
        scale = np.sqrt((4.+marker)*(1.-marker))
        flow = np.divide(face*marker, scale, out=np.full_like(u, np.inf), where=scale > 0.)
        ceiling = np.minimum(np.minimum(flow, stress), np.minimum(sound, rho*u*hi))
        best = np.maximum(best, (ceiling-ambient)/lo)
        lo = hi
    return np.where(np.asarray(s.active) & (mach2 > 1.), best, 0.)


def windward_bounds(wind, state, *, intervals=128):
    """Uptake [g/s] and incoming mechanical power [erg/s] by stream and cell.

    Compare the current round head, a surface at ambient pressure and
    upper bounds for any face with the same exposed area and silhouette.
    Each wind ray may hit the face only once. All other gas sees ambient
    conditions. Double intervals to tighten the bounds. Use EntropyDrive
    with shock_pressure and at least two annuli. See docs/windward-cloud.md.
    Alternative shapes can redistribute the donor masses. The ambient
    and maximum rates omit the restriction on the combined layer inventory.
    """
    cfg = wind.options.medium
    if (cfg is None or not isinstance(cfg.shear_drive, entropy_drive.EntropyDrive)
            or not cfg.clouds.law.shock_pressure or cfg.clouds.law.annuli < 2):
        raise ValueError("Use a windward head with EntropyDrive and shock pressure")
    if cfg.molecular is not None or cfg.clouds.law.supply != "unlimited":
        raise ValueError("Use atomic donors without sharing the wind between clouds")
    if not isinstance(intervals, int) or intervals < 1:
        raise ValueError("Use at least one angular interval")

    s, rates = support.cloud_rates(wind, state)
    law = cfg.clouds.law
    area = 4.*np.pi*np.asarray(s.radius**2*s.N)
    disk = .25*area*np.cbrt(s.retained)**2
    area *= np.asarray(law.exposed(s))
    unshocked = area*np.asarray(cloud_ratios.weights(s, law)[0][0])
    mass = np.asarray(rates.grow*law.shares(s))
    ambient = mass[0]
    if s.layer_demand is not None:
        free = s._replace(layer_demand=None)
        ambient = np.asarray(law(free, cfg.clouds, None).grow*law.shares(free)[0])
    flux = np.divide(ambient, unshocked, out=np.zeros_like(area), where=unshocked > 0.)
    base = area*flux
    upper = base.copy()
    if cfg.clouds.f_cool > 0.:
        correction = _ionization_cost(wind, s)
        upper += disk*_extra_flux(cfg, s, flux, correction, intervals)

    # Include the net enthalpy of random motions but no atomic binding.
    # A higher pressure leaves at least as much energy in cloud motion.
    blend = cloud_ratios.blends(s, cfg.clouds)
    _, cloud, hot = entropy_drive.edges(cfg, s, blend)
    energy = CP*(s.pressure/s.rho-s.temperature+hot-cloud)+.5*s.slip**2
    energy = np.maximum(0., energy)
    return dict(uptake=mass.sum(0), ambient_uptake=base, maximum_uptake=upper,
                power=(mass*energy).sum(0), ambient_power=base*energy[0],
                maximum_power=upper*energy[0])
