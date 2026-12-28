"""Snapshot estimates of H₂ formation and direct photodissociation in cgs."""
import numpy as np

from .. import dust
from ..radiation.atoms import K_B, M_H


def grain_area(phases, model):
    """Projected grain area [cm² per H nucleus] in each shell and phase.

    Supply wind.phases(state) and wind.inputs.medium.grains. Include
    diffuse gas and every cloud layer. Empty phases have zero area.
    """
    mass = np.asarray(phases["mass"])
    if model is None:
        return np.zeros_like(mass)
    if model.area_optics is not None:
        area = np.asarray(phases["grain_area"]).sum(axis=-1)
    else:
        grains = dust.GrainState(phases["dust_mass"], phases["grain_count"])
        area = np.asarray(dust.surface(model, grains)[1]).sum(axis=-1)
    # Divide by the H inventory in this phase, using its intrinsic density.
    nuclei = mass*phases["nH"]/np.where(mass > 0., phases["density"], 1.)
    return np.divide(area, nuclei, out=np.zeros_like(area), where=mass > 0.)


def formation(T, Tgrain, area, *, efficiency=1.):
    """Grain formation coefficient R [cm³/s] in cold gas.

    Temperatures are in K, projected grain area in cm² per H nucleus.
    R nH nHI molecules form per cm³ per second. Efficiency is the
    fraction of sticking atoms that return in H₂. Inputs broadcast.
    """
    T, Tgrain, area, efficiency = np.broadcast_arrays(T, Tgrain, area, efficiency)
    if (any(np.any(~np.isfinite(x) | (x < 0.)) for x in (T, Tgrain, area, efficiency))
            or np.any(T == 0.) or np.any(efficiency > 1.)):
        raise ValueError("Check temperatures, grain area and catalytic efficiency")
    speed = np.sqrt(8*K_B*T/(np.pi*M_H))
    t = T/100.
    sticking = 1./(1. + .4*np.sqrt(t + Tgrain/100.) + .2*t + .08*t*t)
    return .5*area*speed*sticking*efficiency


def bounds(dt, nH, R, column, flux, *, ion_max, f0=0., yield_max=1.):
    """Lower and upper fractions of H nuclei in H₂ after dt [s].

    For a closed sphere with uniform, constant nH [cm⁻³] and R [cm³/s],
    supply the H nuclei column across its diameter [cm⁻²]. Bound the
    external scalar LW flux [photons/cm²/s] by flux and the H⁺ fraction
    by ion_max throughout. Permit at most yield_max breakups per incident
    photon on average. Exclude other sources and sinks. Inputs broadcast.
    """
    values = np.broadcast_arrays(dt, nH, R, column, flux, ion_max, f0, yield_max)
    dt, nH, R, column, flux, ion_max, f0, yield_max = values
    if (any(np.any(~np.isfinite(x) | (x < 0.)) for x in values)
            or np.any(column == 0.) or np.any(nH == 0.)
            or any(np.any(x > 1.) for x in (ion_max, f0, yield_max))):
        raise ValueError("Check time, rates, density, diameter column and fractions")
    a = 2.*nH*R
    formed = -np.expm1(-a*dt)
    duration = np.divide(formed, a, out=np.array(dt, dtype=float), where=a > 0.)
    upper = f0 + (1.-f0)*formed
    lower = upper - ion_max*formed - (3.*yield_max*flux/column)*duration
    return np.maximum(lower, 0.), upper
