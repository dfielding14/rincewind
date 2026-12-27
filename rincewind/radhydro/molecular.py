"""Time-dependent grain formation and UV breakup of H₂ in a cold sphere."""

from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ..radiation.atoms import EV, K_B
from . import h2, lyman_werner as lw, rotation


class Gas(NamedTuple):
    """Uniform gas in K and cm⁻³, diameter H column in cm⁻² and nuclei fractions."""

    temperature: float
    nH: float
    column: float
    atomic: float
    molecular: float


class Light(NamedTuple):
    """Primary LW photon rates per H per s, resolved by group."""

    incident: np.ndarray     # external plus any internal photons
    pumped: np.ndarray
    continuum: np.ndarray
    escaped: np.ndarray
    energy: np.ndarray       # erg per photon


def light(gas, flux, opacity, *, photon=12.4*EV, born=0., b=2.):
    """Share primary LW photons among molecules, continuum and escape.

    Use the scalar flux [cm⁻² s⁻¹] outside the cloud and dust + atomic
    absorption area [cm²/H]. 'born' is internal emission [photons/H/s].
    Each spectral group uses the same template for unresolved lines.
    """
    if not (0. < gas.column < np.inf and 0. <= gas.molecular <= 1.):
        raise ValueError("Supply a positive diameter column and a molecular nuclei fraction")
    flux, opacity, photon, born, b = np.broadcast_arrays(flux, opacity, photon, born, b)
    if (any(np.any(~np.isfinite(v) | (v < 0.)) for v in (flux, opacity, photon, born))
            or np.any((photon < 11.2*EV) | (photon >= 13.6*EV))):
        raise ValueError("Supply nonnegative LW fluxes and opacities in 11.2–13.6 eV")
    incident = 1.5*flux/gas.column
    args = .5*gas.molecular*gas.column, opacity*gas.column, b
    rates = incident*np.asarray(lw.competition(*args))
    if np.any(born):
        rates += born*np.asarray(lw.competition(*args, internal=True))
    return Light(incident+born, *rates, photon)


class Sources(NamedTuple):
    """Projected grain area [cm²/H], grain temperature [K] and LW rates."""

    area: float
    Tgrain: float
    light: Light
    other_heat: float = 0.      # signed net power from other channels [erg/s/H]


class Rates(NamedTuple):
    """Gross events [s⁻¹/H] and molecular energy transfers [erg/s/H]."""

    formed: float
    broken: float
    heat: float
    cooling: float
    absorbed: float
    emitted: float


def rates(gas, source, *, efficiency=1., formation_heat=.2*EV, ortho=None):
    """Grain formation, LW dissociation and rotational cooling per H nucleus.

    Supply energy retained by the gas per formation in erg. Each breakup
    heats the gas by 0.4 eV. Count all molecular absorptions, including
    those without breakup. 'emitted' counts energy leaving the molecular
    gas for grains or radiation, including rotational cooling. Excludes
    source.other_heat.
    """
    if not 0. <= formation_heat <= rotation.D0:
        raise ValueError("Formation heat must lie between zero and the binding energy")
    R = h2.formation(gas.temperature, source.Tgrain, source.area, efficiency=efficiency)
    formed = R*gas.nH*gas.atomic
    broken = lw.YIELD*np.sum(source.light.pumped)
    absorbed = np.sum(source.light.pumped*source.light.energy)
    heat = formed*formation_heat + broken*.4*EV
    cool = .5*gas.molecular*rotation.thermal(gas.temperature, ortho).cooling
    emitted = (rotation.D0-formation_heat)*formed + absorbed-(rotation.D0+.4*EV)*broken + cool
    return Rates(formed, broken, heat, cool, absorbed, emitted)


def follow(T, nH, column, times, sources, *, isobaric=False, f0=0., ion=0.,
           other=.1, efficiency=1., formation_heat=.2*EV, ortho=None, tol=1.e-7):
    """Follow a closed, dense 10–300 K sphere at fixed density or pressure.

    T [K], nH [cm⁻³] and H diameter column [cm⁻²] set the initial state.
    Supply increasing output times [s] and a function sources(time, Gas)
    returning Sources. 'f0' and 'ion' count nuclei in H₂ and H⁺ per H.
    H⁺ and its electrons are fixed. 'other' counts all remaining particles
    besides hydrogen and its electrons per H. 'ortho' fixes the ortho
    fraction of H₂ or allows spin equilibrium when None.

    Energies [erg/H] include translation, rotation, binding and, for
    isobaric evolution, PV. Counts and energies exchanged since time zero
    are per H. Tiny negative trace fractions within tol are retained to
    allow budget checks. See docs/molecular.md for assumptions.
    """
    times = np.atleast_1d(times)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or times[0] < 0. or times[-1] <= 0. or np.any(np.diff(times) <= 0.)):
        raise ValueError("Expected increasing nonnegative times in seconds")
    if not (10. <= T <= 300. and 0. < nH < np.inf and 0. < column < np.inf
            and 0. <= ion <= 1. and 0. <= f0 <= 1.-ion and 0. <= other < np.inf
            and 0. <= formation_heat <= rotation.D0 and 0. < tol < 1.):
        raise ValueError("Check the initial gas, formation energy and tolerance")

    particles = 1.+ion+other
    C = (2.5 if isobaric else 1.5)*K_B

    def thermal(T, m):
        # Two H atoms become one rotating particle.
        return C*(particles-m)*T + m*rotation.thermal(T, ortho).energy

    e0 = thermal(T, .5*f0)

    def gas(m, e):
        # Keep nonlinear solver trials physical. Check the accepted states below.
        m = np.clip(m, 0., .5*(1.-ion))
        trial = np.clip(e, thermal(10., m), thermal(300., m))
        temp = brentq(lambda x: thermal(x, m)-trial, 10., 300.)
        scale = (particles-.5*f0)*T/((particles-m)*temp) if isobaric else 1.
        return Gas(temp, nH*scale, column*scale**(2./3.), 1.-ion-2.*m, 2.*m)

    def rhs(t, y):
        q = gas(y[0], e0*y[1])
        source = sources(t, q)
        uv, extra = source.light, source.other_heat
        formed, broken, heat, cool, absorbed, emitted = rates(
            q, source, efficiency=efficiency, formation_heat=formation_heat, ortho=ortho)
        return [formed-broken, (heat-cool+extra)/e0, formed, broken,
                absorbed/e0, emitted/e0, cool/e0, extra/e0,
                np.sum(uv.incident), np.sum(uv.continuum), np.sum(uv.escaped)]

    initial = [.5*f0, 1.] + [0.]*9
    sol = solve_ivp(rhs, (0., times[-1]), initial, method="Radau",
                    dense_output=True, rtol=tol, atol=tol*1.e-5)
    if not sol.success:
        raise ArithmeticError(sol.message)
    output = sol.sol(times)
    for m, e in (sol.y[:2], output[:2]):
        if (np.min(m) < -tol or np.max(2.*m+ion) > 1.+tol
                or np.any(e*e0 < thermal(10., m)*(1.-tol))
                or np.any(e*e0 > thermal(300., m)*(1.+tol))):
            raise ArithmeticError("Cloud left the 10–300 K or hydrogen fraction range")

    m, e, made, broken, absorbed, emitted, cool, extra, hit, cont, out = output
    temp, n, N, _, _ = np.array([gas(x, u*e0) for x, u in zip(m, e)]).T
    return dict(time=times, temperature=temp, nH=n, column=N, molecular=2.*m,
                atomic=1.-ion-2.*m, formed=made, broken=broken, thermal=e*e0,
                binding=-rotation.D0*m, absorbed=absorbed*e0, emitted=emitted*e0,
                cooling=cool*e0, other_heat=extra*e0, incident=hit,
                pumped=broken/lw.YIELD, continuum=cont, escaped=out)
