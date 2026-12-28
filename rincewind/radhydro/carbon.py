"""Cold H₂ and carbon chemistry on a prescribed trajectory.

Based on Gong, Ostriker & Wolfire (2017), Tables 1 and 2
(https://arxiv.org/pdf/1610.09023#page=21). See docs/carbon.md.
"""
from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp

from . import lyman_werner as lw


class State(NamedTuple):
    """Particles per H nucleus. Suffix p denotes positive charge."""

    H: float = 1.
    Hp: float = 0.
    H2: float = 0.
    H2p: float = 0.
    H3p: float = 0.
    He: float = .1
    Hep: float = 0.
    C: float = 0.
    Cp: float = 1.6e-4
    CH: float = 0.
    CO: float = 0.
    HCOp: float = 0.
    O: float = 3.2e-4
    Op: float = 0.
    OH: float = 0.
    Si: float = 0.
    Sip: float = 1.7e-6
    ice: float = 0.   # CO on grains

    @property
    def electrons(self):
        return self.Hp + self.H2p + self.H3p + self.Hep + self.Cp + self.HCOp + self.Op + self.Sip

    @property
    def nuclei(self):
        """Inventories of H, He, C, O and Si including CO ice."""
        paired = self.CO + self.HCOp + self.ice
        return (self.H + self.Hp + 2*(self.H2+self.H2p) + 3*self.H3p
                + self.CH + self.OH + self.HCOp, self.He+self.Hep,
                self.C+self.Cp+self.CH+paired, self.O+self.Op+self.OH+paired,
                self.Si+self.Sip)


class Gas(NamedTuple):
    """K, nuclei/cm³, grain H₂ coefficient [cm³/s] and primary CR rate [s⁻¹/H].

    grains scales the interstellar grain-assisted ion recombination rates.
    freeze and release are first-order CO adsorption and desorption rates [s⁻¹].
    """

    T: float
    nH: float
    formation: float
    zeta: float
    grains: float = 1.
    freeze: float = 0.
    release: float = 0.


class Light(NamedTuple):
    """Local rates [s⁻¹ per target], with the charging field in Habing units.

    C, Si, H, He and H2ion denote ionization. H2, CO, CH and OH denote
    dissociation. Supply already attenuated rates, summed over directions.
    """

    H2: float = 0.
    C: float = 0.
    CO: float = 0.
    CH: float = 0.
    OH: float = 0.
    Si: float = 0.
    habing: float = 0.
    H: float = 0.
    He: float = 0.
    H2ion: float = 0.


# ¹²CO, Visser et al. (2009), Table 5. Rows are H₂, columns CO.
# https://arxiv.org/pdf/0906.3699#page=11
_CO = np.log([
    [1., .808, .525, .2434, .05467, .01362, .003378, .000524],
    [.8176, .6347, .3891, .1787, .04297, .01152, .002922, .0004662],
    [.7223, .5624, .3434, .154, .03515, .009231, .002388, .0003899],
    [.326, .281, .1953, .08726, .01907, .004768, .00115, .0001941],
    [.01108, .01081, .009033, .004441, .001102, .0002644, .00007329, .00001437],
    [3.938e-7, 3.938e-7, 3.936e-7, 3.923e-7, 3.901e-7, 3.893e-7, 3.890e-7, 3.875e-7],
])


def _index(N, first, last):
    """Linear from zero to first. Each subsequent interval spans one decade."""
    x = N/first
    x = np.minimum(last, np.minimum(x, 1.) + np.log10(np.maximum(x, 1.)))
    i = np.minimum(last-1, x.astype(int))
    return i, x-i


def shielding(NH2, NC, NCO, *, b=3.):
    """H₂, C and CO factors on one ray before dust attenuation.

    Columns count particles per cm². b [km/s] applies to H₂ dissociation.
    The CO fit uses fixed excitation and widths, and holds its last value
    above 10²³ H₂ or 10¹⁹ CO per cm². Inputs broadcast.
    """
    NH2, NC, NCO = np.broadcast_arrays(NH2, NC, NCO)
    if any(np.any(~np.isfinite(a) | (a < 0)) for a in (NC, NCO)):
        raise ValueError("Need finite nonnegative columns")
    pair = lw.shielding(NH2, b)
    y = 2.8e-22*NH2
    atom = np.exp(-1.6e-17*NC-y)/(1.+y)
    i, u = _index(NH2, 1.e19, 5)
    j, v = _index(NCO, 1.e13, 7)
    left = (1-u)*_CO[i, j] + u*_CO[i+1, j]
    right = (1-u)*_CO[i, j+1] + u*_CO[i+1, j+1]
    return pair, atom, np.exp((1-v)*left + v*right)


def draine(chi, Av=0., NH2=0., NC=0., NCO=0.):
    """Gong et al. FUV prescription for incident Draine field chi and Av [mag]."""
    if any(np.any(~np.isfinite(v) | (np.asarray(v) < 0.)) for v in (chi, Av)):
        raise ValueError("Need finite nonnegative field and extinction")
    pair, atom, co = shielding(NH2, NC, NCO)

    def field(gamma):
        return chi*np.exp(-gamma*np.asarray(Av))

    return Light(lw.DRAINE_RATE*pair*field(4.18), 3.5e-10*atom*field(3.76),
                 2.4e-10*co*field(3.88), 9.1e-10*field(2.12), 3.8e-10*field(2.66),
                 4.5e-9*field(2.61), 1.7*field(1.87))


def _recombine(gas, ne, habing):
    """Total gas and grain rates per ion for H⁺, He⁺, C⁺ and Si⁺ [s⁻¹]."""
    T = gas.T
    log = np.log10(T)
    hydrogen = 2.753e-14*(315614/T)**1.5*(1+(115188/T)**.407)**-2.242
    helium = 1.e-11*T**-.5*(11.19 + log*(-1.676 + log*(-.2852+.04433*log)))
    a, b = np.sqrt(T/.006670), np.sqrt(T/1.943e6)
    g = .7849 + .1597*np.exp(-49550/T)
    carbon = 2.995e-9/(a*(1+a)**(1-g)*(1+b)**(1+g))
    carbon += T**-1.5*(6.346e-9*np.exp(-12.17/T) + 9.793e-9*np.exp(-73.8/T)
                        + 1.634e-6*np.exp(-15230/T))

    # Limit the low-field extrapolation as in Hunter et al. (2023), App. A.
    psi = np.maximum(100., habing*np.sqrt(T)/np.maximum(ne, 1.e-30))

    def grain(a, b, c, d, e, f, g):
        return .6e-14*gas.grains*gas.nH*a/(1+b*psi**c*(1+d*T**e*psi**(-f-g*np.log(T))))

    return (ne*hydrogen + grain(12.25, 8.074e-6, 1.378, 508.7, .01586, .4723, 1.102e-5),
            ne*helium + grain(5.572, 3.185e-7, 1.512, 5115., 3.903e-7, .4956, 5.494e-7),
            ne*carbon + grain(45.58, .006089, 1.128, 433.1, .04845, .812, 1.333e-4),
            ne*1.46e-10*T**-.62 + grain(2.166, 5.678e-8, 1.874, 43750., 1.635e-6, .8964, 7.538e-5))


def rates(x, gas, uv):
    """Time derivatives [s⁻¹] of State in prescribed Gas and Light.

    Assume nonnegative inputs with 10 ≤ T ≤ 300 K and neutral gas.
    Fields may also be NumPy arrays with compatible shapes.
    """
    n, T, z = gas.nH, gas.T, gas.zeta
    ne = n*x.electrons
    h, he, c, si = _recombine(gas, ne, uv.habing)
    ion = z*(2.3*x.H2 + 1.5*x.H)
    secondary = 2*x.H2*z
    hp = (ion + uv.H)*x.H - h*x.Hp
    hep = (1.1*z + uv.He)*x.He - he*x.Hep
    cp = (3.85*z + 560*secondary + uv.C)*x.C - c*x.Cp
    sip = (8400*secondary + uv.Si)*x.Si - si*x.Sip

    # H₂⁺ feeds H₃⁺ in molecular gas and H⁺ in atomic gas.
    he_h2 = 1.26e-13*np.exp(-22.5/T)*n*x.Hep*x.H2
    he_pair = 7.2e-15*n*x.Hep*x.H2
    pairs = (2*ion + uv.H2ion)*x.H2 + he_pair
    proton = 6.4e-10*n*x.H2p*x.H
    triple = 1.76e-9*T**.042*np.exp(-T/46600)*n*x.H2p*x.H2
    h2p = pairs - proton - triple
    h3_e = 1.3e-6*T**-.52*ne*x.H3p
    h3_c = (1.04e-9*(300/T)**.00231 + T**-1.5*(
        3.40e-8*np.exp(-7.62/T) + 6.97e-9*np.exp(-1.38/T)
        + 1.31e-7*np.exp(-26.6/T) + 1.51e-4*np.exp(-8110/T)))*n*x.H3p*x.C
    h3_o = 1.99e-9*T**-.190*n*x.H3p*x.O
    h3_co = 1.7e-9*n*x.H3p*x.CO
    h3p = triple - h3_e - h3_c - h3_o - h3_co

    # Charge exchange and competition between OH formation and recombination.
    exchange = n*((1.1e-11*T**.517+4.e-10*T**.00669)*np.exp(-227/T)*x.Hp*x.O
                  - (4.99e-11*T**.405+7.5e-10*T**-.458)*x.Op*x.H)
    op_h2 = 1.6e-9*n*x.Op*x.H2
    r = x.H2/np.maximum(x.H2+(5.3e-6/6.e-10)*T**-.5*x.electrons, 1.e-30)
    he_oh = 1.35e-9*(.62+45.41*T**-.5)*n*x.Hep*x.OH
    op = exchange + he_oh - op_h2
    hp = hp + he_h2 + proton - exchange

    # CO formation through CH, OH and HCO⁺, and breakup by photons and He⁺.
    cp_h2 = 3.30e-13*T**-1.3*np.exp(-23/T)*n*x.Cp*x.H2
    ch_h = 2.81e-11*T**.26*n*x.CH*x.H
    ch_o = 7.7e-11*n*x.CH*x.O
    cp_oh = 9.15e-10*(.62+45.41*T**-.5)*n*x.Cp*x.OH
    c_oh = 7.95e-10*T**-.339*np.exp(.108/T)*n*x.C*x.OH
    hco_e = 1.06e-5*T**-.64*ne*x.HCOp
    he_co = 1.6e-9*n*x.Hep*x.CO
    hep = hep - he_h2 - he_pair - he_oh - he_co
    cp = cp + he_co - cp_h2 - cp_oh
    ch = .7*cp_h2 + h3_c - ch_h - ch_o - uv.CH*x.CH
    oh = r*(h3_o+op_h2) - cp_oh - c_oh - he_oh - (uv.OH+3.5e-11*n*x.O)*x.OH
    hco = cp_oh + h3_co - hco_e
    ice = gas.freeze*x.CO - gas.release*x.ice
    co = ch_o + c_oh + hco_e - (uv.CO+90*secondary)*x.CO - he_co - h3_co - ice
    h2 = (gas.formation*n*x.H - uv.H2*x.H2 - pairs - he_h2 + proton - triple
          + (4.54/13)*h3_e + h3_c + h3_o + h3_co - op_h2 - cp_h2 + ch_h)

    # One H nucleus in each pseudo-species CH and OH.
    H = -hp - 2*(h2+h2p) - 3*h3p - ch - oh - hco
    C = -cp - ch - co - hco - ice
    O = -op - oh - co - hco - ice
    return State(H, hp, h2, h2p, h3p, -hep, hep, C, cp, ch, co, hco,
                 O, op, oh, -sip, sip, ice)


def follow(initial, times, sources, *, tol=1.e-7):
    """Integrate one closed parcel from t=0. Return State arrays at times [s].

    sources(t, state) returns Gas and Light, including on trial steps.
    Small numerical errors in trace abundances remain in the output.
    """
    times = np.atleast_1d(times)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or times[0] < 0 or times[-1] <= 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("Expected increasing nonnegative times in seconds")
    if (not np.isfinite(initial).all() or min(initial) < 0. or not 0. < tol < 1.
            or abs(initial.nuclei[0]-1.) > 1.e-10):
        raise ValueError("Check initial inventories per H and tolerance")

    def fun(t, y):
        x = State(*np.maximum(y, 0.))
        gas, uv = sources(t, x)
        if (not 10. <= gas.T <= 300. or gas.nH <= 0. or min(gas+uv) < 0.
                or not np.isfinite(gas+uv).all()):
            raise ValueError("Need cold gas and nonnegative finite rates")
        return rates(x, gas, uv)

    result = solve_ivp(fun, (0., times[-1]), initial, method="BDF", t_eval=times,
                       rtol=tol, atol=tol*1.e-8)
    if not result.success:
        raise ArithmeticError(result.message)
    if result.y.min() < -tol*1.e-5:
        raise ArithmeticError("Negative abundance in cold parcel")
    return State(*result.y)
