"""H₂ photoionization, collisional breakup and optically thin line cooling."""

import jax.numpy as jnp
import numpy as np
from numpy.polynomial.polynomial import polyval

from ..radiation.atoms import EV, K_B
from . import rotation

IP = 15.4*EV  # H₂ → H₂⁺ + e⁻ [erg]


def euv(photon):
    """Photoionization area [cm²/H₂] at group energies [erg].

    Use Yan et al. (1998, 2001 erratum, doi:10.1086/322775) above
    18 eV. Their first branch turns negative near threshold. Interpolate
    Baczynski et al. (2015, Table 1, doi:10.1093/mnras/stv1906) from
    zero at 15.4 eV to the Yan value at 18 eV. Resonances are unresolved.
    """
    E = np.asarray(photon, float)/EV
    near = np.interp(E, [15.4, 15.575, 15.825, 16.075, 16.3, 16.525, 16.75,
                         16.925, 17.1, 17.425, 17.875, 18.],
                        [0., 1.15, 3., 5., 6.75, 8., 9., 9.5, 9.8, 10.1, 9.85, 9.82063])
    x = np.sqrt(np.maximum(E, 18.)/15.4)
    a = polyval(x, [-145.528, 351.394, -274.294, 74.320])
    b = polyval(x, [65.304, -91.762, 51.778, -9.364])
    c = 45.57*polyval(1./x, [1., -2.003, -4.806, 50.577, -171.044, 231.608, -81.885])
    high = np.where(E < 30., a, np.where(E < 85., b, c))*(1.e3/np.maximum(E, 18.))**3.5
    return np.where(E < 18., 1.e-18*near, 1.e-24*high)


def collisions(T, n0, nplus, ne, n2):
    """Breakups per H₂ per second, T in K and collider densities in cm⁻³.

    H I, H₂ and electrons return two H atoms. Glover & Abel (2008,
    arXiv:0803.1768), Eqs. 13–16 and Table A1, reactions 8–10. Above
    10⁵ K freeze coefficients to estimate loss in shocked gas. Proton
    density nplus is unused as charge transfer would require molecular ions.
    """
    T = jnp.clip(T, 1., 1.e5)
    x = jnp.log10(T/1.e4)
    # Critical densities count nuclei, while collision frequencies count molecules.
    r = n0*10.**(-3. + x*(.416 + .327*x)) + 2.*n2*10.**(-4.845 + x*(1.3 - 1.62*x))
    w = 1./(1. + r)

    def rate(low, high):
        # Interpolate log rates to avoid taking log of cold, vanishing rates.
        return jnp.exp(w*low + (1.-w)*high)

    H = rate(jnp.log(6.67e-12*jnp.sqrt(T)) - 1. - 63593./T, jnp.log(3.52e-9) - 43900./T)
    H2 = rate(jnp.log(5.996e-30) + 4.1881*jnp.log(T) - 5.6881*jnp.log1p(6.761e-6*T)
              - 54657.4/T, jnp.log(1.3e-9) - 53300./T)
    e = rate(jnp.log(4.49e-9) + .11*jnp.log(T) - 101858./T,
             jnp.log(1.91e-9) + .136*jnp.log(T) - 53407.1/T)
    return n0*H + n2*H2 + ne*e


def _log_cooling(T):
    """Tabulate low-density coefficients [erg cm³/s] and LTE power [erg/s]."""
    x = np.log10(T/1.e3)
    y = np.minimum(x, np.log10(6.))
    # Glover & Abel (2008), Table 8, ortho/para = 3.
    H = np.select([T <= 100., T <= 1000.], [
        polyval(x, [-16.818342, 37.383713, 58.145166, 48.656103, 20.159831, 3.847961]),
        polyval(x, [-24.311209, 3.5692468, -11.332860, -27.850082, -21.328264, -4.2519023])],
        polyval(y, [-24.311209, 4.6450521, -3.7209846, 5.9369081, -5.5108047, 1.5538288]))
    He = polyval(y, [-23.689237, 2.1892372, -.81520438, .29036281, -.16596184, .19191375])
    H2 = polyval(np.maximum(-1., y),
                 [-23.962112, 2.0943374, -.77151436, .43693353, -.14913216, -.033638326])
    # Glover (2015a, arXiv:1501.05960), Eqs. A1–A3.
    p = polyval(x, [-22.089523, 1.5714711, .015391166, -.23619985, -.51002221, .32168730])
    e = np.where(T <= 500.,
        polyval(np.maximum(-1., x), [-21.928796, 16.815730, 96.743155, 343.19180,
                                     734.71651, 983.67576, 801.81247, 364.14446, 70.609154]),
        polyval(x, [-22.921189, 1.6802758, .93310622, 4.0406627, -4.7274036,
                    -8.8077017, 8.9167183, 6.4380698, -6.3701156]))
    # Continue H₂ and electron rates below 100 K with the S(0) Boltzmann factor.
    cold = rotation.ENERGY[2]/(K_B*np.log(10.))*np.minimum(.01 - 1./T, 0.)
    # Blend the cold rotational ladder into Glover (2015b, arXiv:1504.00514), Eq. 30.
    rot = np.log10(rotation.thermal(T, ortho=.75).cooling)
    lte = polyval(x, [-20.584225, 5.0194035, -1.5738805, -4.7155769, 2.4714161,
                      5.4710750, -3.9467356, -2.2148338, 1.8161874])
    w = np.clip((T-300.)/100., 0., 1.)
    return np.stack([H, p, e+cold, H2+cold, He, (1.-w)*rot+w*lte], axis=-1)


_TABLE = _log_cooling(np.geomspace(10., 1.e4, 301))


def cooling(T, n0, nplus, ne, n2, nHe=0.):
    """Line loss [erg/s/H₂] at T [K] for H I, H⁺, e⁻, H₂, He I [cm⁻³].

    Interpolate log coefficients every 0.01 dex. Hold neutral rates above
    6000 K and all rates above 10⁴ K fixed. The harmonic interpolation
    to thermalized emission follows Glover & Abel (2008), Eq. 39. Excludes
    dissociation, which is already paid for by changing binding energy.
    """
    x = 100.*jnp.log10(jnp.clip(T, 10., 1.e4)*.1)
    i = jnp.minimum(x.astype(int), len(_TABLE)-2)
    table = jnp.asarray(_TABLE)
    log = table[i] + (x-i)[..., None]*(table[i+1]-table[i])
    H, p, e, H2, He, lte = jnp.moveaxis(10.**log, -1, 0)
    low = n0*H + nplus*p + ne*e + n2*H2 + nHe*He
    return low/(1. + low/jnp.maximum(lte, jnp.finfo(lte.dtype).tiny))
