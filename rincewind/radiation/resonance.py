"""Resonant scattering and fluorescence of an isolated pair in wind clouds."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import atomic_mass, m_p
from scipy.special import ndtr, roots_legendre

from ..absorption import SI_II_1260, SI_II_1526, Transition, _decrement, _smooth
from ..observables import Units, bin_edges, snapshot
from ._scatter import profile, sample

__all__ = ["Pair", "SI1260", "SI1526", "resonance"]


@dataclass(frozen=True)
class Pair:
    """Resonance line, fluorescent wavelength (Å), and the two rates (s⁻¹)."""

    line: Transition
    wavelength_star: float
    rate_res: float
    rate_star: float

    def __post_init__(self):
        if not isinstance(self.line, Transition):
            raise TypeError("line must be a rincewind.absorption.Transition")
        for name in ("wavelength_star", "rate_res", "rate_star"):
            value = getattr(self, name)
            if np.ndim(value) or not 0. <= float(value) < np.inf:
                raise ValueError(f"{name} must be a finite nonnegative scalar")
            object.__setattr__(self, name, float(value))
        if (self.wavelength_star <= self.line.wavelength_angstrom
                or not 0. < self.rate_res + self.rate_star < np.inf):
            raise ValueError("Need a redder fluorescent line and positive finite total decay rate")

    @property
    def p(self):
        """Probability of fluorescence at one atomic excitation."""
        return self.rate_star / (self.rate_star + self.rate_res)


# Two decays from a common upper level. Keep the repository's 1260.42 Å rounding.
SI1260 = Pair(SI_II_1260, 1265.002, 2.57e9, 4.73e8)
SI1526 = Pair(SI_II_1526, 1533.431, 3.81e8, 7.52e8)


def _capture(radius, aperture):
    """Fraction of isotropic light at r captured by a centered circle."""
    q = np.minimum(1., aperture / radius)
    return q**2 / (1. + np.sqrt((1. - q)*(1. + q)))


@dataclass(frozen=True)
class _Wind:
    """Edges in kpc and per-class, per-shell cloud properties."""

    edges: np.ndarray
    hits: np.ndarray      # Mean number of clouds hit radially across a cell
    tau: np.ndarray       # Diameter line-center optical depth for a Doppler profile
    speed: np.ndarray     # Radial speed [km/s]
    b: float              # Internal Doppler parameter [km/s]
    sigma: float          # Isotropic cloud velocity dispersion [km/s per axis]
    pair: Pair
    a: float = 0.         # Dimensionless natural width

    @classmethod
    def from_run(cls, run, *, pair, units, ion_per_h, frame=-1, X=.75, mu=.62,
                 b_turb_kms=0., sigma_cl_kms=0., damping=False):
        if not isinstance(units, Units) or not isinstance(pair, Pair):
            raise TypeError("Use rincewind.observables.Units and a resonance.Pair")
        s = snapshot(run, frame, cloud_class="all")
        if s.geometry is not None:
            raise ValueError("Scattering requires spherical geometry")
        abundance = np.broadcast_to(np.asarray(ion_per_h, float), s.vc.shape)
        if (not np.all(np.isfinite(abundance) & (abundance >= 0.))
                or not 0 < X <= 1 or not 0 < mu < np.inf
                or not 0 <= sigma_cl_kms < np.inf or not 0 <= b_turb_kms < np.inf):
            raise ValueError("Invalid abundance, composition or velocity width")
        h = X*units.mass_g / (1.e3*m_p*units.length_cm**2)
        ion = 2*s.radius * s.cloud_pressure / s.cloud_temperature * h*abundance
        b = np.sqrt(2*mu*m_p/(pair.line.atomic_mass*atomic_mass)
                    * s.cloud_temperature * units.velocity_kms**2 + b_turb_kms**2)
        tau = pair.line.strength * ion / (b*np.sqrt(np.pi))
        hits = np.pi*s.radius**2*s.cold_U[..., 4]/s.volume * np.diff(s.x)
        a = ((pair.rate_star + pair.rate_res) * pair.line.wavelength_angstrom
             * 1.e-13 / (4*np.pi*b)) if damping else 0.
        if (not 0. < b < np.inf or not np.isfinite(a)
                or not np.isfinite(hits).all() or not np.isfinite(tau).all()):
            raise ValueError("Check unit scales, line width and cloud optical depths")
        return cls(s.x*units.length_kpc, hits, tau, s.vc*units.velocity_kms, b,
                   sigma_cl_kms, pair, a)


class _Pump:
    """Direct deficit and its radial distribution, in photon equivalents (km/s).

    The central continuum has one photon per unit velocity within the supplied
    pump band. Only these photons are counted in the subsequent transfer.
    """

    def __init__(self, wind, band=(-500., 500.), samples_per_b=12):
        self.wind = w = wind
        n = max(1, int(np.ceil((band[1]-band[0])*samples_per_b/w.b)))
        if (n+1)*(len(w.edges)-1) > 16_000_000:
            raise ValueError("Pump grid too large. Narrow the band or reduce samples_per_b")
        self.v = np.linspace(*band, n+1)
        self.dv = dv = (band[1]-band[0])/n
        pad = int(np.ceil(8*w.sigma/dv))
        if n+2*pad > 2_000_000:
            raise ValueError("Padded velocity grid too large. Check band and velocity widths")
        v = band[0] + dv*np.arange(-pad, n+pad+1)
        self.k = np.zeros((len(w.edges)-1, n+1))
        for c, j in zip(*np.nonzero((w.hits > 0.) & (w.tau > 0.))):
            t = w.tau[c, j]*profile((v + w.speed[c, j])/w.b, w.a)
            k = w.hits[c, j] * _smooth(_decrement(t), w.sigma/dv)
            self.k[j] += k[pad:pad+n+1]
        self.before = np.vstack((np.zeros(n+1), self.k[:-1].cumsum(0)))
        loss = np.exp(-self.before)*(-np.expm1(-self.k))
        self.depth = loss.sum(0)
        self.weights = np.full(n+1, dv)
        self.weights[[0, -1]] *= .5
        self.shell = loss @ self.weights
        self.area = self.shell.sum()

    def captured(self, aperture, order=16):
        """Isotropic capture W_B if each absorbed photon escaped immediately.

        Integrate the fraction captured, g(r), against the first-hit measure.
        Use g(r) = integral from 0 to 1 of [g(r) >= t] dt. At fixed t we
        integrate the first hits in radius exactly, even in an opaque skin.
        """
        if not 0 <= aperture <= np.inf:
            raise ValueError("Invalid aperture")
        if not aperture:
            return 0.
        x, weight = roots_legendre(order)
        x, weight = .5*(x+1), weight*.5
        edges = self.wind.edges
        W = self.shell[edges[1:] <= aperture].sum()
        for j in np.flatnonzero((edges[1:] > aperture) & (self.shell > 0.)):
            lo, hi = edges[j:j+2]
            a = np.sqrt(_capture(hi, aperture))
            b = np.sqrt(_capture(lo, aperture)) if lo > aperture else 1.
            # Set t=y². For g(r) >= t we need r <= B/sqrt(t*(2-t)).
            y = a+x*(b-a)
            r = aperture/(y*np.sqrt(2.-y*y))
            fraction = np.clip((r-lo)/(hi-lo), 0., 1.)
            incoming = np.exp(-self.before[j]) * self.weights
            first = -np.expm1(-np.outer(fraction, self.k[j])) @ incoming
            W += a*a*self.shell[j] + 2*(b-a)*(weight*y) @ first
        return W

    def transmission(self, j, fraction, v):
        """Incoming transmission at a proposed first absorption."""
        z = np.clip((v-self.v[0])/self.dv, 0., len(self.v)-1.)
        i = np.minimum(z.astype(int), len(self.v)-2)
        t0 = self.before[j, i] + fraction*self.k[j, i]
        t1 = self.before[j, i+1] + fraction*self.k[j, i+1]
        return np.exp(-(t0 + (z-i)*(t1-t0)))


def _direct(p, edges, sigma):
    """Bin a linear interpolant with zero deficit outside the pump band."""
    pad = int(np.ceil(8*sigma/p.dv))
    if len(p.v)+2*pad > 2_000_000:
        raise ValueError("Padded velocity grid too large. Check instrumental width")
    # Pad and smooth both ends of each interval. This preserves the area
    # even if the deficit jumps at the boundary of the pump band.
    left = _smooth(np.pad(p.depth[:-1], pad), sigma/p.dv)
    right = _smooth(np.pad(p.depth[1:], pad), sigma/p.dv)
    cumulative = np.r_[0., np.cumsum(.5*(left+right))]
    x = np.clip((edges-p.v[0])/p.dv+pad, 0., len(left))
    i = np.minimum(x.astype(int), len(left)-1)
    f = x-i
    area = cumulative[i] + f*((1.-.5*f)*left[i]+.5*f*right[i])
    return np.clip(p.dv*np.diff(area)/np.diff(edges), 0., 1.)


def _bin_packets(v, w, edges, sigma):
    """Integrate each escaped packet's Gaussian response in the supplied bins."""
    if not sigma or not len(v):
        return np.histogram(v, edges, weights=w)[0]
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cumulative = np.r_[0., np.cumsum(w)]
    lo, hi = np.searchsorted(v, edges-8*sigma), np.searchsorted(v, edges+8*sigma)
    area = cumulative[lo]
    for i, (a, b) in enumerate(zip(lo, hi)):
        if a < b:
            area[i] += np.sum(w[a:b]*ndtr((edges[i]-v[a:b])/sigma))
    return np.maximum(np.diff(area), 0.)


def resonance(run, velocity_edges, *, units, pair, ion_per_h, pump_band_kms,
              aperture_kpc=np.inf, frame=-1, packets=20000, seed=0, mode="multiple",
              b_turb_kms=0., sigma_cl_kms=0., sigma_inst_kms=0., damping=False,
              dust_tau=0., dust_radius_kpc=None, X=.75, mu=.62, samples_per_b=16,
              max_order=512):
    """Scatter continuum photons from a point source in a spherical wind.

    Supply observables.Units and one isolated Pair. ion_per_h gives ground-
    state absorbers per H nucleus as in absorption(). The source is flat in
    photons per km/s. pump_band_kms specifies which incident velocities
    supply photons. velocity_edges are output bins about *each* line center.

    mode='single' stops after one decay, 'cloud' allows further scatterings
    inside that cloud and 'multiple' also draws new clouds on each free ray.
    Fluorescence always escapes. damping adds the pair's natural width.
    Optional gray dust fills a sphere with radial absorption depth dust_tau.

    Return the direct deficit, resonance and fluorescent excesses in units of
    the incident photon continuum, plus integrated photon accounts in km/s.
    Dusty results are relative to the extinguished direct continuum. See
    docs/radiation-lines.md for assumptions, errors and output conventions.
    """
    edges = bin_edges(velocity_edges, "velocity_edges")
    band = bin_edges(pump_band_kms, "pump_band_kms")
    if len(band) != 2:
        raise ValueError("pump_band_kms must be an interval (low, high)")
    if mode not in ("single", "cloud", "multiple"):
        raise ValueError("mode must be 'single', 'cloud' or 'multiple'")
    for name, value, low, high in (("packets", packets, 2, 1_000_000),
                                    ("max_order", max_order, 1, 10000),
                                    ("samples_per_b", samples_per_b, 1, 4096)):
        if not isinstance(value, (int, np.integer)) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    if not 0. <= aperture_kpc <= np.inf or not 0. <= sigma_inst_kms < np.inf:
        raise ValueError("Need nonnegative aperture and finite nonnegative instrument width")
    if (not 0. <= dust_tau < np.inf or (dust_tau and dust_radius_kpc is None)
            or (dust_radius_kpc is not None and not 0. < dust_radius_kpc < np.inf)):
        raise ValueError("Supply finite nonnegative dust_tau and a positive dust_radius_kpc for dust")
    w = _Wind.from_run(run, units=units, pair=pair, ion_per_h=ion_per_h, frame=frame,
                       b_turb_kms=b_turb_kms, sigma_cl_kms=sigma_cl_kms, X=X, mu=mu,
                       damping=damping)
    p = _Pump(w, band, samples_per_b)
    width = np.diff(edges)
    direct = _direct(p, edges, sigma_inst_kms)
    emitted = np.zeros((2, len(width)))
    captured, stderr, missed = np.zeros((3, 2))
    lost = orders = clouds = check = 0.
    if p.area:
        s = sample(p, packets, seed, mode=mode, max_order=max_order,
                   dust_radius=dust_radius_kpc if dust_tau else None)
        weight = np.exp(-dust_tau*s["extra"])
        lost = p.area*np.mean(1.-weight)
        orders, clouds, check = s["order"].mean(), s["ncloud"].mean(), s["area"]
        for k in range(2):
            branch = s["star"] == k
            use = branch & (s["impact"] <= aperture_kpc)
            missed[k] = p.area*np.mean(weight*(branch & ~use))
            captured[k] = p.area*np.mean(weight*use)
            stderr[k] = p.area*np.std(weight*use, ddof=1)/np.sqrt(packets)
            bins = _bin_packets(s["v"][use], weight[use], edges, sigma_inst_kms)
            emitted[k] = (p.area/packets)*bins/width
    return dict(velocity_kms=.5*(edges[1:]+edges[:-1]), direct=direct,
                resonant=emitted[0], fluorescent=emitted[1], flux=1.-direct+emitted[0],
                absorbed_kms=p.area, first_capture_kms=p.captured(aperture_kpc),
                direct_outside_kms=max(0., p.area-direct @ width),
                captured_kms=captured, stderr_kms=stderr, outside_aperture_kms=missed,
                outside_velocity_kms=np.maximum(captured-emitted @ width, 0.),
                dust_lost_kms=lost, packets=packets if p.area else 0,
                mean_scatterings=orders, mean_clouds=clouds, sampled_area_kms=check)
