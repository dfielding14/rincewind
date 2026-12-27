"""Column densities and direct-beam absorption by Poisson-distributed spheres."""

from dataclasses import dataclass

import numpy as np
from scipy import constants
from scipy.signal import fftconvolve
from scipy.special import erf

from .observables import bin_edges, snapshot

C_KMS = constants.c / 1.e3
MP_G = constants.m_p * 1.e3
RE_CM = constants.physical_constants["classical electron radius"][0] * 1.e2


@dataclass(frozen=True)
class Transition:
    """Vacuum wavelength in Å, absorption oscillator strength and ion mass in u."""

    wavelength_angstrom: float
    oscillator_strength: float
    atomic_mass: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if np.ndim(value) or not 0 < float(value) < np.inf:
                raise ValueError(f"{name} must be a finite, positive scalar")
            object.__setattr__(self, name, float(value))

    @property
    def strength(self):
        """Velocity-integrated cross section in cm² km/s."""
        return np.pi * RE_CM * C_KMS * self.oscillator_strength * self.wavelength_angstrom * 1.e-8


SI_II_1260 = Transition(1260.42, 1.22, 28.085)
SI_II_1526 = Transition(1526.707, .133, 28.085)


def _decrement(t):
    """Average 1-exp(-t*x) over chords with fractional length x and PDF 2x."""
    out = np.empty_like(t)
    small = t < .02
    x = t[small]
    out[small] = x*(2/3 + x*(-1/4 + x*(1/15 + x*(-1/72 + x/420))))
    x = t[~small]
    out[~small] = 1. + 2.*(np.expm1(-x) + x*np.exp(-x))/x**2
    return out


def _rays(s, impact, source, order, speed, width):
    """Pencil ray or area quadrature over a uniform disk in the sky plane."""
    if not source:
        yield impact, 1.
        return
    populated = np.any(s.radius > 0, axis=0)
    faces = s.x[np.r_[populated, False] | np.r_[False, populated]]
    fastest = np.max(abs(speed), axis=0)
    at_face = np.maximum(np.r_[fastest, 0.], np.r_[0., fastest])
    knots = np.unique(np.r_[0., np.minimum(source, faces)])
    x, weight = np.polynomial.legendre.leggauss(order)
    for a, b in zip(knots[:-1], knots[1:]):
        # p² = b² - (b²-a²)t² makes the chord through face b linear in t.
        # Any disk area outside the last populated shell contributes zero loss.
        area = (b-a)*(b+a)
        # At each shell face r >= b, bound |dv_los / dt| by its value at t=1.
        # Without this refinement a fast thin shell can look like many lines.
        r = s.x[s.x >= b]
        slope = at_face[s.x >= b]*area/(r*np.sqrt((r-a)*(r+a)))
        n = max(1, int(np.ceil(slope.max()/(4.*width))))
        cuts = np.linspace(0., 1., n+1)
        # Resolve the long grazing paths through a thin shell just outside b.
        # At the next face c, z² = (c²-b²) + area*t². Split the first panel
        # until both terms are comparable at its end.
        if b < faces[-1]:
            c = faces[np.searchsorted(faces, b, side="right")]
            scale = np.sqrt((c-b)*(c+b)/area)
            while cuts[1] > 2*scale:
                cuts = np.insert(cuts, 1, .5*cuts[1])
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            t = lo + .5*(x+1.)*(hi-lo)
            yield from zip(np.sqrt(b*b-area*t*t), area/source**2 * t*weight*(hi-lo))


def _sightline(s, impact, speed, width, background):
    """Class and cell indices, path length, radius and Doppler shift."""
    z = np.sqrt(np.maximum(0., (s.x-impact)*(s.x+impact)))
    faces = z
    if impact and z[-1] > 0:
        # Split further in angle so |delta v_los| is at most one line width.
        n = max(1, int(np.ceil(.5*np.pi*np.max(abs(speed))/width)))
        more = impact*np.tan(.5*np.pi*np.arange(1, n)/n)
        # Even for static gas, resolve the curvature of r(z) near the tangent.
        # In asinh(z/p), each segment has dz at most about a quarter radius.
        u = np.arcsinh(z[[0, -1]]/impact)
        m = max(3, int(np.ceil(4*(u[1]-u[0]))))
        more = np.r_[more, impact*np.sinh(np.linspace(*u, m+1)[1:-1])]
        faces = np.union1d(z, more[(more > z[0]) & (more < z[-1])])
    mid, dz = .5*(faces[1:]+faces[:-1]), np.diff(faces)
    shell = np.searchsorted(z[1:], mid)
    # Each class on the ray sees the same geometry but has its own speed.
    cloud, use = np.nonzero((dz > 0) & (s.radius[:, shell] > 0))
    # Three-point Gauss-Legendre rule along each segment.
    cloud = np.repeat(cloud, 3)
    shell = np.repeat(shell[use], 3)
    half = .5*dz[use, None]
    pos = (mid[use, None] + half*np.array([-np.sqrt(.6), 0., np.sqrt(.6)])).ravel()
    length = (half*np.array([5/9, 8/9, 5/9])).ravel()
    radius = np.hypot(impact, pos)
    v = -speed[cloud, shell]*pos/radius
    if background:
        cloud, shell = np.tile(cloud, 2), np.tile(shell, 2)
        length, radius, v = np.tile(length, 2), np.tile(radius, 2), np.r_[v, -v]
    return (cloud, shell), length, radius, v


def _smooth(values, sigma):
    """Convolve a decrement or effective optical depth on a padded uniform grid."""
    if sigma < .125:
        return values
    n = int(np.ceil(8*sigma))
    k = np.exp(-.5*(np.arange(-n, n+1)/sigma)**2)
    return np.maximum(fftconvolve(values, k/k.sum(), mode="same"), 0.)


def _bin_average(edges, grid, values):
    """Integrate the linear interpolant in arbitrary bins without differencing tails."""
    nodes = np.union1d(edges, grid[(grid > edges[0]) & (grid < edges[-1])])
    y = np.interp(nodes, grid, values)
    area = .5*np.diff(nodes)*(y[1:]+y[:-1])
    return np.add.reduceat(area, np.searchsorted(nodes, edges[:-1]))/np.diff(edges)


def absorption(run, velocity_edges, *, units, line, ion_per_h, frame=-1, impact_kpc=0.,
               source_radius_kpc=0., background=False, b_turb_kms=0., sigma_cl_kms=0.,
               sigma_inst_kms=0., X=.75, mu=.62, ray_order=8, samples_per_b=16,
               view="spherical"):
    """Model one isolated line in the cold phase of a coupled wind snapshot.

    Supply a Transition, observables.Units, km/s bin edges and the number of
    absorbers per H nucleus (scalar, per cell or per class and cell).
    Outflows on the near side are blueshifted. In a sphere, average over a
    centered uniform disk or use one impact parameter. Set background=True
    to include the far side. For tubes, view='axis' assumes a single near-
    side central ray aligned with the flow. See docs/projections.md.

    Return bin-averaged normalized flux, true column profiles before instrument
    smoothing, H-column-weighted radial moments, geometric covering and EW.
    See docs/absorption.md for conventions and approximations.
    """
    edges = bin_edges(velocity_edges, "velocity_edges")
    s = snapshot(run, frame, cloud_class="all")
    s.check_view(view)
    if view == "axis" and (impact_kpc or source_radius_kpc or background):
        raise ValueError("view='axis' requires a central near-side pencil ray")
    abundance = np.broadcast_to(np.asarray(ion_per_h, float), s.vc.shape)
    if np.any(abundance < 0.) or not np.isfinite(abundance).all():
        raise ValueError("ion_per_h must be nonnegative and finite")
    if not 0 < X <= 1 or not 0 < mu < np.inf:
        raise ValueError("Require 0 < X <= 1 and positive finite mu")
    if any(not 0 <= v < np.inf for v in (impact_kpc, source_radius_kpc, b_turb_kms,
                                           sigma_cl_kms, sigma_inst_kms)):
        raise ValueError("Impact, source radius and widths must be nonnegative and finite")
    if impact_kpc and source_radius_kpc:
        raise ValueError("Choose a pencil ray or a centered source disk")
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (ray_order, samples_per_b)):
        raise ValueError("ray_order and samples_per_b must be positive integers")

    mass_ratio = mu*constants.m_p/(line.atomic_mass*constants.atomic_mass)
    b = np.sqrt(2*mass_ratio*s.cloud_temperature*units.velocity_kms**2 + b_turb_kms**2)
    column_width = np.hypot(b, np.sqrt(2.)*sigma_cl_kms)
    h_unit = X*units.mass_g/(MP_G*units.length_cm**2)
    mass, count = s.cold_U[..., 0], s.cold_U[..., 4]
    hits_per_length = np.pi*s.radius**2*count/s.volume
    h_per_length = h_unit*mass/s.volume
    diameter_ion = 2*s.radius*(s.cloud_pressure/s.cloud_temperature)*h_unit*abundance
    tau0 = line.strength*diameter_ion/(b*np.sqrt(np.pi))
    speed = s.vc*units.velocity_kms

    # Resolve individual clouds even when the requested bins are much wider.
    dv = b/samples_per_b
    pad = 8*(sigma_cl_kms+sigma_inst_kms)
    size = int(np.ceil((edges[-1]-edges[0]+2*pad)/dv)) + 1
    if size > 2_000_000:
        raise ValueError("Velocity grid too large. Narrow the window or reduce samples_per_b")
    grid = edges[0]-pad + dv*np.arange(size)
    offsets = np.arange(-10*samples_per_b, 10*samples_per_b+1)
    loss = np.zeros(size)
    moments = np.zeros((4, len(edges)-1))
    nh = nion = mean_hits = covering = 0.
    for p, w in _rays(s, impact_kpc/units.length_kpc, source_radius_kpc/units.length_kpc,
                      ray_order, speed, column_width):
        ix, dz, r, v = _sightline(s, p, speed, column_width, background)
        hits = dz*hits_per_length[ix]
        h = dz*h_per_length[ix]
        ion = h*abundance[ix]
        tau = tau0[ix]
        nh += w*h.sum()
        nion += w*ion.sum()
        mean_hits += w*hits.sum()
        covering += w*(-np.expm1(-hits.sum()))
        effective = np.zeros(size)
        # Limit temporary arrays that combine path nodes with spectral samples.
        for start in range(0, len(dz), 128):
            j = slice(start, start+128)
            prob = .5*np.diff(erf((edges-v[j, None])/column_width))
            moments += w*np.array([h[j], ion[j], h[j]*r[j], h[j]*r[j]**2]) @ prob
            center = (v[j, None]-grid[0])/dv
            index = np.rint(center).astype(int) + offsets
            local = tau[j, None]*np.exp(-((index-center)/samples_per_b)**2)
            depth = hits[j, None]*_decrement(local)
            valid = (index >= 0) & (index < size)
            effective += np.bincount(index[valid], weights=depth[valid], minlength=size)
        # Gaussian random cloud velocities average the single-cloud decrement.
        # All classes contribute to the Poisson exponent on this ray.
        loss += w*(-np.expm1(-_smooth(effective, sigma_cl_kms/dv)))
    depth = np.clip(_bin_average(edges, grid, _smooth(loss, sigma_inst_kms/dv)), 0., 1.)
    h, ion, r1, r2 = moments
    norm = np.where(h > 0, h, np.nan)
    radius = r1/norm
    scatter = np.sqrt(np.maximum(r2/norm-radius**2, 0.))
    return dict(velocity_kms=.5*(edges[1:]+edges[:-1]), flux=1.-depth,
                dnh_dv=h/np.diff(edges), dnion_dv=ion/np.diff(edges),
                radius_kpc=radius*units.length_kpc, radius_std_kpc=scatter*units.length_kpc,
                nh=nh, nion=nion, mean_hits=mean_hits, covering=covering, b_kms=b,
                ew_angstrom=line.wavelength_angstrom/C_KMS * np.dot(np.diff(edges), depth))
