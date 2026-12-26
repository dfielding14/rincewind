"""Blue-wing column measurements and cold outflow rates."""

import numpy as np
from scipy.constants import Julian_year, m_p

from .observables import KPC, MSUN, bin_edges, snapshot


def _blue(velocity_edges, dnh_dv):
    edges = bin_edges(velocity_edges, "velocity_edges")
    y = np.asarray(dnh_dv, float)
    if y.shape != edges[:-1].shape or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Supply one finite, nonnegative dnh_dv per velocity bin")
    n = np.count_nonzero(edges[:-1] < 0)
    return np.minimum(edges[:n+1], 0.), y[:n]


def profile_summary(velocity_edges, dnh_dv):
    """Summarize the v < 0 part of a column profile in cm⁻² per km/s.

    Return nh_blue, signed mode_kms and positive hwhm_kms following Xu et
    al. (2026). Interpolate from bin centers to the first blue half-height
    crossing. A missing crossing gives NaN. Separated equal maxima leave
    both velocities undefined. See docs/inference.md for the quality flags.
    """
    x, y = _blue(velocity_edges, dnh_dv)
    result = dict(nh_blue=np.dot(np.diff(x), y), mode_kms=np.nan, hwhm_kms=np.nan,
                  n_peaks=0, n_modes=0, n_halfmax=0, mode_at_edge=False, blue_truncated=False)
    if not y.any():
        return result

    # Treat a contiguous flat maximum as a single peak, allowing roundoff.
    z = y/y.max()
    top = z >= 1.-1.e-12
    z[top] = 1.
    changes = np.diff(np.r_[0., z, 0.])
    rising = changes[changes != 0] > 0
    result["n_peaks"] = np.count_nonzero(rising[:-1] & ~rising[1:])
    high = z > .5
    result["n_halfmax"] = np.count_nonzero(high & ~np.r_[False, high[:-1]])
    result["n_modes"] = np.count_nonzero(top & ~np.r_[False, top[:-1]])
    result["mode_at_edge"] = bool(top[0] or top[-1])
    result["blue_truncated"] = bool(high[0])
    if result["n_modes"] > 1:
        return result

    first, last = np.flatnonzero(top)[[0, -1]]
    mode = result["mode_kms"] = .5*(x[first]+x[last+1])
    low = np.flatnonzero(~high[:first])
    if low.size:
        j = low[-1]
        center = .5*(x[j]+x[j+1])
        frac = (.5-z[j])/(z[j+1]-z[j])
        crossing = center + frac*.5*(x[j+2]-x[j])
        result["hwhm_kms"] = mode-crossing
    return result


def _geometry(radius_kpc, omega):
    if np.ndim(radius_kpc) or not 0 < radius_kpc < np.inf:
        raise ValueError("radius_kpc must be a finite, positive scalar")
    if np.ndim(omega) or not 0 < omega <= 4*np.pi:
        raise ValueError("omega must be a solid angle in (0, 4π] sr")


def _rates(m1, m2, m3):
    return dict(mdot_msun_yr=m1*(Julian_year/MSUN), pdot_dyn=m2, edot_erg_s=.5*m3)


def thin_shell_rates(velocity_edges, dnh_dv, *, radius_kpc, omega=4*np.pi, X=.75):
    """Estimate outward rates from the first three blue column moments.

    Supply km/s edges, bin-averaged dN_H/dv in cm⁻² per km/s, a single
    assumed radius, solid angle in sr and H mass fraction X. Integrate
    |v|, v² and |v|³ exactly for the piecewise constant histogram.
    Returns mdot_msun_yr, pdot_dyn and edot_erg_s (bulk kinetic only).
    """
    _geometry(radius_kpc, omega)
    if np.ndim(X) or not 0 < X <= 1:
        raise ValueError("X must be a hydrogen mass fraction in (0, 1]")
    x, y = _blue(velocity_edges, dnh_dv)
    width = np.diff(x)
    mass_per_length = omega*radius_kpc*KPC*(m_p*1.e3/X)*y*width
    u = -.5*(x[1:]+x[:-1])*1.e5
    h2 = (.5*width*1.e5)**2
    return _rates(mass_per_length @ u,
                  mass_per_length @ (u**2 + h2/3),
                  mass_per_length @ (u*(u**2 + h2)))


def snapshot_rates(run, *, units, radius_kpc, frame=-1, omega=None, view="spherical"):
    """Compare local cold outward rates with the ideal central-ray estimate.

    local gives instantaneous advective rates at shell centers (radius_kpc
    in the result). projected applies thin_shell_rates to the ideal unbroadened
    column from the whole mesh, using radius_kpc and omega. In a sphere
    omega defaults to 4π and selects a sector for both outputs. In a tube
    specify view='axis' and an assumed omega for projected. local always
    covers the full tube. See docs/inference.md and docs/projections.md.
    """
    s = snapshot(run, frame, cloud_class="all")
    s.check_view(view)
    if omega is None:
        if s.geometry is not None:
            raise ValueError("Supply an assumed omega for the thin-shell estimate in a tube")
        omega = 4*np.pi
    _geometry(radius_kpc, omega)
    area = omega*s.position**2 if s.geometry is None else s.geometry.area(s.position)
    u = np.maximum(0., s.vc)*units.velocity_cms
    density = s.cold_U[..., 0]/s.volume
    mdot = area*density*(units.mass_g/units.length_cm)*u
    # Sum outward moments before merging streams with different speeds.
    local = _rates(mdot.sum(axis=0), (mdot*u).sum(axis=0), (mdot*u**2).sum(axis=0))
    # The estimator weights density by path length. Remove the local area.
    weight = omega*(radius_kpc/units.length_kpc)*np.diff(s.x)/area
    projected = {k: weight @ v for k, v in local.items()}
    return dict(radius_kpc=s.position*units.length_kpc, local=local, projected=projected)
