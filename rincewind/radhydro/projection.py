"""Spherical halo gas and parallel sightlines in an explicitly circular lobe."""

from dataclasses import dataclass

import numpy as np

from ..physics import GAMMA


def project_halo(halo, geometry, *, samples=32, thermalize=False):
    """Map spherical (rho, v_r, P) to initial gas in one circular lobe.

    The returned profile(z) averages density, axial momentum and thermal
    pressure across the disk A(z). Unresolved kinetic energy is dropped
    by default. Set thermalize=True to add it to the internal energy.
    The halo must cover the whole disk, including its rim. Once the side
    wall is closed to gas, this initial condition need not be steady.
    """
    x, w = np.polynomial.legendre.leggauss(samples)
    # Include both limits so that a truncated halo cannot miss the rim.
    t, w = np.r_[0., (1+x)/2, 1.], np.r_[0., w, 0.]

    def profile(z):
        z = np.asarray(z, float)[..., None]
        if not np.all((z > 0.) & np.isfinite(z)):
            raise ValueError("Need positive heights inside the spherical halo")
        edge = z/np.hypot(z, np.sqrt(geometry.area(z)/np.pi))
        mu = edge*(1-t)+t
        rho, v, p = np.moveaxis(halo(z/mu), -1, 0)
        # dA = 2 pi z² |dmu| / mu³. The axial mass integrand is
        # constant in mu for a steady spherical flow with rho v ∝ 1/r².
        area = w*(edge/mu)**2/((1+edge)*mu)
        density = np.sum(area*rho, axis=-1)
        speed = np.sum(area*rho*v*mu, axis=-1)/density
        pressure = np.sum(area*p, axis=-1)
        if thermalize:
            variance = (v*mu-speed[..., None])**2 + v*v*(1-mu)*(1+mu)
            pressure += .5*(GAMMA-1)*np.sum(area*rho*variance, axis=-1)
        return np.stack((density, speed, pressure), axis=-1)

    return profile


def _volume(width, a, b):
    """Volume of a circular frustum with end radii a and b."""
    return (np.pi/3)*width*(a*a + a*b + b*b)


def _frusta(grid):
    z = np.asarray(grid.edge, float)
    r = np.sqrt(np.asarray(grid.area)/np.pi)
    scale = np.sqrt(np.asarray(grid.volume)/_volume(np.diff(z), r[:-1], r[1:]))
    return z, r[:-1]*scale, r[1:]*scale


def _chord(x, y, s, c, z, a, b):
    """Intersect the ray with each frustum. s and c are |sin i| and |cos i|."""
    lo, hi = z[:-1], z[1:]
    slope = (b-a)/(hi-lo)
    if c == 0.:
        r = a + slope*(y-lo)
        inside = (lo <= y) & (y < hi)
        return np.where(inside, 2*np.sqrt(np.maximum((r-x)*(r+x), 0.)), 0.)

    # q is the transverse coordinate in the plane containing the axis
    # and the ray. Along path t from the lower cap, q = q0 - s*t,
    # r = a + k*t. Inside the wall F = r² - q² - x² >= 0.
    q0, q1 = (y-s*lo)/c, (y-s*hi)/c
    k = c*slope
    A = (s-k)*(s+k)
    f0, f1 = (a-q0)*(a+q0)-x*x, (b-q1)*(b+q1)-x*x
    d0, d1 = s*q0 + k*a, -(s*q1 + k*b)
    # F(t) = f + 2*d*t - A*t² from either cap into the cell. Factor
    # the discriminant to avoid subtracting large q² near i = 90 deg.
    D = np.sqrt(np.maximum((s*a + k*q0)**2 - A*x*x, 0.))
    enter, leave = f0 >= 0., f1 >= 0.
    f, d = np.where(enter, f0, f1), np.where(enter, d0, d1)
    # One cap inside. Rationalize the positive root for d < 0, which
    # also handles a ray parallel to the wall (A = 0).
    denom = np.where(A > 0., A, 1.)
    one = np.where(d >= 0., (D+d)/denom, f/np.where(d < 0., D-d, 1.))
    # Neither cap inside. Both roots must lie between the caps.
    wall = np.where((A > 0.) & (d0 > 0.) & (d1 > 0.), 2*D/denom, 0.)
    full = (hi-lo)/c
    return np.clip(np.where(enter & leave, full, np.where(enter | leave, one, wall)), 0., full)


@dataclass(frozen=True)
class CircularLobe:
    """One circular lobe with axial velocity and the full modeled cell volumes.

    The axis projecting onto +y makes inclination_deg with the direction
    to the observer (0 toward, 90 in the sky plane). side=-1 reflects
    the lobe through the origin. Each cell has linearly varying radius.
    We scale its two face radii sqrt(A/pi) together to preserve the cell
    volume. Curved walls can therefore have jumps at cell boundaries.
    """

    inclination_deg: float
    side: int = 1

    def __post_init__(self):
        if not 0. <= self.inclination_deg <= 180. or self.side not in (-1, 1):
            raise ValueError("Need inclination in [0, 180] degrees and side +1 or -1")

    @property
    def mu(self):
        """Line-of-sight velocity per unit axial velocity, positive receding."""
        return -self.side*np.sin(np.deg2rad(90.-self.inclination_deg))

    def _lengths(self, xy, z, a, b):
        xy = np.atleast_2d(np.asarray(xy, float))
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Supply finite (x, y) sky positions in cm")
        s = np.sin(np.deg2rad(min(self.inclination_deg, 180.-self.inclination_deg)))
        # Limit the temporary arrays when projecting a finely sampled image.
        ds = np.empty((len(xy), len(a)))
        batch = max(1, 2**17//len(a))
        for i in range(0, len(xy), batch):
            x, y = xy[i:i+batch].T[:, :, None]
            ds[i:i+batch] = _chord(x, self.side*y, s, abs(self.mu), z, a, b)
        return ds

    def paths(self, grid, xy):
        """Return ds [cm] and v_los/v, each indexed by sky point and gas cell.

        Supply (x, y) sky points in cm with y along the projected axis.
        A ray exactly along a cap in the sky plane belongs to the cell
        beginning at that cap. No counterlobe is added.
        """
        ds = self._lengths(xy, *_frusta(grid))
        return ds, np.broadcast_to(self.mu, ds.shape)

    def _stellar_paths(self, grid, xy, radius):
        """Confine each cell's stellar luminosity to its part below radius."""
        z, a, b = _frusta(grid)
        parent = np.arange(len(a))
        stars = np.asarray(grid.source)
        source = stars/np.asarray(grid.volume)
        i = np.searchsorted(z, radius)
        if z[i] != radius:
            j = i-1
            dz = radius-z[j]
            r = a[j] + (b[j]-a[j])*dz/(z[i]-z[j])
            source[j] = stars[j]/_volume(dz, a[j], r)
            z, a, b = np.insert(z, i, radius), np.insert(a, i, r), np.insert(b, j, r)
            source, parent = np.insert(source, i, 0.), np.insert(parent, i, j)
        return self._lengths(xy, z, a, b).T, parent, source
