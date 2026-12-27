"""A Lagrangian model for material sorting in one cloud. See docs/cloud-moments.md."""

from dataclasses import dataclass, replace
from math import exp, expm1, inf, isfinite, log1p, sqrt
from typing import NamedTuple

import numpy as np


class Line(NamedTuple):
    """Mass, centroid and one-dimensional dispersion of a passive tracer."""
    mass: float
    velocity: float
    sigma: float


def _parcel(labels, velocity):
    labels = np.atleast_1d(np.asarray(labels, float))
    if labels.ndim != 1 or not labels.size or not np.all((labels >= 0) & (labels <= 1)):
        raise ValueError("Supply a list of passive mass fractions between zero and one")
    if not isfinite(velocity):
        raise ValueError("Need a finite velocity")
    return np.append(labels, velocity)


def _symmetric(d, cov):
    q = d[:, None, None] * cov[None, :, :]
    return q + q.transpose(2, 0, 1) + q.transpose(1, 2, 0)


@dataclass(frozen=True)
class CloudEnsemble:
    """Joint central moments of passive mass fractions and axial velocity.

    Begin with uniform(). Each operation returns a new ensemble. The first
    label is the material that feels the pressure impulse. The last axis
    entry is always the velocity. Use a single system of units throughout.
    """

    mass: float
    mean: np.ndarray
    covariance: np.ndarray
    third: np.ndarray

    @classmethod
    def uniform(cls, mass, velocity, labels=(1.,)):
        """Create identical parcels, initially at a single velocity."""
        if not 0. < mass < inf:
            raise ValueError("Need positive, finite mass")
        y = _parcel(labels, velocity)
        return cls(mass, y, np.zeros((y.size,)*2), np.zeros((y.size,)*3))

    @property
    def kinetic(self):
        """Bulk and relative kinetic energy."""
        return .5*self.mass*(self.mean[-1]**2 + self.covariance[-1, -1])

    def capture(self, added, velocity, fraction, *, variance=0., labels=(0.,)):
        """Inelastically share a coherent donor with random parcels.

        Weight each event by how much new mass it brings. Give the mean
        and variance of the local donor fraction under that weight.
        Return the new ensemble and lost kinetic energy.
        """
        if not (0. <= fraction <= 1. and 0. <= variance <= fraction*(1.-fraction)):
            raise ValueError("Impossible mean or variance of the donor fraction")
        if not 0. <= added < inf:
            raise ValueError("Need finite nonnegative mass")
        donor = _parcel(labels, velocity)
        if donor.shape != self.mean.shape:
            raise ValueError("Supply the same labels for both fluids")
        total = self.mass + added
        mean = (self.mass/total)*self.mean + (added/total)*donor
        d = self.mean - donor
        outer = np.outer(d, d)
        a = fraction
        b = a*a + variance
        depth = log1p(added/self.mass)
        # Raw moments about the donor decay exponentially in depth.
        e1 = exp(-depth)
        e2 = exp(-(2.-a)*depth)
        e3 = exp(-(3.-3.*a+b)*depth)
        s2 = -e2*expm1(-a*depth)           # e2 - e1^2
        s3 = -e3*expm1(-(2.*a-b)*depth)    # e3 - e1*e2
        cov = e2*self.covariance + s2*outer
        third = (e3*self.third + s3*_symmetric(d, self.covariance)
                 + (s3-2.*e1*s2)*d[:, None, None]*outer)
        relative = d[-1]**2 + self.covariance[-1, -1]
        heat = -.5*self.mass*expm1(-(1.-a)*depth)*relative
        return CloudEnsemble(total, mean, cov, third), heat

    def push(self, velocity, resistance, *, wind_mass=inf):
        """Apply quadratic drag in proportion to the first label.

        Resistance is the coefficient of signed, squared projected slip
        integrated over time (mass/speed). Return ensemble, wind speed and
        drag heat. An infinite external mass holds the wind speed fixed.
        """
        if not (wind_mass > 0. and 0. <= resistance < inf and isfinite(velocity)):
            raise ValueError("Check wind mass, speed and resistance")
        z = self.mean[0]
        if z == 0.:
            return self, velocity, 0.
        cov = self.covariance
        width = 1. + cov[0, 0]/z**2
        slip = (velocity-self.mean[-1]-cov[0, -1]/z)/width
        inertia = 1. + self.mass/(wind_mass*width)
        swept = inertia*resistance*abs(slip)/self.mass
        du = slip/inertia * swept/(1.+swept)
        heat = self.mass*width*du*(slip - .5*inertia*du)

        shift = np.eye(self.mean.size)
        shift[-1, 0] = du/z
        third = np.einsum("ia,jb,kc,abc->ijk", shift, shift, shift, self.third, optimize=True)
        cloud = CloudEnsemble(self.mass, shift @ self.mean, shift @ cov @ shift.T, third)
        return cloud, velocity-du*(self.mass/wind_mass), heat

    def stir(self, depth):
        """Relax every parcel toward the common mean by depth e-folds.

        Return the mixed ensemble and the dissipated kinetic energy.
        This assumes the same relaxation time for momentum and composition.
        """
        if not 0. <= depth <= inf:
            raise ValueError("Need a nonnegative mixing depth")
        cov = self.covariance*exp(-2.*depth)
        third = self.third*exp(-3.*depth)
        heat = -.5*self.mass*self.covariance[-1, -1]*expm1(-2.*depth)
        return replace(self, covariance=cov, third=third), heat

    def line(self, label=None):
        """Velocity moments when line strength is proportional to tracer mass.

        Omit label for mass weighting. Zero tracer mass gives NaN velocities.
        There is no thermal broadening or radiative transfer in this estimate.
        """
        mass, u = self.mass, self.mean[-1]
        variance = self.covariance[-1, -1]
        if label is not None:
            if not isinstance(label, (int, np.integer)) or not 0 <= label < self.mean.size-1:
                raise ValueError("Choose a mass fraction by its zero-based index")
            label = int(label)
            z = self.mean[label]
            if z == 0.:
                return Line(0., np.nan, np.nan)
            mass *= z
            bias = self.covariance[label, -1]/z
            u += bias
            variance += self.third[label, -1, -1]/z - bias**2
        return Line(mass, u, sqrt(max(0., variance)))
