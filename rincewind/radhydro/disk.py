"""A circular starburst of finite width at the symmetry plane z = 0."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..geometry import Flared, Fluted, Tabulated


@dataclass(frozen=True)
class Disk:
    """Replace a tube's conical source by A(0) + [A(R)-A(0)] (z/R)².

    R is the launch height, base_radius the radius at z=0, both in cm.
    Above R keep outer unchanged. Gas reflects at the midplane.
    With mirror=True light crosses it from an identical opposite lobe.
    With mirror=False light leaves there and the external sky enters.
    """

    outer: Flared | Fluted | Tabulated
    base_radius: float
    mirror: bool = True

    def __post_init__(self):
        if not isinstance(self.outer, (Flared, Fluted, Tabulated)):
            raise ValueError("Give Disk a Flared, Fluted or Tabulated outer lobe")
        if np.ndim(self.base_radius) or not 0 < self.base_radius < np.inf:
            raise ValueError("Give a positive finite midplane radius in cm")
        if not isinstance(self.mirror, (bool, np.bool_)):
            raise ValueError("Set mirror=True for a twin lobe or False for an open end")
        object.__setattr__(self, "base_radius", float(self.base_radius))

    @property
    def R(self):
        return self.outer.R

    @cached_property
    def _ends(self):
        return np.pi*self.base_radius**2, float(self.outer.area(self.R))

    def _between(self, f):
        start, end = self._ends
        return (1-f)*start + f*end

    def area(self, z, xp=np):
        z = xp.asarray(z)
        return xp.where(z <= self.R, self._between((z/self.R)**2), self.outer.area(z, xp))

    def dlog_area(self, z, xp=np):
        """d log A / d log z, using the inner slope at R."""
        z = xp.asarray(z)
        start, end = self._ends
        f = (xp.minimum(z, self.R)/self.R)**2
        slope = 2*(end-start)*f/self._between(f)
        return xp.where(z <= self.R, slope, self.outer.dlog_area(z, xp))

    def d2log_area(self, z, xp=np):
        z = xp.asarray(z)
        h = self.dlog_area(z, xp)
        return xp.where(z <= self.R, h*(2-h), self.outer.d2log_area(z, xp))

    def source_moments(self, a, b, xp=np):
        """Volume and first moment of the part of [a,b] below R."""
        a, b = xp.minimum(a, self.R), xp.minimum(b, self.R)
        x, y = a/self.R, b/self.R
        volume = (b-a)*self._between((x*x+x*y+y*y)/3)
        first = (b-a)*(a+b)/2*self._between((x*x+y*y)/2)
        return volume, first

    def moments(self, a, b, xp=np):
        """Integrate A and z A. The spherical gravity moment A/z diverges at 0."""
        v, m = self.source_moments(a, b, xp)
        w, n, _ = self.outer.moments(xp.maximum(a, self.R), xp.maximum(b, self.R), xp)
        return v+w, m+n, None
