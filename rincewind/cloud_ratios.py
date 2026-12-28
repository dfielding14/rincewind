"""How much hot and cold material each trial mixture or stream receives."""

from dataclasses import dataclass
from math import erfc, inf, isfinite, isclose, sqrt
from statistics import NormalDist
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .physics import GAMMA


def _annuli(mach2, n):
    """cos² of the angle of incidence and fraction of projected head area."""
    # One unresolved patch has subsonic normal motion. Integrate the rest
    # uniformly in projected area, which is uniform in cos²(theta).
    edge = 1./jnp.maximum(1., mach2)
    x, w = np.polynomial.legendre.leggauss(n-1)
    shape = (n-1,)+(1,)*edge.ndim
    u = edge+(1.-edge)*(.5*(x+1.)).reshape(shape)
    area = (1.-edge)*(.5*w).reshape(shape)
    return jnp.concatenate((.5*edge[None], u)), jnp.concatenate((edge[None], area))


def windward(s, law):
    """Shocked part of a head with upstream turbulent pressure.

    Return normal direction cosine and area in units of the whole head
    sphere. Integrate d(cos theta) on the supersonic cap. The first
    entry represents the unshocked surface, including a lateral wake.
    """
    cs2 = GAMMA*(s.pressure/s.rho+s.shock_variance)
    edge = jnp.sqrt(cs2/jnp.maximum(cs2, s.slip**2))
    x, w = np.polynomial.legendre.leggauss(law.annuli-1)
    shape = (law.annuli-1,)+(1,)*edge.ndim
    mu = edge+(1.-edge)*(.5*(1.+x)).reshape(shape)
    area = (1.-edge)*(.25*w).reshape(shape)
    normal = jnp.concatenate((jnp.zeros_like(edge)[None], mu))
    return normal, jnp.concatenate((.5*(1.+edge)[None], area))


def weights(s, law):
    """Fractions of hot and resident material allocated to each encounter."""
    if getattr(law, "annuli", 1) == 1:
        return law.ratios.weights(s.M.ndim)
    if getattr(s, "shock_variance", None) is not None:
        # Material can escape across the head. Wind enters across
        # the larger surface of the head and accessible tail.
        _, head = windward(s, law)
        exposed = law.exposed(s)
        fraction = jnp.cbrt(s.retained)**2/jnp.where(exposed > 0., exposed, 1.)
        mixing = (head*fraction).at[0].add(1.-fraction)
        return mixing, head
    _, area = _annuli(s.slip**2/(GAMMA*s.pressure/s.rho), law.annuli)
    return area, area


def _shock(s, law):
    """Downstream speed fraction and pressure used for cooling."""
    if not getattr(law, "postshock", False):
        return 1., s.pressure
    stress = getattr(s, "shock_variance", None)
    upstream = s.pressure if stress is None else s.pressure+s.rho*stress
    mach2 = s.slip**2/(GAMMA*upstream/s.rho)
    annuli = getattr(law, "annuli", 1)
    z = 1.
    if annuli > 1:
        z = _annuli(mach2, annuli)[0] if stress is None else windward(s, law)[0]**2
    q = jnp.maximum(1., z*mach2)
    b = .25 + .75/q
    # The shock slows only the normal component of the incident velocity.
    speed = b if annuli == 1 else jnp.sqrt(1.-z*(1.-b*b))
    pressure = s.pressure
    if getattr(law, "shock_pressure", False):
        pressure = upstream*(1.25*q-.25)
        if stress is not None:
            # At unchanged random variance all lost kinetic energy
            # becomes thermal enthalpy. The density increases by 1/b.
            heat = .5*s.slip**2*(1.-speed**2)*(GAMMA-1.)/GAMMA
            pressure = (s.pressure+s.rho*heat)/b
    return speed, pressure


def speed_ratio(s, law):
    """Downstream slip speed over incident speed for each shock angle."""
    return _shock(s, law)[0]


class Blend(NamedTuple):
    hot: jnp.ndarray
    speed_ratio: jnp.ndarray
    pressure: jnp.ndarray


def blends(s, clouds):
    """Hot mass fraction, downstream speed ratio and pressure on each path.

    By default use the hot thermal enthalpy after any shock divided
    by the cold thermal enthalpy. Alternatively, fix the mass supply
    before the shock using the whole cloud or its surface density.
    """
    ratio = s.temperature_ratio
    law = clouds.law
    b, pressure = _shock(s, law)
    basis = getattr(law, "donor_ratio", "enthalpy")
    if basis == "density":
        ratio = s.chi
    elif basis == "surface_density":
        thermal = s.confining if s.cold_pressure is None else s.cold_pressure
        ratio = jnp.where(s.present, thermal/s.temperature, 1.) / jnp.where(s.present, s.rho, 1.)
    elif getattr(law, "postshock", False):
        ratio = ratio + .5*(1.-b*b)*s.slip**2*((GAMMA-1.)/GAMMA)/s.temperature
    hot, cold = clouds.f_cool, clouds.f_mix*jnp.sqrt(ratio)
    if getattr(law, "n_paths", 1) > 1 and getattr(law, "annuli", 1) == 1:
        h, c = law.ratios.weights(s.M.ndim)
        hot, cold = hot*h, cold*c
    f = hot/jnp.where(hot+cold > 0., hot+cold, 1.)
    return Blend(*jnp.broadcast_arrays(f, b, pressure))


def hot_fraction(s, clouds):
    """Return the hot mass fraction of each trial mixture."""
    return blends(s, clouds).hot


def _gauss(x, mass, n, ratios):
    """Gaussian quadrature for a discrete distribution of compositions."""
    # Orthonormalize the polynomials 1, x, ... in the mass measure.
    # Rescale x for narrowly spaced or very small input fractions.
    span = np.ptp(x)
    if span == 0.:
        raise ValueError("Use fewer groups for identical compositions")
    y = (x-x.min())/span
    basis = np.empty((n, x.size))
    v = np.sqrt(mass)
    for k in range(n):
        for _ in range(2):
            v -= (basis[:k] @ v) @ basis[:k]
        norm = np.linalg.norm(v)
        if norm < 4.*np.finfo(float).eps:
            raise ValueError("Too few distinct mixture compositions")
        basis[k] = v/norm
        v = y*basis[k]
        if 0 < k <= len(ratios):
            # Multiplying by y/d(x) adds a pole outside the speed
            # interval. Keep 1 and y themselves in the subspace.
            hot, cold = ratios[k-1]
            d = hot*x + cold*(1.-x)
            v *= (hot*x.max() + cold*(1.-x.max()))/d
    # The projected multiplication operator gives nodes and weights.
    nodes, vectors = np.linalg.eigh((basis*y) @ basis.T)
    return x.min()+span*np.clip(nodes, 0., 1.), vectors[0]**2


@dataclass(frozen=True)
class _Streams:
    """Ordering and birth rates of detached streams, including older gas."""

    cold: tuple
    hot: tuple

    def parents(self, streams):
        n, rest = divmod(streams, 1+len(self.cold))
        if rest or n == 0:
            raise ValueError("Each parent needs one unforced stream per mixture")
        return n

    def repeat(self, x):
        """Match parent values to their detached streams, group first."""
        return x if len(self.cold) == 1 else jnp.concatenate([x]*len(self.cold))

    def share(self, x, *, hot=False):
        """Divide a parent inventory or rate among mixtures."""
        if len(self.cold) == 1:
            return x
        fractions = self.hot if hot else self.cold
        w = jnp.asarray(fractions).reshape((-1,) + (1,)*x.ndim)
        return (w*x).reshape((-1, *x.shape[1:]))

    def collect(self, x):
        """Sum detached inventories or rates for each parent."""
        if len(self.cold) == 1:
            return x
        return x.reshape((len(self.cold), -1, *x.shape[1:])).sum(0)


@dataclass(frozen=True)
class MixingRatios(_Streams):
    """Fractions of resident and entrained mass in each mixture.

    Each donor's fractions must sum to one. For example, cold=(.5, .5)
    and hot=(.05, .95) leave the total supply unchanged and give the
    second group 19 times as much new wind material per gram stripped.
    """

    cold: tuple = (1.,)
    hot: tuple = (1.,)

    def __post_init__(self):
        for name in ("cold", "hot"):
            fractions = tuple(float(x) for x in getattr(self, name))
            if (not all(0. <= x <= 1. for x in fractions)
                    or not isclose(sum(fractions), 1., rel_tol=1.e-12)):
                raise ValueError("Each donor needs nonnegative fractions summing to one")
            object.__setattr__(self, name, tuple(x/sum(fractions) for x in fractions))
        if len(self.cold) != len(self.hot) or any(c+h == 0. for c, h in zip(self.cold, self.hot)):
            raise ValueError("Each mixture needs fractions for both donors and a nonzero supply")

    @classmethod
    def lognormal(cls, sigma, groups, *, stretch=1.):
        """Bin a lognormal hot/stripped mass ratio at fixed mean supply.

        Sigma is the standard deviation of the natural log of the ratio,
        weighted by stripped mass. Both donor integrals are exact in each
        bin. Stretch > 1 spreads the boundaries further apart in log
        ratio to better sample rare, wind-rich or cloud-rich mixtures.
        """
        if not isfinite(sigma) or sigma < 0. or not isfinite(groups) or int(groups) != groups or groups < 1:
            raise ValueError("Choose a nonnegative width and a positive integer group count")
        if not isfinite(stretch) or stretch <= 0.:
            raise ValueError("Choose a positive, finite stretch")
        normal = NormalDist()
        z = [stretch*normal.inv_cdf(i/groups) for i in range(1, int(groups))]

        def interval(a, b):
            # Reflect the right tail to avoid subtracting probabilities near one.
            if a >= 0.:
                a, b = -b, -a
            return .5*(erfc(-b/sqrt(2.))-erfc(-a/sqrt(2.)))

        def masses(shift):
            edges = [-inf, *(x+shift for x in z), inf]
            if stretch == 1.:
                # Preserve the original weights and restart signatures.
                cut = [normal.cdf(x) for x in edges]
                w = tuple(b-a for a, b in zip(cut, cut[1:]))
                if min(w) > 0.:
                    return w
            w = tuple(interval(a, b) for a, b in zip(edges, edges[1:]))
            if min(w) < np.finfo(float).tiny:
                raise ValueError("Donor fractions too small to resolve. Change stretch, groups or sigma.")
            return w

        return cls(masses(.5*sigma), masses(-.5*sigma))

    def weights(self, ndim):
        """Wind and cloud weights with a leading mixture axis."""
        shape = (-1,) + (1,)*ndim
        return jnp.asarray(self.hot).reshape(shape), jnp.asarray(self.cold).reshape(shape)

    def compress_for_lines(self, groups, *, hot_fraction, emission):
        """Select up to groups mixtures for the light and its speed at birth.

        Supply an array of yields per gram of mixed material. Each row
        describes an input mixture. Columns may represent different lines,
        ages or wind conditions. Give one mean wind mass fraction for the
        whole array or one per column. Return (ratios, input_row_indices).

        Both donor masses and the kinetic energy lost at the specified
        fractions are preserved. Check the light and the centroids on
        independent data. This is an offline calculation on the CPU.
        """
        from .mixture_spectra import sample
        return sample(self, groups, hot_fraction, emission)

    def compress(self, groups, *, hot_fraction):
        """Represent many mixtures with a few velocities at birth.

        For one mean wind fraction, preserve the first 2*groups-1
        mass-weighted speed moments there. A sequence of up to groups-1
        fractions preserves the variance at each one. Both donor
        masses remain exact at every mean wind fraction.
        """
        if not isinstance(groups, int) or not 1 <= groups <= len(self.hot):
            raise ValueError("Choose a positive number of groups up to the input count")
        fractions = np.atleast_1d(np.asarray(hot_fraction, float))
        if fractions.ndim != 1 or not 1 <= len(fractions) <= max(1, groups-1):
            raise ValueError("Use one wind fraction or at most groups-1 fractions")
        if not np.all((fractions > 0.) & (fractions < 1.)):
            raise ValueError("Use wind mass fractions strictly between zero and one")
        hot_fraction = fractions[0]
        if groups == len(self.hot):
            return self
        if groups == 1:
            return MixingRatios()
        hot = hot_fraction*np.asarray(self.hot)
        cold = (1.-hot_fraction)*np.asarray(self.cold)
        mass = hot+cold
        # Work with the less abundant donor to avoid subtracting its
        # small mean fraction from one.
        x = (hot if hot_fraction <= .5 else cold)/mass
        other = fractions[1:]
        d = np.column_stack((other*(1.-hot_fraction), hot_fraction*(1.-other)))
        nodes, weights = _gauss(x, mass, groups, d if hot_fraction <= .5 else d[:, ::-1])
        h, c = weights*nodes, weights*(1.-nodes)
        if hot_fraction > .5:
            h, c = c[::-1], h[::-1]
        return MixingRatios(c/(1.-hot_fraction), h/hot_fraction)

    def _streams(self, older):
        if not older:
            return self
        # Only the youngest streams receive newly mixed material.
        inactive = (0.,)*(older*len(self.hot))
        return _Streams(self.cold + inactive, self.hot + inactive)
