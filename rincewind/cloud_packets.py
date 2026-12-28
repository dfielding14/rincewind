"""Two cloud populations representing uneven capture of a common donor."""

from dataclasses import dataclass

import jax.numpy as jnp

from . import clouds, cold_flow, kinetic


@dataclass(frozen=True)
class SelectiveCapture:
    """Mean and variance of the new fraction per encounter, weighted by gain.

    Each exchange produces two cohorts matching the first three moments of
    concentration. The mass and velocity grid limits the surviving spread.
    """

    fraction: float
    variance: float = 0.

    def __post_init__(self):
        a = self.fraction
        if not (0. < a < 1. and 0. <= self.variance < a*(1.-a)):
            raise ValueError("Need 0 < fraction < 1 and 0 <= variance < fraction*(1-fraction)")

    def offsets(self, y):
        """Distances below and above mean donor fraction y at the two nodes."""
        a, b = self.fraction, self.fraction**2+self.variance
        r, t = 1.-y, -jnp.log1p(-y)
        u = jnp.expm1(a*t)
        var = r*r*u
        # Third central moment / variance. Expand (1+u)^3 exp(-bt)
        # to avoid subtracting nearly equal raw moments at small y.
        ratio = jnp.expm1(-b*t)/jnp.where(u>0., u, 1.)
        skew = -r*(u*(3.+u) + (1.+u)**3*ratio)
        # The product of the two distances is var, their difference skew.
        far = .5*(jnp.abs(skew)+jnp.hypot(skew, 2.*jnp.sqrt(var)))
        near = var/jnp.where(far>0., far, 1.)
        lo = jnp.minimum(y, jnp.where(skew>=0., near, far))
        # A pure hot node carries finite mass but zero original clouds.
        hi = jnp.minimum(r-jnp.finfo(var.dtype).eps, jnp.where(skew>=0., far, near))
        return lo, hi

    def redistribute(self, model, M, C, old, hot, original, book):
        """Partition one accepted exchange, then pool by mass and velocity.

        M is the initial stream mass. C contains the shared-capture result.
        old and hot hold wind, ions and grains per gram at the two donors.
        """
        mass = C[..., 0]
        ac = mass+jnp.sqrt(M)*jnp.sqrt(mass)
        # Eliminate the cold donor in cloud_sources._transfer. Some
        # incoming material can leave again during simultaneous stripping.
        live = book.grow*(ac/jnp.where(ac>0., ac+book.loss, 1.))
        y = live/jnp.where(mass>0., mass, 1.)
        lo, hi = self.offsets(y)
        w = lo/jnp.where(hi+lo>0., hi+lo, 1.)
        mean = cold_flow.velocity(C)
        slip = (book.hstar-mean)/(1.-y)
        energy = .5*mass*lo*hi*slip**2
        # With drag and recoil the predicted two-donor slip can exceed
        # the actual slip loss. Shorten both velocity offsets together.
        available = jnp.maximum(book.radiation-book.partial-book.dropout, 0.)
        slip_loss = .5*book.grow*(book.hstar-book.cstar)**2
        kept = jnp.minimum(energy, jnp.minimum(slip_loss, available))
        slip *= jnp.sqrt(kept/jnp.where(energy>0., energy, 1.))

        def cohort(weight, offset):
            x, dv = y+offset, offset*slip
            ratio = (1.-x)/(1.-y)
            row = weight[..., None]*C
            m = row[..., 0]
            row = row.at[..., 4].multiply(ratio)
            row = row.at[..., 1].add(m*dv).at[..., 2].add(m*dv*(mean+.5*dv))
            carriers = m[..., None]*((1.-x[..., None])*old + x[..., None]*hot)
            row = row.at[..., 3].set(carriers[..., 0]).at[..., 5:-1].set(carriers[..., 1:])
            moments = {}
            if original is not None:
                moments["retained_mass"] = m*(1.-x)*(original/jnp.where(M>0., M, 1.))
            if model.stretching:
                moments["surface"] = weight*jnp.cbrt(ratio)*book.surface
            return clouds.pack_moments(row, model, moments)

        both = jnp.concatenate((cohort(1.-w, -lo), cohort(w, hi)), axis=0)
        combined, loss = kinetic.rebin(both, model)
        cold, moments = clouds.split_moments(combined, model, projected=True)
        book = book._replace(radiation=book.radiation-kept, capture_spread=kept,
                             projection_loss=loss, **moments)
        return cold, book
