"""Hα from spherical wind shells through the ESO slit on J1416+1223.

The slit admits different fractions of a shell at different Doppler shifts.
Project position and velocity together before convolving with the line spread
function. Fluxes are integrated over paired velocity bins in 1e-16 cgs.
"""
from functools import lru_cache

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp, ndtr, ndtri_exp, roots_genlaguerre

from .balmer_data import BASE, C, EDGES, RATIO, SHIFT, measure

DL_MPC = 573.818
KPC_PER_ARCSEC = 1000 * DL_MPC / (1.1228**2 * 206264.806)
L_UNIT = 4 * np.pi * (DL_MPC * 3.08567758e24) ** 2 * 1e-16
S_INST = C / (8935 * 2.35482)


@lru_cache(maxsize=8)
def ring_table(bmax, seeing, beta, dx, height, nod):
    """Slit throughput versus projected radius b in arcsec.

    A circular Moffat PSF is a weighted sum of Gaussians. For each Gaussian
    the integral over a rectangle separates into two normal probabilities.
    Average over position angle and subtract the two negative nod images.
    """
    grid = np.linspace(0.0, bmax, 1 + int(np.ceil(bmax / 0.005)))
    t, w = roots_genlaguerre(32, beta - 2)
    a2 = (seeing / 2) ** 2 / np.expm1(np.log(2) / beta)
    s = np.sqrt(a2 / (2 * t))
    phi = np.arange(64.0) * (2 * np.pi / 64)

    def within(z, edge):
        return ndtr((z + edge) / s) - ndtr((z - edge) / s)

    table = np.empty_like(grid)
    for i in range(0, len(grid), 64):
        b = grid[i : i + 64, None, None]
        x = dx + b * np.cos(phi[:, None])
        y = 0.054 + b * np.sin(phi[:, None])
        f = within(y, height)
        if nod:
            f -= 0.5 * (within(y + 4, height) + within(y - 4, height))
        table[i : i + 64] = ((within(x, 0.45) * f) @ (w / w.sum())).mean(1)
    return grid, table


def shell_weights(edges, n, table):
    """Approximate the angular throughput by steps in mu = |cos(theta)|.

    An isotropic source is uniform in mu. Each step can be written as the
    difference of two intervals starting at zero. Its spectrum is therefore
    a weighted difference of uniform distributions in velocity.
    """
    mu = np.sin(np.linspace(0.0, np.pi / 2, n + 1))
    mid = 0.5 * (mu[1:] + mu[:-1])
    # Three-point radial quadrature for constant emissivity within the shell.
    u, w = np.polynomial.legendre.leggauss(3)
    r = edges[:-1, None] + (0.5 + 0.5 * u) * np.diff(edges)[:, None]
    weight = r**2 * w
    weight /= weight.sum(axis=1, keepdims=True)
    b = r[:, :, None] * np.sqrt(1 - mid**2) / KPC_PER_ARCSEC
    transmission = (np.interp(b, *table) * weight[:, :, None]).sum(1)
    return mu[1:], -mu[1:] * np.diff(transmission, append=0.0, axis=1)


def uniform_cdf(edge, half, sigma):
    """Probability in [-edge, edge] for uniform [-half, half] plus Gaussian."""
    # The .001 km/s lower cutoff gives the Gaussian limit to about 1e-9.
    h = np.maximum(half, 0.001)

    def primitive(x):
        z = x / sigma
        return x * (ndtr(z) - 0.5) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)

    return (primitive(edge + h) - primitive(edge - h)) / h


def filtered_bins(half, sigma, base_response, filtered=True):
    """Apply the same doublet cancellation and baseline subtraction to Hα."""
    h, s = half[:, None], sigma[:, None]
    bins = np.diff(uniform_cdf(EDGES, h, s), axis=1)
    # Skip remote windows when they contain less than 1e-9 of the light.
    fast = half + 6 * sigma > SHIFT - EDGES[-1]
    if filtered and fast.any():
        h, s = h[fast], s[fast]
        remote = uniform_cdf(SHIFT + EDGES, h, s) - uniform_cdf(SHIFT - EDGES, h, s)
        bins[fast] -= 0.5 * (RATIO + 1 / RATIO) * np.diff(remote, axis=1)
        base = np.diff(uniform_cdf(BASE, h, s), axis=1)
        bins[fast] += base * base_response
    return bins


# Build this 11 MB table once per process for chains with many likelihood
# calls. Direct evaluation remains available for checking interpolation.
DV, DLOG = 2.0, 0.025
NV, NS = 1001, 133


@lru_cache(maxsize=1)
def bin_table(base):
    v = DV * np.arange(NV)
    sigmas = S_INST * np.exp(DLOG * np.arange(NS))
    return np.concatenate([filtered_bins(v, np.full(NV, s), base) for s in sigmas])


class Balmer:
    """Folded Hα likelihood. Add all wind phases before calling loglike.

    seeing and dx are the Moffat FWHM and slit offset in arcsec. attenuation
    is a common Hα screen in magnitudes. central=True extracts only the
    inner seven rows as a spatial check. See BALMER.md for priors.
    """

    def __init__(
        self,
        r_edges_kpc,
        *,
        seeing=0.992,
        beta=2.88,
        dx=0.0,
        central=False,
        nod=True,
        attenuation=0.0,
        n_angle=20,
        shape_error=0.04,
        calibration_error=0.10,
        continuum_error=0.05,
        widths=(36.0, 72.0),
        prior_steps=36,
        fast=True
    ):
        r = np.asarray(r_edges_kpc, float)
        if (
            r.ndim != 1
            or r.size < 2
            or not np.isfinite(r).all()
            or r[0] < 0.0
            or r[-1] > 10
            or np.any(np.diff(r) <= 0)
        ):
            raise ValueError("Supply increasing shell edges in 0–10 kpc")
        if beta <= 1 or seeing <= 0 or n_angle < 2 or attenuation < 0:
            raise ValueError("Invalid PSF, resolution or attenuation")
        if (
            shape_error < 0
            or not 0 <= calibration_error < 0.25
            or continuum_error < 0
            or not 0 < widths[0] < widths[1]
            or prior_steps < 2
        ):
            raise ValueError("Invalid nuisance prior")
        height = 0.08 * (7 if central else 21)
        table = ring_table(np.ceil(r[-1] / KPC_PER_ARCSEC), seeing, beta, dx, height, nod)
        self.mu, self.weight = shell_weights(r, n_angle, table)
        self.throughput = self.weight.sum(1)
        self.scale = 10 ** (-0.4 * attenuation) / L_UNIT
        self.edges = EDGES.copy()

        d = measure(central)
        self.base = d["base_response"]
        self.fast = fast
        self.blue, self.red = d["sides"]
        self.flux = self.blue + self.red
        self.noise = np.sqrt(np.diag(d["pixel_cov"]))
        # A straight continuum is estimated from remote windows. Allow one
        # common local offset and a stellar absorption template of 1 Å rms.
        offset = continuum_error * d["baseline"] * d["offset"]
        absorption = filtered_bins(np.array([0.0]), np.array([500.0]), self.base)[0]
        absorption *= d["baseline"] * 1.1228
        self.cov = (
            4 * d["pixel_cov"]
            + np.outer(offset, offset)
            + np.outer(absorption, absorption)
            + np.diag((shape_error * self.flux) ** 2)
        )
        self.whiten = np.linalg.inv(np.linalg.cholesky(self.cov))
        self.y = self.whiten @ self.flux
        self.cal_error = calibration_error
        self.amp_scale = 300.0  # half-normal narrow flux, in observed units
        self.width = np.linspace(*widths, prior_steps + 1)
        self.core = self.narrow(self.width) @ self.whiten.T
        self.nn = (self.core**2).sum(1) + self.amp_scale**-2
        self.ny = self.core @ self.y

        # Integrate over a uniform width and a truncated Gaussian flux scale.
        z, w = np.polynomial.legendre.leggauss(2 * prior_steps)
        self.cal_grid = 1.0 + 4.0 * calibration_error * z
        x, dw = np.polynomial.legendre.leggauss(prior_steps)
        self.width_grid = widths[0] + (0.5 + 0.5 * x) * (widths[1] - widths[0])
        self.templates = self.narrow(self.width_grid) @ self.whiten.T
        self.precision = (self.templates**2).sum(1) + self.amp_scale**-2
        self.cross = self.templates @ self.y
        prior = np.outer(dw, w * np.exp(-8 * z**2))
        self.log_prior = np.log(prior / prior.sum())
        self.log_norm = (
            np.log(2.0 / self.amp_scale) + np.log(np.diag(self.whiten) / np.sqrt(2 * np.pi)).sum()
        )

    @staticmethod
    def narrow(width):
        """Paired bins for unit Gaussian *observed* narrow-line flux."""
        return np.diff(erf(EDGES / (np.asarray(width)[..., None] * np.sqrt(2))))

    def predict(self, v_kms, L_ha_erg_s, sigma_kms, *, filtered=True):
        """Observed wind flux per bin. sigma includes thermal motion only once."""
        v, lum, s = np.broadcast_arrays(v_kms, L_ha_erg_s, sigma_kms, self.throughput)[:3]
        if (
            v.ndim != 1
            or v.size != self.weight.shape[0]
            or np.any(lum < 0)
            or np.any(s < 0)
            or not np.isfinite([v, lum, s]).all()
        ):
            raise ValueError("Expect one speed and nonnegative luminosity and width per shell")
        half = (np.abs(v[:, None]) * self.mu).ravel()
        sigma = np.repeat(np.hypot(s, S_INST), len(self.mu))
        weight = ((lum[:, None] * self.scale) * self.weight).ravel()
        if (
            not filtered
            or not self.fast
            or half.max() >= DV * (NV - 1)
            or sigma.max() >= S_INST * np.exp(DLOG * (NS - 1))
        ):
            return weight @ filtered_bins(half, sigma, self.base, filtered)

        # Bilinear interpolation in speed and log Gaussian width.
        table = bin_table(tuple(self.base))
        x, y = half / DV, np.log(sigma / S_INST) / DLOG
        i, j = x.astype(int), y.astype(int)
        fx, fy = x - i, y - j
        k = i + NV * j
        left, right = weight * (1 - fx), weight * fx
        return (
            (left * (1 - fy)) @ table[k]
            + (right * (1 - fy)) @ table[k + 1]
            + (left * fy) @ table[k + NV]
            + (right * fy) @ table[k + NV + 1]
        )

    def _grid(self, pred):
        """Integrate positive narrow amplitude at each width and flux scale."""
        p = self.whiten @ pred
        c = self.cal_grid
        yy = ((self.y - c[:, None] * p) ** 2).sum(1)
        a = self.precision[:, None]
        z = (self.cross[:, None] - (self.templates @ p)[:, None] * c) / np.sqrt(a)
        logp = 0.5 * (z * z - yy - np.log(a)) + log_ndtr(z)
        return self.log_prior + logp, z

    def loglike(self, pred):
        """Log likelihood marginalized over core flux, width and calibration."""
        return self.log_norm + logsumexp(self._grid(pred)[0])

    def sample_nuisance(self, pred, rng):
        """One conditional draw for a posterior wind and NumPy generator."""
        logp, z = self._grid(pred)
        probabilities = np.exp(logp.ravel() - logsumexp(logp))
        i, j = np.unravel_index(rng.choice(logp.size, p=probabilities), logp.shape)
        cal, width = self.cal_grid[j], self.width_grid[i]
        # A truncated Gaussian amplitude. Use log probabilities in the tail.
        logcdf = log_ndtr(z[i, j]) + np.log1p(-rng.random())
        amp = (z[i, j] - ndtri_exp(logcdf)) / np.sqrt(self.precision[i])
        total = cal * np.asarray(pred) + amp * self.narrow(width)
        return dict(calibration=cal, narrow_flux=amp, narrow_sigma=width, total=total)

    def _profile(self, pred, core, nn, ny):
        """Positive amplitude and bounded calibration for each trial width."""
        p = self.whiten @ pred
        b = self.cal_error * p
        d = self.y - p
        nb, nd = core @ b, ny - core @ p
        bd, bb = b @ d, 1.0 + b @ b
        t = (bd - nd * nb / nn) / (bb - nb**2 / nn)
        # If the unconstrained amplitude is negative, refit with zero core.
        t = np.clip(np.where(nd - nb * t < 0, bd / bb, t), -4.0, 4.0)
        amp = np.maximum(0.0, (nd - nb * t) / nn)
        resid = d - t[:, None] * b - amp[:, None] * core
        return np.column_stack([resid, t, amp / self.amp_scale]), t, amp

    def nuisance(self, pred):
        """Conditional best calibration, narrow component and total spectrum."""
        res, t, amp = self._profile(pred, self.core, self.nn, self.ny)
        loss = (res**2).sum(1)
        j = loss.argmin()
        width = self.width[j]
        # Refine the lowest grid point with the vertex of a local parabola.
        if 0 < j < len(loss) - 1:
            a, b, c = loss[j - 1 : j + 2]
            width += 0.5 * (a - c) / (a + c - 2 * b) * (self.width[1] - self.width[0])
            core = self.narrow(width)[None, :] @ self.whiten.T
            nn = (core**2).sum(1) + self.amp_scale**-2
            res, t, amp = self._profile(pred, core, nn, core @ self.y)
            j = 0
        cal = 1.0 + self.cal_error * t[j]
        total = cal * np.asarray(pred) + amp[j] * self.narrow(width)
        return dict(
            calibration=cal, narrow_flux=amp[j], narrow_sigma=width, total=total, residuals=res[j]
        )

    def residuals(self, pred):
        """Whitened residuals at the best nuisance fit, including two priors."""
        return self.nuisance(pred)["residuals"]
