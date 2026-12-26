"""Predict CLASSY J1416+1223 COS spectra for spheres inside spherical groups."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
C = 299792.458
# Narrow X-shooter H-alpha centroid on the air wavelength grid.
Z_HA = 1.1231556 * np.exp(-5.8923834 / C) - 1
# Vacuum Angstroms, oscillator strength, and lower level (0=ground, 1=excited).
LINES = {
    1193: [(1193.290, .575, 0), (1190.416, .277, 0), (1194.500, .737, 1), (1197.394, .150, 1)],
    1526: [(1526.707, .133, 0), (1533.431, .133, 1)],
    1265: [(1264.738, 1.09, 1), (1265.002, .113, 1), (1260.422, 1.22, 0)],
    1309: [(1309.276, .080, 1), (1304.370, .0928, 0)],
}


@lru_cache
def backend():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "silicon.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-fPIC",
                        "-shared", str(HERE / "nested.cpp"), "-o", str(lib)], check=True)
        func = ct.CDLL(str(lib)).silicon_project
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    func.argtypes = [ct.c_int] * 4 + [ct.c_double] * 2 + [ct.c_int] + [vec] * 7
    func.restype = None
    return func


def chord(t):
    """Mean absorbed fraction of a sphere with diameter optical depth t."""
    t = np.asarray(t, dtype=float)
    x = np.maximum(t, .01)
    large = 1 + 2 * ((1 + x) * np.exp(-x) - 1) / x**2
    small = t * (2/3 + t * (-1/4 + t * (1/15 + t * (-1/72 + t/420))))
    return np.where(t < .01, small, large)


def mean_cdf(x, half):
    """Average a standard Gaussian CDF uniformly from x-half to x+half."""
    def integral(z):
        return z*ndtr(z) + np.exp(-.5*z**2)/np.sqrt(2*np.pi)
    result = ndtr(x)
    use = half > 1.e-4
    y, h = x[use], half[use]
    result[use] = (integral(y+h) - integral(y-h)) / (2*h)
    return np.clip(result, 0., 1.)


def aperture(edges, source, sub):
    """Average path length and its direction cosine in each source annulus."""
    if source == "point":
        return np.ones(1), np.ones((1, len(edges)-1)), np.ones((1, len(edges)-1))
    image = np.genfromtxt(HERE / "data/nested_image.csv", names=True, delimiter=",")
    image = image[image[source] > 0]
    weights = np.repeat(image[source], sub)
    # Image radii are in units of the published 0.27 kpc half-light radius.
    a2, b2 = (0.27 * image["blo"])**2, (0.27 * image["bhi"])**2
    square = np.linspace(a2, b2, sub + 1, axis=1)
    a = np.sqrt(square[:, :-1]).reshape(-1, 1)
    b = np.sqrt(square[:, 1:]).reshape(-1, 1)
    area = b**2 - a**2
    # Area integrals of the near-side distance z and of mu*dz = dr.
    z = (2/3) * (np.maximum(0, edges**2 - a**2)**1.5
                 - np.maximum(0, edges**2 - b**2)**1.5) / area
    x = np.clip(edges, a, b)
    radial = (x-a)**2 * (x+2*a) / (3*area) + np.maximum(0, edges-b)
    dz = np.maximum(0, np.diff(z))
    mu = np.divide(np.diff(radial), dz, out=np.zeros_like(dz), where=dz > 0)
    return weights / weights.sum(), dz / np.diff(edges), mu


def response(data, dv, sigma, offset):
    """Average the line-spread function at the actual unmasked COS samples."""
    rows = np.r_[data["line"], list(LINES)]
    samples = np.split(data["wave"], np.cumsum(data["count"])[:-1])
    regions, transitions, start = [], [], 0
    for key, group in LINES.items():
        ref = group[0][0]
        idx = np.flatnonzero(rows == key)
        pix = [C * np.log(samples[k] / ref) - offset for k in idx]
        x = np.concatenate(pix)
        grid = np.arange(x.min() - 7*sigma, x.max() + 7*sigma + dv, dv)
        matrix = np.zeros((len(rows), len(grid)))
        for k, native in zip(idx, pix):
            delta = (native[:, None] - grid) / sigma
            matrix[k] = np.exp(-.5 * delta**2).mean(axis=0)
            matrix[k] /= matrix[k].sum()
        regions.append(matrix)
        for lam, f, level in sorted(group):
            transitions.append([start, len(grid), C*np.log(lam/ref)-grid[0], f*lam, level])
        start += len(grid)
    return np.hstack(regions), np.array(transitions)


class Silicon:
    """COS likelihood with the 1309 Angstrom line withheld.

    Use shell edges in kpc. See NESTED.md for geometry, units and resolution.
    """

    def __init__(self, r_edges_kpc, *, dv=4., sub=1, order=6., source="nuv",
                 alt=False, sigma_inst=None, vsys=None, mode="grouped", gradient=False):
        edges = np.asarray(r_edges_kpc, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or edges[0] < 0
                or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
            raise ValueError("Supply strictly increasing nonnegative shell edges")
        self.mode = {"grouped": 0, "independent": 1, "thin": 2}[mode]
        self.ns = len(edges)-1
        self.gradient = gradient
        self.dr = np.diff(edges)
        self.r = (edges[1:] + edges[:-1]) / 2
        self.dv, self.order = dv, order
        filename = "nested_cos_alt.npz" if alt else "nested_cos.npz"
        with np.load(HERE / "data" / filename) as d:
            self.line, self.v, self.flux, self.err, self.cont_cov = (
                d[k] for k in ("line", "v", "flux", "err", "cont_cov"))
            self.sigma = float(d["lsf_sigma"]) if sigma_inst is None else sigma_inst
            self.vsys = C * np.log((1+Z_HA)/(1+d["z"])) if vsys is None else vsys
            if not (.1 <= dv <= self.sigma <= 150 and 2 <= order <= 24
                    and 1 <= sub <= 32 and abs(self.vsys) < 500):
                raise ValueError("Check velocity grid, instrumental sigma, offset and resolution")
            self.response, self.lines = response(d, dv, self.sigma, self.vsys)
        self.use = self.line != 1309
        self.nfit = self.use.sum()
        self.ref = np.array([list(LINES).index(k) for k in self.line])
        self.weight, self.path, self.mu = aperture(edges, source, sub)
        self.meanpath = self.weight @ self.path
        self.stat = np.diag(self.err**2)

    def interval(self, speed):
        """Change in projected velocity across each ray segment, to first order."""
        if not self.gradient:
            return np.zeros_like(self.mu)
        du = np.gradient(speed, self.r) if self.ns > 1 else 0.
        dz = self.dr * self.path
        return abs(dz * (du*self.mu**2 + (1-self.mu**2)*speed/self.r))

    def shells(self, *values):
        q = np.empty((self.ns, len(values)))
        for i, x in enumerate(values):
            q[:, i] = x
        if (not np.isfinite(q).all() or q.min() < 0 or q[:, 5].min() < 1.
                or q[:, 5:].max() > 1000 or q[:, 0].max() > 10000):
            raise ValueError("Use nonnegative speeds and columns, with Doppler b >= 1 km/s")
        return q

    def predict(self, v_kms, group_hits, cloud_hits, diameter_NSiII, ne_cm3, b_kms,
                bulk_kms, internal_kms=0., *, absolute=False):
        """Return 29 transmissions relative to the appropriate red references.

        All inputs may be scalars or shell arrays. group_hits counts envelopes
        along a radial shell crossing. cloud_hits counts fragments through an
        envelope diameter. diameter_NSiII sums both levels through one fragment
        diameter in cm^-2. bulk and internal are Gaussian centroid dispersions.
        With absolute=True return (absolute bin transmissions, four references).
        """
        q = self.shells(v_kms, group_hits, cloud_hits, diameter_NSiII, ne_cm3,
                        b_kms, bulk_kms, internal_kms)
        raw = np.empty(self.response.shape[1])
        backend()(self.ns, len(self.weight), len(raw), len(self.lines), self.dv,
                  self.order, self.mode, q, self.weight, self.path, self.mu,
                  self.interval(q[:, 0]), self.lines, raw)
        obs = self.response @ raw
        bins, refs = obs[:-4], obs[-4:]
        if absolute:
            return bins, refs
        with np.errstate(divide="ignore", invalid="ignore"):
            return bins / refs[self.ref]

    def covariance(self, pred):
        return self.stat + self.cont_cov * np.outer(pred, pred)

    def residuals(self, pred, *, determinant=False):
        """Whitened residuals for fitting. Include determinant for least squares."""
        n = self.nfit
        pred = np.asarray(pred)[:n]
        cov = self.stat[:n, :n] + self.cont_cov[:n, :n] * np.outer(pred, pred)
        lower = np.linalg.cholesky(cov)
        z = solve_triangular(lower, pred-self.flux[:n], lower=True)
        if determinant:
            ld = 2 * np.log(lower.diagonal() / self.err[:n]).sum()
            z = np.r_[z, np.sqrt(max(ld, 0.))]
        return z

    def loglike(self, pred):
        """Normalized Gaussian log density of only the fitted bins."""
        if not np.isfinite(pred[:self.nfit]).all():
            return -np.inf
        z = self.residuals(pred, determinant=True)
        return -.5 * z @ z - np.log(np.sqrt(2*np.pi)*self.err[:self.nfit]).sum()

    def check(self, pred):
        """Mean and covariance of the five withheld bins conditional on the fit data."""
        n = self.nfit
        cov = self.covariance(pred)
        mix = np.linalg.solve(cov[:n, :n], cov[:n, n:]).T
        return (pred[n:] + mix @ (self.flux[:n]-pred[:n]),
                cov[n:, n:] - mix @ cov[:n, n:])

    def columns(self, v_kms, group_hits, cloud_hits, diameter_NSiII, ne_cm3, b_kms,
                bulk_kms, internal_kms=0., *, diameter_NH=None):
        """True mean columns in cm^-2 and fractions hit at any velocity.

        NH and NH_blue describe hydrogen in the fragments when diameter_NH
        is supplied. NH_blue uses the silicon velocity kernel in the COS frame.
        These diagnostics contribute no additional likelihood.
        """
        u, h, k, n, ne, b, s, t = self.shells(
            v_kms, group_hits, cloud_hits, diameter_NSiII, ne_cm3,
            b_kms, bulk_kms, internal_kms).T
        ratio = 1.919 * ne / (1650 + ne)
        g = (4/9) * h * k * n / (1+ratio)
        ground, star = self.meanpath @ g, self.meanpath @ (g * ratio)
        eff = 1650 * star / (1.919 * ground - star) if ground > 0 else np.nan
        union = lambda depth: self.weight @ (-np.expm1(-self.path @ depth))
        out = dict(Nground=ground, Nstar=star, ne_eff=eff, cover_groups=union(h),
                   cover_clouds=union(h*chord(k)), cover_independent=union(h*k*(2/3)))
        if diameter_NH is not None:
            nh = (4/9) * h * k * np.asarray(diameter_NH)
            sd = np.sqrt(s**2 + t**2 + b**2/2)
            blue = mean_cdf((self.mu * u - self.vsys) / sd, self.interval(u)/(2*sd))
            out.update(NH=self.meanpath @ nh, NH_blue=self.weight @ (self.path*blue) @ nh)
        return out
