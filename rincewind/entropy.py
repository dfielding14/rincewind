"""Material entropy bound in a spherical, transport-free wind. See docs/entropy.md."""

import operator

import numpy as np

from .physics import GAMMA, Cooling


def entropy_loss_limit(cooling, gamma=GAMMA):
    """Upper bound on -D(T**(1/(gamma-1))/rho)/Dt from optically thin cooling.

    Pass a Cooling instance, an archive's two-column table or None. The
    last power law extends to infinity. Return infinity if the loss rate
    increases there. An exponent within roundoff of zero counts as zero.
    """
    if not np.isfinite(gamma) or gamma <= 1:
        raise ValueError("Require gamma > 1")
    if cooling is None:
        return 0.
    if not isinstance(cooling, Cooling):
        table = np.asarray(cooling)
        if table.ndim != 2 or table.shape[1] != 2:
            raise ValueError("Expected a two-column cooling table")
        if not len(table):
            return 0.
        cooling = Cooling(*table.T)
    exponent = 1/(gamma-1)-1
    tol = 16*np.finfo(float).eps*max(1., abs(exponent))
    if cooling.slope[-1]+exponent > tol:
        return np.inf
    return float(np.max(cooling.rate*cooling.T**exponent))


def _check_transport(run, interval):
    keys = ("conductivity", "diffusivity", "spitzer")
    if any(np.asarray(run[key]).item() != 0 for key in keys) or "cold_U" in run:
        raise ValueError("Need a single gas with no heat or mass exchange")
    if "turbulence_parameters" not in run:
        if "turbulent_mach2" in run:
            raise ValueError("Missing turbulence parameters")
        return
    params = dict(zip(run["turbulence_names"], run["turbulence_parameters"], strict=True))
    disabled = params["mixing"] == 0 and params.get("entrainment", 0) == 0
    unseeded = params["seed"] == 0 and not np.any(run["turbulent_mach2"][interval])
    if not (disabled or unseeded):
        raise ValueError("Turbulent transport invalidates the entropy bound")


def entropy_audit(run, start=0, stop=-1, *, buffer=1, rtol=1.e-10):
    """Compare two snapshots of a powered wind with launch face budgets.

    Test the whole mass span of each final cell against the *minimum*
    initial entropy of the overlapping cells and their buffer neighbors.
    Initial gas is interpreted as piecewise constant. Exclude labels
    absent from any saved exterior domain in the interval. Unobserved
    exits and reentries or unresolved initial subcell structure can
    invalidate the inference. This is a diagnostic, never a gas update.

    Return a dict with full final-cell masks checked and violated, the
    initial minimum, the cooling-reduced floor, the observed value, and
    an upper value allowing for potential-energy quadrature. mass_deficit
    bounds the mass unable to meet the floor from below. Values at
    unchecked cells in initial and floor are NaN.
    """
    times = np.asarray(run["t"])
    first, last = range(len(times))[start], range(len(times))[stop]
    interval = slice(first, last+1)
    buffer = operator.index(buffer)
    if (first >= last or not np.isfinite(times[interval]).all()
            or not np.all(np.diff(times[interval]) > 0)
            or buffer < 0 or not 0 <= rtol < 1):
        raise ValueError("Need increasing times, nonnegative buffer and 0 <= rtol < 1")
    if "launch_flux" not in run:
        raise ValueError("Use a powered wind with face_budgets=True")
    if "geometry_kind" in run:
        raise ValueError("The potential-energy correction assumes spherical cells")
    _check_transport(run, interval)
    gamma = float(run["gamma"])
    rate = entropy_loss_limit(run["cooling"], gamma)
    if not np.isfinite(rate):
        raise ValueError("No finite loss bound with this high-temperature cooling slope")

    # Mass flowing out of the fixed source face enters the exterior and
    # pushes pre-existing labels outward. Count *all* mass, including wind.
    edges = np.asarray(run["edges"])[interval]
    mass = np.asarray(run["U"])[interval, :, 0]
    flux = np.asarray(run["launch_flux"])[interval, 0]
    launch = int(np.searchsorted(edges[0], run["rsrc"]))
    n = mass.shape[1]
    if (not 0 < launch < n or not np.all(edges[:, launch] == run["rsrc"])
            or not np.all(edges > 0) or not np.all(np.diff(edges, axis=1) > 0)
            or not np.isfinite(edges).all() or not np.isfinite(mass).all()
            or not np.all(mass > 0) or not np.isfinite(flux).all()):
        raise ValueError("Need positive gas masses and an ordered grid with a fixed source edge")
    labels = np.pad(np.cumsum(mass[:, launch:], axis=1), ((0, 0), (1, 0)))
    labels -= (flux-flux[0])[:, None]
    left, right = labels[-1, :-1], labels[-1, 1:]
    valid = (left >= labels[:, 0].max()) & (right <= labels[:, -1].min()) & (right > left)
    checked = np.pad(valid, (launch, 0))

    q = np.asarray(run["q"])[[first, last]]
    rho, p = q[:, :, 0], q[:, :, 2]
    if not (np.isfinite(rho).all() and np.isfinite(p).all() and np.all(rho > 0) and np.all(p > 0)):
        raise ValueError("Need positive finite densities and pressures")
    exponent = 1/(gamma-1)
    z0, observed = (p/rho)**exponent/rho
    initial = np.full(n, np.nan)
    before = labels[0]
    lo = np.maximum(0, np.searchsorted(before, left, side="right")-1-buffer)
    hi = np.minimum(n-launch, np.searchsorted(before, right, side="left")+buffer)
    for i in np.flatnonzero(valid):
        initial[launch+i] = z0[launch+lo[i]:launch+hi[i]].min()
    dt = float(times[last]-times[first])
    floor = np.maximum(0., initial-dt*rate)

    # A cell stores M*Phi at its volume centroid. Allow the entire
    # final mass to sit at the lower face potential. The unresolved
    # kinetic energy is nonnegative, so this gives a thermal upper bound.
    a, b = edges[-1, :-1], edges[-1, 1:]
    center = .75*(a+b)*(a*a+b*b)/(a*a+a*b+b*b)
    dphi = float(run["vc"])**2*np.log(center/a)
    upper = (p[-1]/rho[-1]+(gamma-1)*dphi)**exponent/rho[-1]
    tolerated = floor-rtol*initial
    violated = checked & (upper < tolerated)
    # Even if the mass above the floor has all the cell volume and heat,
    # its fraction is at most (upper / tolerated)**((gamma-1)/gamma).
    ratio = np.divide(upper, tolerated, out=np.ones(n), where=violated)
    deficit = mass[-1]*(1-ratio**((gamma-1)/gamma))
    return dict(checked=checked, violated=violated, initial=initial, floor=floor,
                observed=observed, upper=upper, mass=mass[-1], mass_deficit=deficit,
                rate=rate, dt=dt)
