"""Local prescriptions for pressure-confined clouds.

The default is Fielding & Bryan (2022), section 3.
https://doi.org/10.3847/1538-4357/ac2f41
"""

from collections import namedtuple
from dataclasses import asdict, dataclass, fields, replace
import json
from math import isfinite
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import cloud_registry, cloud_skin
from .cloud_registry import register
from .physics import GAMMA

# Recovering pressure subtracts kinetic and potential energy. Small errors
# at either temperature threshold must not switch on a finite source.
TEMPERATURE_RTOL = 1.e-10
_DEFAULTS = {"law": "fb22", "population": "fixed"}


def _registry(kind):
    if kind == "law":
        from .cloud_laws import LAWS
        return LAWS
    from .population import POPULATIONS
    return POPULATIONS


def builtin_names(kind):
    """Names accepted as strings by Clouds for this kind of prescription."""
    return (_DEFAULTS[kind], *_registry(kind))


def builtin(kind, name, parameters=None):
    """Construct a built-in exchange law or population model by name."""
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        raise ValueError(f"Cloud {kind} parameters must be a JSON object")
    if name == _DEFAULTS[kind]:
        if parameters:
            raise ValueError(f"{name} takes no extra {kind} parameters")
        return name
    registry = _registry(kind)
    if name not in registry:
        raise ValueError(f"Unknown cloud {kind} {name!r}. Choose from " + ", ".join(builtin_names(kind)))
    return registry[name](**parameters)


@dataclass(frozen=True)
class Sizes:
    """Individual masses, fractions of injected mass, launch annuli and speeds.

    Each annulus is an (inner, outer) pair in units of the source radius.
    By default all classes share the Clouds launch interval and velocity.
    resolve_velocity adds velocity bins within each sectional mass interval.
    """

    masses: tuple
    weights: tuple
    annuli: tuple | None = None
    velocity_edges: tuple | None = None
    velocities: tuple | None = None

    def __post_init__(self):
        for name in ("masses", "weights"):
            values = np.asarray(getattr(self, name), float)
            valid = values > 0 if name == "masses" else values >= 0
            if values.ndim != 1 or not values.size or not np.all(valid & np.isfinite(values)):
                raise ValueError("Require finite positive cloud masses and nonnegative weights")
            object.__setattr__(self, name, tuple(values.tolist()))
        if len(self.masses) != len(self.weights) or abs(sum(self.weights)-1.) > 1.e-12:
            raise ValueError("Supply one mass fraction per class, summing to one")
        if self.velocities is not None:
            v = np.asarray(self.velocities, float)
            if v.shape != (len(self.masses),) or not np.all(np.isfinite(v) & (v >= 0.)):
                raise ValueError("Supply a finite nonnegative launch velocity per class")
            object.__setattr__(self, "velocities", tuple(v.tolist()))
        if self.annuli is not None:
            bounds = np.asarray(self.annuli, float)
            if (bounds.shape != (len(self.masses), 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 0] <= 0.) or np.any(bounds[:, 1] <= bounds[:, 0])):
                raise ValueError("Supply one finite launch annulus (0 < inner < outer) per class")
            object.__setattr__(self, "annuli", tuple(map(tuple, bounds.tolist())))
        if self.velocity_edges is not None:
            edges = np.asarray(self.velocity_edges, float)
            if (edges.ndim != 1 or not edges.size or not np.isfinite(edges).all()
                    or np.any(np.diff(edges) <= 0.)):
                raise ValueError("Supply strictly increasing finite interior velocity edges")
            object.__setattr__(self, "velocity_edges", tuple(edges.tolist()))
            if (np.any(np.diff(self.pivots) <= 0.)
                    or not np.array_equal(np.repeat(self.pivots, len(edges)+1), self.masses)):
                raise ValueError("Repeat each increasing mass pivot once per velocity bin")

    @property
    def pivots(self):
        """Sectional mass grid, in order of increasing mass."""
        return self.masses[::1+len(self.velocity_edges or ())]

    def resolve_velocity(self, edges, launch=0.):
        """Split each mass interval at signed radial speeds, with open outer bins.

        Each weight goes to the interval containing its class velocity,
        or launch if velocities are omitted. Edges belong to the upper bin.
        """
        if self.velocity_edges is not None:
            raise ValueError("Velocity bins are already defined")
        if not isfinite(launch):
            raise ValueError("Launch speed must be finite")
        edges = np.asarray(edges, float)
        if edges.ndim != 1:
            raise ValueError("Supply a vector of interior velocity edges")
        bins = len(edges)+1
        weights = np.zeros((len(self.masses), bins))
        slot = np.searchsorted(edges, self.velocities or launch, side="right")
        weights[np.arange(len(self.masses)), slot] = self.weights
        annuli = None if self.annuli is None else np.repeat(self.annuli, bins, axis=0)
        v = None if self.velocities is None else np.repeat(self.velocities, bins)
        return Sizes(np.repeat(self.masses, bins), weights.ravel(), annuli, edges, v)

    @property
    def mean(self):
        """Number-weighted individual launch mass."""
        return 1. / sum(w/m for m, w in zip(self.masses, self.weights))

    @classmethod
    def power_law(cls, lower, upper, bins, slope=-2.):
        """Bin dN/dm proportional to m**slope, preserving mass and count per log bin."""
        if not (0 < lower < upper < np.inf and isfinite(slope)
                and isinstance(bins, (int, np.integer)) and bins >= 1):
            raise ValueError("Require 0 < lower < upper, a positive bin count and finite slope")
        x = np.linspace(0., np.log(upper/lower), bins+1)  # ln(m / lower)

        def integral(p):
            if p == 0:
                return np.diff(x)
            return np.exp(p*x[:-1])*np.expm1(p*np.diff(x))/p

        count = integral(slope+1)
        mass = integral(slope+2)
        return cls(lower*(mass/count), mass/mass.sum())


@dataclass(frozen=True)
class Clouds:
    """Cold injection rate, launch speed, individual launch mass and fixed P/rho.

    Set mass to Sizes for independent streams sharing the same hot gas.
    Each stream has its own velocity, count and destruction threshold.

    f_turb sets the turbulent speed relative to the slip speed. f_mix and
    f_cool set the areas for shredding and condensation. c_drag sets the
    ram-pressure force. The area factors default to 2 as in the journal
    article. Use 1/3 for both to match the preprint (arXiv:2108.05355).
    destroy_fraction and step_fraction control destruction relative
    to launch mass and the timestep for exchange. launch_inner and
    launch_outer bound the injection annulus in units of the source radius.

    law and population accept a built-in name or a JAX-compatible function
    of (local, model, cooling) returning Exchange and Counts, respectively.
    """

    mdot: float
    velocity: float
    mass: float | Sizes
    temperature: float
    f_turb: float = .1
    f_mix: float = 2.
    f_cool: float = 2.
    c_drag: float = .5
    destroy_fraction: float = .01
    step_fraction: float = .1
    launch_inner: float = 1.
    launch_outer: float = 4/3
    law: str | Callable = "fb22"
    population: str | Callable = "fixed"

    def __post_init__(self):
        if not 0 < self.launch_inner < self.launch_outer or not isfinite(self.launch_outer):
            raise ValueError("Require finite radii with 0 < launch_inner < launch_outer")
        for name in ("mdot", "velocity", "f_turb", "f_mix", "f_cool", "c_drag"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")
        for name in ("mass", "temperature"):
            value = getattr(self, name)
            if name == "mass" and isinstance(value, Sizes):
                continue
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("destroy_fraction", "step_fraction"):
            if not 0 < getattr(self, name) <= .5:
                raise ValueError(f"{name} must be in (0, 0.5]")
        for kind in _DEFAULTS:
            choice = getattr(self, kind)
            if isinstance(choice, str):
                object.__setattr__(self, kind, builtin(kind, choice))
            elif not callable(choice) or isinstance(choice, type):
                raise ValueError(f"Cloud {kind} must be a built-in name or a callable")
        if self.law is fb22:
            object.__setattr__(self, "law", "fb22")
        if self.retained_mass and not (self.sectional or self.population == "fixed"):
            raise ValueError("Retained cloud mass requires a fixed population or sectional bins")
        if self.stretching and not (self.sectional or self.population == "fixed"):
            raise ValueError("Evolving area requires 'fixed' or a sectional population")
        if self.sectional:
            if not isinstance(self.mass, Sizes) or np.any(np.diff(self.mass.pivots) <= 0.):
                raise ValueError("A sectional population needs strictly increasing mass pivots")
        elif isinstance(self.mass, Sizes) and self.population != "fixed":
            raise ValueError("Launch size classes require 'fixed' or a sectional population")
        if self.mdot and isinstance(self.mass, Sizes) and self.mass.velocity_edges is not None:
            edges = self.mass.velocity_edges
            launch = np.searchsorted(edges, self.mass.velocities or self.velocity, side="right")
            weights = np.asarray(self.mass.weights)
            if np.any((weights > 0.) & (np.arange(weights.size) % (len(edges)+1) != launch)):
                raise ValueError("Each injected class must occupy the bin of its launch velocity")
        if isinstance(self.mass, Sizes) and self.mass.annuli is not None:
            if any(a < self.launch_inner or b > self.launch_outer for a, b in self.mass.annuli):
                raise ValueError("Class annuli must lie within launch_inner and launch_outer")

    @property
    def sectional(self):
        return getattr(self.population, "sectional", False)

    @property
    def stretching(self):
        return getattr(self.law, "stretch", 0.) > 0.

    @property
    def retained_mass(self):
        """Whether the law tracks launch material that never left the cloud."""
        return getattr(self.law, "retained_mass", False)

    def classes(self):
        """Scalar-mass models for individual launch classes, in output order."""
        if not isinstance(self.mass, Sizes):
            return (self,)
        annuli = self.mass.annuli or ((self.launch_inner, self.launch_outer),)*len(self.mass.masses)
        speeds = self.mass.velocities or (self.velocity,)*len(self.mass.masses)
        return tuple(replace(self, mass=m, mdot=self.mdot*w, velocity=v, launch_inner=a, launch_outer=b,
                             population="fixed")
                     for m, w, v, (a, b) in zip(self.mass.masses, self.mass.weights, speeds, annuli))

    def metadata(self, *, checkpoint=False):
        """Flat, pickle-free metadata. Checkpoints require known code and parameters."""
        if checkpoint and type(self) is not Clouds:
            raise ValueError("Cannot serialize custom Clouds subclass for a checkpoint")
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        if isinstance(self.mass, Sizes):
            data.update(mass=self.mass.mean, masses=list(self.mass.masses), weights=list(self.mass.weights))
            if self.mass.annuli is not None:
                data["annuli"] = [list(pair) for pair in self.mass.annuli]
            if self.mass.velocity_edges is not None:
                data["velocity_edges"] = list(self.mass.velocity_edges)
            if self.mass.velocities is not None:
                data["velocities"] = list(self.mass.velocities)
        for kind in _DEFAULTS:
            choice = data[kind]
            params = {}
            if cloud_registry.registered(choice):
                data[kind], params, data[kind + "_signature"] = cloud_registry.describe(kind, choice)
            elif not isinstance(choice, str):
                # Exact type only. A user subclass can override the physics.
                for name, cls in _registry(kind).items():
                    if type(choice) is cls:
                        data[kind], params = name, asdict(choice)
                        break
                else:
                    if checkpoint:
                        raise ValueError(f"Cannot serialize custom cloud {kind} for a checkpoint")
                    label = getattr(choice, "__qualname__", type(choice).__qualname__)
                    data[kind], params = "custom:" + label, None
            data[kind + "_params"] = json.dumps(params, sort_keys=True, allow_nan=False,
                                                default=lambda value: value.item())
        return data

    @classmethod
    def from_run(cls, run, *, law=None, population=None):
        """Restore a model. Import registered classes or supply original unregistered callbacks."""
        options = {f.name: float(run["cloud_"+f.name]) for f in fields(cls) if f.name not in _DEFAULTS}
        if any(k in run for k in ("cloud_masses", "cloud_weights", "cloud_annuli",
                                  "cloud_velocity_edges", "cloud_velocities", "cold_classes")):
            if "cloud_masses" not in run or "cloud_weights" not in run:
                raise ValueError("Archive has incomplete cloud size metadata")
            options["mass"] = Sizes(run["cloud_masses"], run["cloud_weights"],
                                    run.get("cloud_annuli"), run.get("cloud_velocity_edges"),
                                    run.get("cloud_velocities"))
        legacy = not any(key in run for key in ("cloud_law", "cloud_law_params",
                                                "cloud_population", "cloud_population_params"))
        for kind, choice in (("law", law), ("population", population)):
            key = "cloud_" + kind
            name = str(run.get(key, ""))
            if name.startswith("registered:") or key + "_signature" in run:
                if key not in run or key + "_signature" not in run or key + "_params" not in run:
                    raise ValueError(f"Archive has incomplete registered cloud {kind} metadata")
                params = json.loads(str(run[key + "_params"]))
                choice = cloud_registry.restore(kind, name, params, str(run[key + "_signature"]), choice)
            elif choice is None:
                if legacy:  # Original FB22 archive with fixed number
                    continue
                if key not in run or key + "_params" not in run:
                    raise ValueError(f"Archive has incomplete cloud {kind} metadata")
                if name.startswith("custom:"):
                    raise ValueError(f"Supply {kind}= with the original cloud callback ({name})")
                params = json.loads(str(run[key + "_params"]))
                if not isinstance(params, dict):
                    raise ValueError(f"Archive has invalid cloud {kind} parameters")
                choice = builtin(kind, name, params)
            options[kind] = choice
        return cls(**options)


class Exchange(NamedTuple):
    """Gross shell mass rates (hot to cold, cold to hot) and signed force on clouds."""

    grow: jax.Array | float = 0.
    loss: jax.Array | float = 0.
    drag: jax.Array | float = 0.


class Counts(NamedTuple):
    """Gross number added/removed per shell per time and optional inverse timescale."""

    fragment: jax.Array | float = 0.
    coagulate: jax.Array | float = 0.
    frequency: jax.Array | float = 0.


class Rates(NamedTuple):
    """Gross mass rates and signed force on clouds, followed by local diagnostics."""

    grow: jax.Array
    loss: jax.Array
    drag: jax.Array
    radius: jax.Array
    chi: jax.Array
    xi: jax.Array
    tcc: jax.Array
    tcool: jax.Array

    @property
    def partial(self):
        """Additional cooling power from gas that escapes the layer."""
        return jnp.zeros_like(self.grow)


# Keep the original tuples for laws without emission from escaping gas.
RadiatingExchange = namedtuple("RadiatingExchange", (*Exchange._fields, "partial"))
RadiatingRates = namedtuple("RadiatingRates", (*Rates._fields, "partial"))


class Local(NamedTuple):
    """Shell arrays shared by exchange and number laws. See docs/cloud-api.md."""

    M: jax.Array
    N: jax.Array
    mass: jax.Array
    rho: jax.Array
    pressure: jax.Array
    vh: jax.Array
    vc: jax.Array
    zh: jax.Array
    zc: jax.Array
    radius: jax.Array
    chi: jax.Array
    slip: jax.Array
    tcc: jax.Array
    tcool: jax.Array
    xi: jax.Array
    inv_cool: jax.Array
    inv_mix: jax.Array
    drag: jax.Array
    present: jax.Array
    active: jax.Array
    volume: jax.Array | None
    position: jax.Array | None
    time: jax.Array | None
    temperature: jax.Array
    sigma: jax.Array
    inv_cold: jax.Array | None
    passive_hot: jax.Array | None
    passive_cold: jax.Array | None
    confining: jax.Array
    temperature_ratio: jax.Array
    shape: jax.Array
    driving_length: jax.Array
    inv_capture: jax.Array | None = None
    release: jax.Array | None = None
    cold_pressure: jax.Array | None = None
    retained: jax.Array | None = None
    cold_sigma: jax.Array | None = None
    hot_mass: jax.Array | None = None
    f_cool: float | None = None
    capture_limit: jax.Array | None = None  # flux per area / ambient density
    layer_drive: jax.Array | None = None    # fraction of interface heat in motions
    shock_variance: jax.Array | None = None # incoming normal stress / density
    face_variance: jax.Array | None = None  # participating cloud layer, one direction
    layer_demand: jax.Array | None = None   # cloud, wind, open volume fractions per g/s


def sphere_measure(C):
    """N m^(2/3) [g^(2/3)], proportional to sphere surface area at fixed density."""
    M, N = C[..., 0], C[..., 4]
    valid = (M > 0.) & (N > 0.)
    m = jnp.where(valid, M, 1.)/jnp.where(valid, N, 1.)
    return jnp.where(valid, M/jnp.cbrt(m), 0.)


def _moments(model):
    """Cold-only transport columns, in order, and their values at launch."""
    fields = {}
    if model.stretching:
        fields["surface"] = sphere_measure
    if model.retained_mass:
        fields["retained_mass"] = lambda C: C[..., 0]
    return fields


def pack_moments(C, model, state=None):
    """Append cold-only inventories from a mapping or initialize fresh clouds."""
    values = [seed(C) if state is None else state[key]
              for key, seed in _moments(model).items()]
    return jnp.concatenate((C, jnp.stack(values, axis=-1)), axis=-1) if values else C


def split_moments(C, model, *, projected=False):
    """Separate moment columns. After projection enforce the new sphere area."""
    fields = _moments(model)
    width = C.shape[-1]-len(fields)
    if width < 5:
        raise ValueError("Cold transport state lacks required cloud inventories")
    moments = {key: C[..., i] for i, key in enumerate(fields, width)}
    if projected and model.stretching:
        moments["surface"] = jnp.maximum(moments["surface"], sphere_measure(C))
    return C[..., :width], moments


def retained_fraction(C, retained_mass):
    """Fraction still present since launch. Empty streams have fraction zero."""
    M = C[..., 0]
    R = jnp.asarray(retained_mass)
    if R.shape != M.shape or jnp.iscomplexobj(R):
        raise ValueError("Supply one real retained_mass per cloud stream and cell")
    valid = (R >= 0.) & (R <= (1.+1.e-12)*M)
    return jnp.where(valid, jnp.minimum(R/jnp.where(M > 0., M, 1.), 1.), jnp.nan)


def local(q, C, model, cooling, *, volume=None, position=None, time=None,
          temperature=None, fields=None, confining=None, surface=None, skin=None, cloud_K=None,
          cloud_density=None, retained_mass=None, hot_mass=None):
    """Pressure-confined spheres. The ambient thermal pressure is q[:, 2].

    confining is the pressure inside each cloud, shared across bins (one
    value per shell). It defaults to the ambient thermal pressure. The
    diffuse mixed gas cools at the ambient thermal pressure in both cases.
    Optional fields(s) supplies inverse times or rms speed. With skin
    layer weights, use the outer P/rho for the interface and the mean
    for volume, density contrast and ram drag. Per-layer cloud_K adds
    internal pressure and gives s.cold_pressure at the participating face.
    With independent volumes, cloud_density=(bulk, face) supplies the
    actual densities of the cloud and its participating material.
    For laws tracking launch material, retained_mass is extensive and
    s.retained is its fraction of the current cloud mass.
    Supply hot_mass per shell when gas occupies only part of the volume.
    """
    if isinstance(model.mass, Sizes):
        if C.shape[:-1] != (len(model.mass.masses), len(q)) or C.shape[-1] < 5:
            raise ValueError("Supply cold_classes with shape (class, shell, 5) for a size spectrum")
    elif C.shape[:-1] not in ((len(q),), (1, len(q))) or C.shape[-1] < 5:
        raise ValueError("Supply one (shell, 5) state per scalar cloud mass")
    rho, v, pressure = q[:, :3].T
    if confining is None:
        confining = pressure
    else:
        confining = jnp.asarray(confining)
        if jnp.iscomplexobj(confining) or confining.shape != pressure.shape:
            raise ValueError("confining must give one real pressure per shell")
        confining = jnp.where((confining > 0.) & jnp.isfinite(confining), confining, jnp.nan)
    M, momentum, _, wind, N = jnp.moveaxis(C[..., :5], -1, 0)
    present = (M > 0) & (N > 0) & (pressure > 0) & (rho > 0)
    T = model.temperature if temperature is None else jnp.where(present, temperature, model.temperature)
    # Use finite placeholder geometry for empty shells.
    safe = jnp.where(present, M, 1.)
    mass = safe / jnp.where(present, N, 1.)
    bulk = T
    if skin is not None:
        bulk, T = cloud_skin.temperatures(C, skin, model.temperature)
    cold_pressure = None
    face_variance = None
    if cloud_K is not None:
        specific = (GAMMA-1.)*cloud_K/safe[..., None]
        support = specific.sum(-1)
        bulk = bulk + support
        face_variance = support if skin is None else specific[..., -1]/skin[-1]
        cold_pressure = confining*(T/(T+face_variance))
    rho_cl = jnp.where(present, confining/bulk, 1.)
    if cloud_density is not None:
        # Independent layer volumes. Use the participating material's
        # actual thermal pressure in its cooling time.
        density, face = cloud_density
        rho_cl = jnp.where(present, density, 1.)
        cold_pressure = jnp.where(present, T*face, confining)
    rho_h = jnp.where(present, rho, 1.)
    chi = rho_cl / rho_h
    ratio = jnp.where(present, pressure/T, 1.) / rho_h
    root_chi = jnp.sqrt(chi)
    radius = jnp.cbrt((3/(4*jnp.pi))*mass/rho_cl)
    active = present & (ratio > 1.+TEMPERATURE_RTOL)
    slip = jnp.where(present, v - momentum/safe, 0.)
    speed = jnp.where(active, jnp.abs(slip), 0.)
    crossing = speed/radius
    tcc = jnp.where(speed > 0., root_chi/jnp.where(speed > 0., crossing, 1.), jnp.inf)
    drag = (3/8)*model.c_drag*M*slip*crossing/chi  # Eq. 21, N pi r_cl^2

    # Tmix = sqrt(T_hot T_cl). Assign the diffuse layer the ambient thermal
    # pressure, so rho_mix/Tmix = rho/T_cl even with extra confinement.
    inv_cool = jnp.zeros_like(speed)
    if cooling is not None:
        Tmix = T*jnp.sqrt(ratio)
        inv_cool = jnp.where(active & (Tmix > cooling.cutoff*(1.+TEMPERATURE_RTOL)),
                             (GAMMA-1)*rho*cooling.rate_at(Tmix)/T, 0.)
    tcool = jnp.where(inv_cool > 0., 1./jnp.where(inv_cool > 0., inv_cool, 1.), jnp.inf)
    inv_mix = model.f_turb*crossing
    xi = jnp.where(inv_mix > 0., inv_cool/jnp.where(inv_mix > 0., inv_mix, 1.), 0.)
    zh = q[:, 3] if q.shape[1] > 3 else jnp.zeros_like(v)
    shape = jnp.ones_like(M)
    if surface is not None:
        area = _checked(surface, present)
        shape = jnp.maximum(1., area/(safe/jnp.cbrt(mass)))
    if model.retained_mass != (retained_mass is not None):
        raise ValueError("Supply retained_mass only for a law tracking launch material")
    retained = None if retained_mass is None else retained_fraction(C, retained_mass)
    s = Local(M, N, mass, rho, pressure, v, momentum/safe, zh, wind/safe,
              radius, chi, slip, tcc, tcool, xi, inv_cool, inv_mix, drag,
              present, active, volume, position, time, jnp.broadcast_to(T, M.shape),
              jnp.zeros_like(M), None, q[:, 4:] if q.shape[1] > 4 else None,
              C[..., 5:]/safe[..., None] if C.shape[-1] > 5 else None,
              confining, ratio, shape, jnp.zeros_like(M), cold_pressure=cold_pressure,
              hot_mass=hot_mass, f_cool=model.f_cool,
              retained=retained, face_variance=face_variance,
              cold_sigma=None if cloud_K is None else jnp.sqrt(jnp.maximum(support, 0.)))
    supply_rate = getattr(model.law, "supply_rate", None)
    if fields is None and supply_rate is None:
        return s
    supplied = {} if fields is None else fields(s)
    allowed = {"sigma", "driving_length", "inv_cool", "inv_mix", "inv_cold",
               "inv_capture", "release", "capture_limit", "layer_drive", "layer_demand", "shock_variance"}
    if set(supplied) - allowed:
        raise ValueError(f"Cloud fields must supply one or more of {sorted(allowed)}")
    checked = {}
    for key, value in supplied.items():
        mask = active
        groups = getattr(model.law, "n_paths", 1)
        if key in ("inv_capture", "capture_limit", "layer_drive", "layer_demand") and groups > 1:
            mask = jnp.broadcast_to(active, (groups, *M.shape))
        if key == "layer_demand":
            mask = jnp.broadcast_to(mask[..., None], (*mask.shape, 3))
        checked[key] = _checked(jnp.broadcast_to(value, mask.shape), mask)
    s = s._replace(**checked)
    if supply_rate is not None:
        s = s._replace(inv_mix=_checked(supply_rate(s, model), active))
    tcool = jnp.where(s.inv_cool > 0., 1./jnp.where(s.inv_cool > 0., s.inv_cool, 1.), jnp.inf)
    xi = jnp.where(s.inv_mix > 0., s.inv_cool/jnp.where(s.inv_mix > 0., s.inv_mix, 1.), 0.)
    return s._replace(tcool=tcool, xi=xi)


def fb22(s, model, cooling):
    """Fielding & Bryan (2022), equations 21, 33 and 35."""
    # Eqs. 33, 35. Evaluate inv_mix * xi^alpha as
    # inv_mix^(1-alpha) * inv_cool^alpha to keep the zero-slip limit regular.
    M, root_chi = s.M, jnp.sqrt(s.chi)
    inv_mix, inv_cool = s.inv_mix, s.inv_cool
    slow = jnp.sqrt(inv_mix)*jnp.sqrt(inv_cool)
    fast = jnp.sqrt(inv_mix)*jnp.sqrt(slow)
    grow = 3*model.f_cool*M/root_chi * jnp.where(inv_cool < inv_mix, slow, fast)
    loss = 3*model.f_mix*M/root_chi * inv_mix
    return Exchange(grow, loss, s.drag)


def _checked(value, mask, slip=None):
    """Flag invalid active rates with NaN so a compiled trial cannot commit them."""
    value = jnp.asarray(value)
    if mask.ndim == 2 and mask.shape[0] == 1 and value.shape == mask.shape[1:]:
        value = value[None, :]
    if jnp.iscomplexobj(value) or value.shape not in ((), mask.shape):
        raise ValueError("Cloud rates must be real scalars or arrays with one entry per shell")
    valid = value >= 0 if slip is None else (value == 0) | (jnp.sign(value) == jnp.sign(slip))
    return jnp.where(mask, jnp.where(valid & jnp.isfinite(value), value, jnp.nan), 0.)


def _rates(s, model, cooling):
    if (isinstance(model.mass, Sizes) and callable(model.law)
            and type(model.law) not in _registry("law").values()):
        if s.layer_demand is not None:
            raise ValueError("Layer inventories require joint evaluation of all cloud sizes")
        # User laws may depend on the injected mass and rate of each bin.
        def evaluate(i, m):
            row = s._replace(passive_hot=None)
            row = jax.tree.map(lambda a: a[i] if jnp.ndim(a) >= 2 else a, row)
            row = row._replace(passive_hot=s.passive_hot)
            return _rates(row, m, cooling)
        rows = [evaluate(i, m) for i, m in enumerate(model.classes())]
        return jax.tree.map(lambda *x: jnp.stack(x), *rows)
    partial = None
    if isinstance(model.law, str):
        g, l, d = fb22(s, model, cooling)
    else:
        raw = model.law(s, model, cooling)
        if isinstance(raw, RadiatingExchange):
            partial, raw = _checked(raw.partial, s.active), raw[:3]
        if type(raw) not in (tuple, Exchange) or len(raw) != 3:
            raise ValueError("Cloud law must return Exchange(grow, loss, drag)")
        g, l, d = raw
        g, l, d = _checked(g, s.active), _checked(l, s.active), _checked(d, s.active, s.slip)
    base = Rates(g, l, d, jnp.where(s.present, s.radius, 0.),
                 jnp.where(s.present, s.chi, 0.), s.xi, s.tcc, s.tcool)
    return base if partial is None else RadiatingRates(*base, partial)


def rates(q, C, model, cooling, **geometry):
    """Evaluate exchange and diagnostics. Escaped-parcel cooling adds a ninth field.

    q contains density, velocity, pressure and wind fraction. C contains mass,
    momentum, energy, wind mass and effective count. With Sizes, C and all
    outputs have a leading class axis. Optional volume, position and time
    supply the mesh and clock to a custom law.
    """
    return _rates(local(q, C, model, cooling, **geometry), model, cooling)


def coupled_rates(q, C, model, cooling, **geometry):
    """Evaluate both mass exchange and count changes with the same geometry."""
    return _coupled(local(q, C, model, cooling, **geometry), model, cooling)


def _coupled(s, model, cooling):
    if model.sectional:
        from .kinetic import hazards
        split, partner = hazards(s, model, cooling)
        merge = partner.sum(1)
        counts = Counts(split*s.N, .5*merge*s.N, split+merge)
    elif isinstance(model.population, str):
        zero = jnp.zeros_like(s.M)
        counts = Counts(zero, zero, zero)
    else:
        raw = model.population(s, model, cooling)
        if type(raw) not in (tuple, Counts) or len(raw) not in (2, 3):
            raise ValueError("Cloud population must return Counts(fragment, coagulate)")
        counts = Counts(*(_checked(value, s.present) for value in Counts(*raw)))
    r = _rates(s, model, cooling)
    if model.stretching:
        drive = model.law.stretch_rate(s, r.grow, r.loss)
        if hasattr(model.law, "shape_decay"):
            drive = jnp.maximum(drive, model.law.shape_decay(s)*(s.shape-1.))
        counts = counts._replace(frequency=jnp.maximum(counts.frequency, drive/s.shape))
    return r, counts
