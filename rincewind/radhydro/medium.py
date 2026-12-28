"""Optional physics in a cgs wind. Each new reservoir is extensive."""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import cascade
from ..bands import developed
from ..cloud_internal import CloudTurbulence
from ..cloud_packets import SelectiveCapture
from ..cloud_laws import CloudTail, MixingParcel
from ..clouds import Clouds, retained_fraction, sphere_measure
from ..dust import Collisions, plasma_drag
from ..feedback import Wake
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import (buoyancy, capture, charge, composition, coupling, grain_budget,
               interface_cx as cx, interior, matter, occupied, pairing, response, trapping)
from . import beam as projectiles
from .stress import WakeStress
from .shear_drive import ShearDrive
from .entropy_drive import EntropyDrive
from .stripped import Budget, StrippedGas
from .families import FamilyBreakup


@dataclass(frozen=True)
class Medium:
    """Pressure-confined clouds, turbulent eddies and comoving grains.

    Layers gives the count or relative cloud mass fractions, center first.
    For integer counts, thin outer layers resolve the illuminated skin.
    exchange_depth < 1 assigns exchange to an outer layer of that mass
    fraction. Integer counts then subdivide the remaining mass inside it.
    skin_heat directs a fraction of the condensing donor's excess enthalpy
    and dissipated slip energy into this layer's implicit energy equation.
    On a thin cooling front, layer_support sets the fraction of common
    turbulent pressure used to connect the wind and cloud densities.
    shear_drive limits the mass flux within the layer's finite width.
    Choose ShearDrive for shear-generated pressure. EntropyDrive carries
    random energy in with the wind and matches both edge dispersions.
    capture_lines includes collisional de-excitation on the optically thin
    isobaric path of mixed gas. It requires a fine-structure line table.
    capture_dust erodes solids in both donors of parcels that cool and
    return along a CloudTail or deterministic MixingParcel path.
    capture_eddy_heat is the fraction of the captured diffuse eddy energy
    that thermalizes before the mixed gas starts to cool.
    capture_nei > 0 evolves the donor ions along that path. The value
    sets the target fractional temperature change per reaction step.
    interface_light="path" integrates prompt emission along that path.
    True uses one mixed temperature and False omits prompt photons.
    interface_sources gives the fraction emitted inside each cloud layer.
    The remainder enters the ambient radiation field directly.
    internal tracks isotropic turbulent energy in each layer separately
    from diffuse eddies, thermal energy and the motion of cloud centers.
    selective_capture resolves unequal gains in cloud mass and speed.
    response gives the weak-wave adjustment time in sound crossings.
    Use 1/3 to match the initial acoustic response of a uniform sphere.
    line_width enables line trapping in uniform clouds and specifies the
    extra internal 1D rms width in cm/s, beyond thermal and modeled motions.
    For multiple layers also set line_samples to a pair of counts giving
    rays per annulus and positive velocity samples in each line profile.
    displacement excludes cloud volumes from the wind and requires an
    effective viscosity in cm²/s. Combine with response to delay the
    pressure adjustment of independent cloud streams. Turbulent flux
    memory with displacement also requires a positive porosity_lag.
    stress splits diffuse wake energy into axial and transverse motions.
    cascade_delay passes each source through three energy-transfer stages.
    entropy_mixing evolves a radial enthalpy flux driven by the thermal
    adiabat and accounts for local work against the pressure gradient.
    Use "separate" for independent stellar and wake response times.
    interface_cx returns diffuse oxygen through an atomic H skin, with
    sequential capture, reionization and radiation in the implicit solve.
    beam adds mechanical stopping, momentum transfer and surface renewal.
    molecular evolves H₂ with implicit atomic charges and thermal energy.
    Dust factors scale the initial depletion separately in each source.
    grain_collisions evolves sticking and breakup within each cloud layer.
    cloud_advection="linear" reconstructs cloud mass per radial length
    to reduce spreading of dilute streams.
    breakup releases exposed fragments into separate cloud streams at
    a rate set by lateral motions within the compact parents, optionally
    paying the gravitational work from those motions.
    """

    clouds: Clouds | None = None
    turbulence: cascade.Cascade | None = None
    wake: Wake | None = None
    dust: object = None
    layers: int | tuple = 1
    cloud_floor: float = 0.       # K
    cloud_ions: tuple | None = None
    ambient_dust: float = 0.
    wind_dust: float = 0.
    cloud_dust: float = 1.
    interface_light: bool | str = True
    interface_sources: tuple | None = field(default=None, kw_only=True)
    implicit: bool = False
    cloud_trace: float = 0.
    scattering: bool = False
    slip_heat: float = 0.     # fraction of shear energy in the cooling path
    capture_eddy_heat: float = field(default=0., kw_only=True)
    capture_nei: float = field(default=0., kw_only=True)
    capture_lines: bool = field(default=False, kw_only=True)
    selective_capture: SelectiveCapture | None = field(default=None, kw_only=True)
    capture_dust: bool = field(default=False, kw_only=True)
    grain_collisions: Collisions | None = field(default=None, kw_only=True)
    response: float | None = field(default=None, kw_only=True)
    exchange_depth: float = 1.  # participating fraction of cloud mass
    source_fraction: float = 0.   # implicit injection heat if > 0
    skin_heat: float = 0.
    layer_support: float = field(default=0., kw_only=True)
    shear_drive: ShearDrive | EntropyDrive | None = field(default=None, kw_only=True)
    internal: CloudTurbulence | None = None
    stripped: StrippedGas | None = None
    line_width: float | None = None
    line_samples: tuple | None = field(default=None, kw_only=True)
    displacement: occupied.Displacement | None = None
    stress: WakeStress | None = None
    cascade_delay: bool = field(default=False, kw_only=True)
    entropy_mixing: bool | str = field(default=False, kw_only=True)
    interface_cx: cx.InterfaceCX | None = field(default=None, kw_only=True)
    beam: projectiles.Beam | None = field(default=None, kw_only=True)
    cloud_advection: str = field(default="upwind", kw_only=True)
    molecular: pairing.Molecular | None = field(default=None, kw_only=True)
    breakup: FamilyBreakup | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.breakup is not None:
            if not isinstance(self.breakup, FamilyBreakup):
                raise ValueError("Use FamilyBreakup with pairs of parent and daughter streams")
            self.breakup.check(self)
        if self.molecular is not None:
            if not isinstance(self.molecular, pairing.Molecular) or not self.implicit or self.clouds is None:
                raise ValueError("Choose Molecular with cloud streams and implicit NEI")
        if self.cloud_advection not in ("upwind", "linear"):
            raise ValueError("Choose cloud_advection='upwind' or 'linear'")
        if self.cloud_advection == "linear" and (self.clouds is None or self.displacement is not None):
            raise ValueError("Linear cloud advection requires dilute cloud streams")
        if self.cascade_delay not in (True, False) or (self.cascade_delay and self.turbulence is None):
            raise ValueError("Use cascade_delay=True with a Cascade")
        if self.entropy_mixing not in (True, False, "separate"):
            raise ValueError("Use entropy_mixing=True, False or 'separate'")
        if self.entropy_mixing:
            if self.turbulence is None or not self.turbulence.mixing or self.turbulence.flux_memory:
                raise ValueError("Entropy mixing requires positive Cascade.mixing and flux_memory=False")
            if self.entropy_mixing == "separate" and not self.turbulence.separate_wakes:
                raise ValueError("Separate entropy currents require separate_wakes=True")
            if self.displacement is not None:
                raise ValueError("Entropy mixing requires dilute cloud volumes")
        if self.interface_cx is not None:
            if not isinstance(self.interface_cx, cx.InterfaceCX):
                raise ValueError("Supply an InterfaceCX table for surface charge exchange")
            if (not self.implicit or self.clouds is None or self.clouds.sectional
                    or self.stripped is not None):
                raise ValueError("InterfaceCX needs implicit NEI with independent cloud streams")
        if self.stress is not None:
            if self.turbulence is None or not self.turbulence.separate_wakes:
                raise ValueError("Wake stress requires separate_wakes=True")
        if self.response is not None:
            if not 0. < self.response < np.inf:
                raise ValueError("Choose a positive finite cloud response time in sound crossings")
            if self.clouds is None:
                raise ValueError("Cloud response requires cloud streams")
            if self.displacement is not None and (self.clouds.sectional or self.stripped is not None):
                raise ValueError("Cloud response with displacement requires independent cloud streams")
        if self.displacement is not None:
            if not isinstance(self.displacement, occupied.Displacement):
                raise ValueError("Supply Displacement with a physical viscosity [cm²/s]")
            if self.clouds is None or not (self.clouds.population == "fixed" or self.clouds.sectional):
                raise ValueError("Displacement requires fixed streams or sectional bins")
            if self.stress is not None:
                raise ValueError("Displacement requires isotropic pressure support")
            memory = self.turbulence is not None and self.turbulence.flux_memory
            if memory and not self.displacement.porosity_lag:
                raise ValueError("Flux memory with displacement requires positive porosity_lag")
            if self.displacement.porosity_lag and not memory:
                raise ValueError("porosity_lag requires Cascade with flux_memory=True")
            law = self.clouds.law
            if law != "fb22" and not isinstance(law, (CloudTail, MixingParcel)):
                raise ValueError("Displacement supports FB22, CloudTail, MixingParcel or StrippedGas")
        if self.stripped is not None:
            self.stripped.check(self)
        if self.internal is not None:
            if self.clouds is None:
                raise ValueError("Internal motions require cloud streams")
            if self.internal.collision and not self.clouds.sectional:
                raise ValueError("Collision stirring requires a sectional cloud population")
            if np.size(self.internal.dispersion) not in (1, len(self.clouds.classes())):
                raise ValueError("Supply one internal dispersion or one per stream")
        if (not 0. <= self.source_fraction < 1. or
                (self.source_fraction and (not self.implicit or self.clouds is None))):
            raise ValueError("A source fraction in (0,1) requires implicit clouds")
        weights = self.layers
        depth = self.exchange_depth
        if not 0. < depth <= 1.:
            raise ValueError("Choose exchange_depth in (0, 1]")
        skin = depth < 1.
        if skin and self.clouds is None:
            raise ValueError("Surface exchange requires clouds")
        if not 0. <= self.skin_heat <= 1.:
            raise ValueError("Choose skin_heat in [0, 1]")
        if isinstance(weights, (int, np.integer)):
            if weights < 1:
                raise ValueError("Choose at least one cloud layer")
            if skin and weights < 2:
                raise ValueError("Surface exchange requires at least two cloud layers")
            n = weights-1 if skin else weights
            weights = np.diff(np.linspace(0., 1., n+1)**2)[::-1]
            if skin:
                weights = np.r_[(1.-depth)*weights, depth]
        weights = np.asarray(weights, float)
        if (weights.ndim != 1 or not weights.size or not np.isfinite(weights.sum())
                or not (weights > 0.).all()):
            raise ValueError("Supply positive finite cloud layer masses")
        weights = weights/weights.sum()
        if skin and (len(weights) < 2 or not np.isclose(weights[-1], depth, rtol=1.e-12, atol=0.)):
            raise ValueError("The outermost layer mass fraction must equal exchange_depth")
        object.__setattr__(self, "layers", tuple(weights))
        if self.interface_sources is not None:
            source = np.asarray(self.interface_sources, float)
            if (not self.implicit or not self.interface_light or self.clouds is None
                    or self.clouds.sectional or self.stripped is not None):
                raise ValueError("Embedded light needs independent clouds and implicit radiation")
            if (source.shape != weights.shape or not (source >= 0.).all()
                    or source.sum() > 1.):
                raise ValueError("Supply one nonnegative light fraction per layer totaling at most one")
            object.__setattr__(self, "interface_sources", tuple(source))
        if self.internal is not None and self.internal.mixing and len(weights) < 2:
            raise ValueError("Internal mixing needs at least two cloud layers")
        if self.selective_capture is not None:
            if not isinstance(self.selective_capture, SelectiveCapture):
                raise ValueError("Supply SelectiveCapture with the mean donor fraction per encounter")
            if (self.clouds is None or not self.clouds.sectional or
                    self.clouds.mass.velocity_edges is None):
                raise ValueError("Selective capture requires sectional mass and velocity bins")
            if (len(weights) != 1 or self.internal or self.response or self.stripped or
                    self.displacement or self.source_fraction):
                raise ValueError("Selective capture requires one dilute layer in thermal pressure "
                                 "balance without deferred heating")
            if self.selective_capture.nodes and not capture.enabled(self.clouds.law):
                raise ValueError("SelectiveCapture.cooling requires a cloud cooling path")
        if self.line_samples is not None:
            samples = np.asarray(self.line_samples)
            if (self.line_width is None or samples.shape != (2,) or samples.dtype.kind not in "iu"
                    or samples[0] < 2 or samples[1] < 8):
                raise ValueError("Supply line_width and line_samples=(rays>=2, speeds>=8)")
            object.__setattr__(self, "line_samples", tuple(map(int, samples)))
        if self.line_width is not None:
            if self.clouds is None or not 0. <= self.line_width < np.inf:
                raise ValueError("Line trapping requires clouds and a nonnegative finite width")
            if len(weights) > 1 and self.line_samples is None:
                raise ValueError("Choose single-layer clouds or set line_samples for layered transfer")
        if self.cloud_ions is not None:
            object.__setattr__(self, "cloud_ions", tuple(self.cloud_ions))
        if self.wake is not None and (self.clouds is None or self.turbulence is None):
            raise ValueError("A cloud wake needs both clouds and turbulent energy")
        if not 0. <= self.cloud_floor < np.inf:
            raise ValueError("Need a nonnegative cloud temperature floor in kelvin")
        if not 0. <= self.cloud_trace < 1.:
            raise ValueError("Choose a trace threshold below the diffuse shell mass")
        law = None if self.clouds is None else self.clouds.law
        thin = getattr(law, "thin_front", None) is not None
        if self.skin_heat and (not self.implicit or not (skin or thin and len(weights) == 1)):
            raise ValueError("skin_heat requires implicit surface exchange or a single-layer thin front")
        if not 0. <= self.layer_support <= 1.:
            raise ValueError("Choose layer_support in [0, 1]")
        if self.layer_support and (not thin or self.internal is None or self.turbulence is None):
            raise ValueError("layer_support needs a thin front and turbulence in both phases")
        if self.shear_drive is not None:
            if not isinstance(self.shear_drive, (ShearDrive, EntropyDrive)) or not self.layer_support:
                raise ValueError("Choose ShearDrive or EntropyDrive and enable layer_support")
            if not isinstance(law, CloudTail) or law.thin_front != 1.:
                raise ValueError("shear_drive needs a single CloudTail law with thin_front=1")
            split = isinstance(self.shear_drive, EntropyDrive) and law.annuli > 1
            if law.n_paths > 1 and not split:
                raise ValueError("Use a single CloudTail path or EntropyDrive with several annuli")
            if self.stripped is not None or self.internal.capture or self.capture_eddy_heat:
                raise ValueError("shear_drive excludes stripping streams and other capture heating")
        if isinstance(law, CloudTail) and law.stretch and law.dispersal and self.internal is None:
            raise ValueError("CloudTail dispersal requires internal cloud turbulence")
        if isinstance(law, CloudTail) and law.postshock and self.slip_heat != 1.:
            raise ValueError("A postshock cloud donor requires slip_heat=1")
        if isinstance(law, CloudTail) and law.n_paths > 1 and self.selective_capture:
            raise ValueError("Use a single CloudTail mixture with selective capture")
        if self.interface_light not in (True, False, "path"):
            raise ValueError("Choose True, False or 'path' for interface_light")
        if self.interface_light == "path" and not (
                isinstance(law, (CloudTail, MixingParcel)) and capture.enabled(law)):
            raise ValueError("interface_light='path' requires CloudTail or a MixingParcel cooling path")
        if self.capture_lines and not capture.enabled(law):
            raise ValueError("capture_lines requires a cloud cooling path")
        if thin:
            if self.skin_heat == 1.:
                raise ValueError("A thin front must radiate some of the incident heat")
            if self.slip_heat != 1. or self.interface_light not in ("path", False):
                raise ValueError("A thin front requires slip_heat=1 and interface_light='path' or False")
            if self.capture_nei or self.capture_dust or self.selective_capture or self.molecular:
                raise ValueError("A thin front requires atomic gas without parcel processing")
        if self.capture_dust:
            if not (isinstance(law, CloudTail) or
                    isinstance(law, MixingParcel) and capture.enabled(law) and law.deterministic):
                raise ValueError("capture_dust requires CloudTail or a deterministic MixingParcel path")
            if self.stripped is not None:
                raise ValueError("capture_dust is incompatible with a stripped carrier")
        if (not 0. <= self.slip_heat <= 1. or
                (self.slip_heat and not capture.enabled(law))):
            raise ValueError("Use slip_heat between 0 and 1 with a cloud cooling path")
        if not 0. <= self.capture_eddy_heat <= 1.:
            raise ValueError("capture_eddy_heat must lie between 0 and 1")
        if self.capture_eddy_heat and (self.turbulence is None or not capture.enabled(law) or
                                       getattr(law, "partial_cooling", False)):
            raise ValueError("capture_eddy_heat requires diffuse turbulence and a full cooling path")
        if not 0. <= self.capture_nei <= .2:
            raise ValueError("Use capture_nei between 0 and 0.2")
        if self.capture_nei:
            if not (isinstance(law, CloudTail) and self.clouds.f_cool and self.interface_light == "path"):
                raise ValueError("capture_nei requires CloudTail growth and interface_light='path'")
            if self.slip_heat != 1. or (self.turbulence is not None and self.capture_eddy_heat != 1.):
                raise ValueError("capture_nei requires full heating by slip and captured eddies")
            if self.molecular is not None or self.interface_cx or self.skin_heat or self.selective_capture:
                raise ValueError("capture_nei excludes molecules, interface CX, skin_heat and selective capture")
        if not all(0. <= f <= 1. for f in (self.ambient_dust, self.wind_dust, self.cloud_dust)):
            raise ValueError("Seed dust fractions must be between zero and one")


@dataclass(frozen=True)
class CloudSeed:
    """Initial shell-averaged density [g/cm³] per stream, speed [cm/s] and T [K].

    Arrays broadcast over (stream, shell). With temperature=None, use the
    specific enthalpy of the source. The source also sets the composition.
    pressure_ratio sets the initial total interior to ambient pressure
    ratio when response is enabled. Omit it for pressure balance.
    """

    density: object
    velocity: object = 0.
    temperature: object = None
    pressure_ratio: object = None


class ShockLoss(NamedTuple):
    """Reference-composition CIE loss per density squared for cloud collisions."""

    log_theta: jax.Array
    loss: jax.Array

    @property
    def cutoff(self):
        return 10.**self.log_theta[0]

    def rate_at(self, specific_pressure):
        return jnp.interp(jnp.log10(specific_pressure), *self, left=0.)


class Setup(NamedTuple):
    radius: float
    grains: tuple | None
    composition: jax.Array
    collisional: jax.Array | None
    collisions: ShockLoss | None
    cloud_scale: jax.Array | None = None
    capture: tuple | None = None
    interface_cx: cx.Table | None = None
    molecular: pairing.Groups | None = None
    grain_emission: jax.Array | None = None


# Integrated over the domain and time. Entries are energies in erg except
# for mass transfers (g) and the two counts.
TOTALS = ("growth", "shedding", "splits", "mergers", "mixing_loss", "collision_loss",
          "projection_loss", "stream_loss", "gravity_error", "wake", "dropout",
          "dissipated", "dust_absorbed", "dust_heat", "infrared", "cloud_floor",
          "stellar_K", "eddy_work", "eddy_export", "eddy_limited", "initial_K",
          "scattering_work", "escaped_light", "shielded_light", "partial_loss", "skin_heat",
          "dissolved", "capture_spread", "capture_unsampled", "ejecta_drag")

INTERNAL = ("internal_seed", "internal_launch", "internal_export", "internal_shed",
            "internal_drive", "internal_work", "internal_decay", "internal_capture", "internal_collision")


def accounts(K, entropy=False):
    """Cumulative transfer names for this choice of cloud physics."""
    names = TOTALS if K is None else TOTALS+INTERNAL
    return names+("entropy_work",) if entropy else names


class Components(NamedTuple):
    cold: jax.Array
    KL: jax.Array
    grains: jax.Array       # hot grain mass and number
    flux: jax.Array         # last photon field in every cloud layer
    interface: jax.Array    # last prompt emission in photons/s per band
    totals: jax.Array
    peak_filling: float
    cloud_out: jax.Array
    surface: jax.Array      # cloud surface times density^(2/3) / (36π)^(1/3)
    dust_budget: jax.Array  # [transfer, diffuse or cloud, graphite or silicate], g
    J: jax.Array            # 0 columns if off, 1 or 2 for entropy mixing, 3 or 4 for flux memory
    cloud_K: jax.Array | None = None  # [stream, cell, layer], erg
    stripped: jax.Array | None = None  # cumulative transfers by parent
    cloud_V: jax.Array | None = None   # actual volume per stream, shell and layer [cm³]
    viscous_heat: jax.Array | None = None  # cumulative dissipation, diffuse then streams
    axial: jax.Array | None = None     # axial energy fraction of the diffuse wake
    retained_mass: jax.Array | None = None  # surviving launch material [stream, cell], g
    stages: jax.Array | None = None  # eddy energy fractions [cell, source, stage]
    cx_growth: jax.Array | None = None      # last condensation by shell and stream [g/s]
    cx_geometry: jax.Array | None = None    # speed, neutral column, returning flux
    cx_rate: jax.Array | None = None        # last capture, energy and photon rates
    cx_total: jax.Array | None = None       # integrated over time, shells and streams
    h2_rate: jax.Array | None = None        # last molecular event and energy rates by phase
    h2_total: jax.Array | None = None       # integrated by diffuse gas and clouds
    opening: jax.Array | None = None        # families beginning to separate [stream, cell]
    compression_bias: jax.Array | None = None  # wind work above adiabatic compression after heating [erg]
    separation_work: jax.Array | None = None  # cumulative increase in gravitational energy [erg]
    log_open: jax.Array | None = None  # log open-volume fraction for turbulent transport
    beam_reserve: jax.Array | None = None  # wind assigned to ordinary drag [g/s]
    beam_column: jax.Array | None = None   # all gas-phase H nuclei [cm⁻²]
    beam_motion: jax.Array | None = None   # line speed and axial/transverse variances
    beam_rate: jax.Array | None = None     # mechanical and ion transfers by stream
    beam_total: jax.Array | None = None
    interface_by_stream: jax.Array | None = None  # [stream, cell, band], photons/s


def record(medium, **values):
    """Add named transfers to the cumulative budgets."""
    names = accounts(medium.cloud_K, medium.J.shape[1] in (1, 2))
    delta = jnp.stack([jnp.sum(values.get(key, 0.)) for key in names])
    return medium._replace(totals=medium.totals+delta)


def setup(model, net, radius, g, curve):
    """Keep small options static and large physical tables on the device."""
    grains = model.dust
    yield_table = None
    if model.grain_collisions is not None:
        if not isinstance(model.grain_collisions, Collisions) or model.clouds is None:
            raise ValueError("Use dust.Collisions with cloud streams")
        if grains is None or grains.edges is None:
            raise ValueError("Grain collisions require dust.mixture(..., mixing=True)")
        if model.grain_collisions.plasma and model.internal is not None:
            yield_table = model.grain_collisions.photo_yield*plasma_drag.table(grains)
    surface = None if model.interface_cx is None else cx.setup(model.interface_cx, net)
    if model.beam is not None and (not isinstance(model.beam, projectiles.Beam) or surface is None):
        raise ValueError("Use Beam with an InterfaceCX table")
    if model.beam is not None:
        if model.beam.streams is not None and max(model.beam.streams) >= len(model.clouds.classes()):
            raise ValueError("Beam stream index exceeds the number of cloud classes")
        if model.beam.surface_response and (model.response is None or len(model.layers) < 2):
            raise ValueError("Surface response requires finite response and two or more layers")
        if model.beam.renewal and (model.internal is None or len(model.layers) < 2):
            raise ValueError("Surface renewal requires CloudTurbulence and two or more layers")
        if model.beam.geometry != "sphere" and not isinstance(model.clouds.law, CloudTail):
            raise ValueError("A beam on cloud tails needs a CloudTail law")
        if model.beam.helium and not np.array_equal(net.element[:5], [0, 0, 1, 1, 1]):
            raise ValueError("Helium stopping requires H followed by He")
        if model.beam.helium and (net.members[:, 1].sum() != 3 or net.nuclei[1] <= 0.):
            raise ValueError("Helium stopping requires a positive He abundance")
    if model.capture_dust and grains is None:
        raise ValueError("capture_dust needs a dust mixture")
    if model.scattering and grains is None:
        raise ValueError("Scattering needs a dust mixture")
    if grains is not None:
        cfg = grains.charging
        if cfg is not None and not model.implicit and (cfg.hydrogen or cfg.return_neutral or cfg.gas_heat):
            raise ValueError("Graphite-assisted recombination and gas heating require implicit NEI")
        if curve is not None:
            raise ValueError("Use per-ion cooling to account for grain depletion")
        if model.capture_lines and np.any(grains.nuclei[:, :2] != 0.):
            raise ValueError("capture_lines requires undepleted hydrogen and helium")
        if (grains.nuclei.shape[-1] != len(net.nuclei)
                or not np.array_equal(grains.photon, net.photon)):
            raise ValueError("Build the dust mixture for this plasma and photon grid")
    clouds = model.clouds
    x = (net.electrons == 0.).astype(float)
    if model.cloud_ions is not None:
        x = np.asarray(model.cloud_ions, float)
        if (x.shape != net.weight.shape or np.any(x < 0.)
                or not np.allclose(x @ net.members, 1., rtol=0., atol=1.e-12)):
            raise ValueError("Supply cloud ion fractions summing to one per element")
    material = matter.seed(net, grains, x, model.cloud_dust)
    cie = collisions = None
    if clouds is not None:
        for c in clouds.classes():
            if c.mdot and (radius*c.launch_inner >= g.edge[-1] or radius*c.launch_outer <= g.edge[0]):
                raise ValueError("Each active cloud source must overlap the wind grid")
        T = 10.**net.logT
        cie = charge.equilibrium(net, T, np.ones_like(T), np.zeros((len(T), len(net.photon))))
        if getattr(clouds.population, "radiative_sticking", False):
            # The pair law uses P/rho and cooling per rho squared.
            N = cie*net.weight
            ne = cie @ net.electrons
            theta = K_B*T*(N.sum(1)+ne)
            power = ne*(N*net.power).sum(1)
            power += coupling.neutral_loss(net, charge.interval(net.logT, T), N)
            if curve is not None:
                power = net.nuclei[0]**2*jnp.interp(net.logT, *curve, left=0.)
            if not np.all(np.diff(theta) > 0.):
                raise ValueError("Cloud collisions need increasing equilibrium P/rho")
            collisions = ShockLoss(jnp.log10(theta), power)
    path = None
    if clouds is not None and capture.enabled(clouds.law):
        path = capture.table(net, curve, lines=model.capture_lines,
                             spectrum=model.interface_light == "path")
    return replace(model, dust=None, interface_cx=None), Setup(
        radius, grains, material, cie, collisions, capture=path, interface_cx=surface,
        grain_emission=yield_table)


def ambient(net, model, setup):
    """Count only gas-phase particles when solving for the initial charges."""
    if model is None or setup.grains is None or not model.ambient_dust:
        return net
    neutral = charge.neutral(net).astype(float)
    carriers = matter.seed(net, setup.grains, neutral, model.ambient_dust)
    available = carriers[:len(net.weight)] @ net.members
    scale = available[net.element]
    return net._replace(nuclei=net.nuclei*available, weight=net.weight*scale,
                        electrons=net.electrons*scale)


def populate(setup, weights, grid, state):
    """Assign the source composition and enthalpy to each layer."""
    carriers = state[..., :1]*setup.composition
    record = matter.distribute(carriers, matter.enthalpy(grid, state), weights)
    return jnp.concatenate((state, record), axis=-1)


def initial(p, model, U, populations, T, cloud, eddies):
    """Partition the reservoirs without changing the diffuse temperature."""
    setup, net, g = p.medium, p.plasma, p.grid
    n, ni = populations.shape
    matter0 = matter.seed(net, setup.grains, populations, model.ambient_dust)
    ions = matter0[:, :ni]
    particles = net.weight + net.electrons
    reduced = K_B*T*((ions-populations) @ particles)/(GAMMA-1.)
    KL = jnp.zeros((n, 2 if model.turbulence is None else model.turbulence.width))
    if eddies is not None:
        if model.turbulence is None:
            raise ValueError("Choose a Cascade to evolve initial eddies")
        v, length = [np.broadcast_to(x, n) for x in eddies]
        if not np.all(np.isfinite([v, length])) or np.any(v < 0.) or np.any(length <= 0.):
            raise ValueError("Supply nonnegative rms speeds and positive eddy sizes")
        KL = cascade.inject(.5*U[:, 0]*v**2, length, separate=model.turbulence.separate_wakes)
    K = cascade.energy(KL)
    U = jnp.asarray(U).at[:, 2].add(reduced+K)
    classes = () if model.clouds is None else model.clouds.classes()
    shape = len(classes), n
    source = jnp.zeros((*shape, 5))
    if cloud is not None:
        if not classes:
            raise ValueError("Choose a Clouds model for initial clouds")
        m = np.broadcast_to(cloud.density, shape)*g.volume
        v = np.broadcast_to(cloud.velocity, shape)
        specific = model.clouds.temperature
        if cloud.temperature is not None:
            specific = K_B*np.asarray(cloud.temperature)*(setup.composition[:ni] @ particles)
        h = GAMMA/(GAMMA-1.)*np.broadcast_to(specific, shape)
        if np.any(m < 0.) or np.any(h <= 0.) or not np.all(np.isfinite([m, v, h])):
            raise ValueError("Check cloud density, velocity and temperature")
        count = m/np.asarray([c.mass for c in classes])[:, None]
        source = jnp.stack((m, m*v, m*(h+.5*v*v+g.phi), jnp.zeros_like(m), count), -1)
    Kcloud = None
    if model.internal is not None:
        Kcloud = model.internal.injection(source[..., 0], model.layers)
        source = source.at[..., 2].add(GAMMA*Kcloud.sum(-1))
    C = populate(setup, model.layers, g, source)
    stretch = model.clouds is not None and model.clouds.stretching
    surface = sphere_measure(C) if stretch else jnp.zeros((0, n))
    bands = len(net.photon)
    entries = 0 if setup.grains is None else len(grain_budget.ENTRIES)
    if model.capture_dust or model.grain_collisions is not None:
        entries += len(grain_budget.PASSAGE)
    if model.grain_collisions is not None:
        entries += len(grain_budget.PAIRS)
    width = 0 if model.turbulence is None else model.turbulence.flux_width
    if model.entropy_mixing:
        width = 2 if model.entropy_mixing == "separate" else 1
    J = jnp.zeros((n, width))
    totals = jnp.zeros(len(accounts(Kcloud, model.entropy_mixing)))
    extra = Components(C, KL, matter0[:, ni:],
                       jnp.zeros((n, len(classes)*len(model.layers), bands)),
                       jnp.zeros((n, bands)), totals, 0., jnp.zeros(5),
                       surface, jnp.zeros((entries, 2, 2)), J, Kcloud)
    if model.interface_sources is not None:
        extra = extra._replace(interface_by_stream=jnp.zeros((len(classes), n, bands)))
    if setup.interface_cx is not None:
        width = cx.LINES.start+len(setup.interface_cx.groups)
        extra = extra._replace(cx_growth=jnp.zeros((n, len(classes))),
                               cx_geometry=jnp.zeros((n, len(classes), 3)),
                               cx_rate=jnp.zeros((n, len(classes), width)),
                               cx_total=jnp.zeros(width))
    if model.beam is not None:
        shape = (n, len(classes))
        extra = extra._replace(beam_reserve=jnp.zeros(shape), beam_column=jnp.zeros(shape),
                               beam_motion=jnp.zeros((*shape, len(setup.interface_cx.groups), 3)),
                               beam_rate=jnp.zeros((*shape, projectiles.WIDTH)), beam_total=jnp.zeros(projectiles.WIDTH))
    if model.clouds is not None and model.clouds.retained_mass:
        extra = extra._replace(retained_mass=C[..., 0])
    if model.breakup is not None:
        extra = extra._replace(opening=jnp.zeros_like(C[..., 4]))
        if model.breakup.binding:
            extra = extra._replace(separation_work=jnp.array(0.))
    if model.stress is not None and model.stress.return_time:
        extra = extra._replace(axial=jnp.full(n, 1./3.))
    if model.cascade_delay:
        extra = extra._replace(stages=developed(KL))
    if Kcloud is not None:
        extra = record(extra, internal_seed=Kcloud)
    if model.response is not None:
        P = buoyancy.pressure(g, U)
        V = response.volume(C, model.layers, P)
        if cloud is not None and cloud.pressure_ratio is not None:
            ratio = np.broadcast_to(cloud.pressure_ratio, shape)
            if np.any(ratio <= 0.) or not np.all(np.isfinite(ratio)):
                raise ValueError("Need positive, finite initial cloud pressure ratios")
            V = V/ratio[..., None]
            C = C.at[..., 2].add((1.-ratio)*V.sum(-1)*P)
            extra = extra._replace(cold=C)
        extra = extra._replace(cloud_V=V)
    elif cloud is not None and cloud.pressure_ratio is not None:
        raise ValueError("Initial cloud pressures require a finite pressure response")
    if model.stripped is not None:
        count = len(classes) - model.stripped.groups.parents(len(classes))
        extra = extra._replace(stripped=jnp.zeros((len(Budget._fields), count)))
    if model.displacement:
        U, diffuse = occupied.release(g, U, C, extra.cloud_V)
        if np.any(diffuse <= 0.):
            i = int(np.argmin(diffuse))
            raise ValueError(f"Initial clouds exhaust the available volume in shell {i}, "
                             f"r={float(g.center[i]):.6g} cm")
        ions = ions*diffuse[:, None]
        K = K*diffuse
        extra = extra._replace(grains=extra.grains*diffuse[:, None],
                               KL=KL*diffuse[:, None],
                               viscous_heat=jnp.zeros(1+len(C)))
        if model.response is not None:
            extra = extra._replace(compression_bias=0.)
        if model.displacement.porosity_lag:
            extra = extra._replace(log_open=jnp.log(diffuse))
    if setup.grains is not None:
        extra = grain_budget.record(extra, initial=grain_budget.inventory(p, extra))
    if model.molecular is not None:
        initial = pairing.inventory(net, model.layers, ions, C)
        total = jnp.zeros((len(pairing.TOTALS), 2)).at[0].set(initial)
        rate = jnp.zeros((n, 1+len(classes)*len(model.layers), len(pairing.EVENTS)))
        extra = extra._replace(h2_rate=rate, h2_total=total)
    a = matter.phases(g, U, ions, extra, model.layers, model.displacement)
    peak = jnp.max((a.mass[:, 1:]/a.density[:, 1:]).sum(1)/g.volume)
    if peak >= 1.:
        raise ValueError("Initial clouds occupy more than the available volume")
    extra = record(extra, initial_K=K)
    return U, ions, extra._replace(peak_filling=peak)


def profile(p, model, g, s):
    """Layer properties. Values of T and density in empty layers are undefined."""
    net = p.plasma
    a = matter.phases(g, s.U, s.ions, s.medium, model.layers, model.displacement)
    volume, radius = matter.cloud_volumes(a, s.medium, model.layers)
    x = matter.fractions(net, a)
    ne, T = matter.thermal(net, a, x)
    ions, grains = matter.unpack(net, a.material, p.medium.grains)
    flux = jnp.concatenate((s.flux[:, None], s.medium.flux), axis=1)
    area = 4.*jnp.pi*radius**2*s.medium.cold[..., 4]
    shape = 1.
    if model.clouds is not None and model.clouds.stretching:
        spheres = sphere_measure(s.medium.cold)
        shape = jnp.maximum(1., s.medium.surface/jnp.where(spheres > 0., spheres, 1.))
    cloud_shape = {}
    if s.medium.retained_mass is not None and hasattr(model.clouds.law, "mixing_area"):
        fraction = retained_fraction(s.medium.cold, s.medium.retained_mass)
        law = model.clouds.law
        if isinstance(law, CloudTail):
            cloud_shape["cloud_head_radius"] = radius*jnp.cbrt(fraction)
            if law.bow_shock or law.overlap != "none":
                slip = a.velocity[:, 0]-a.velocity[:, 1::len(model.layers)].T
                mach2 = slip**2 * a.density[:, 0]/(GAMMA*a.pressure[:, 0])
                exposed = law.capture_area(fraction, shape, mach2, radius,
                                           s.medium.cold[..., 4], g.volume)
                cloud_shape["capture_area"] = area*exposed
            if law.capsule:
                cloud_shape["cloud_stretch_length"] = 2.*radius*(shape-1.)
                shape = law.active_shape(fraction, shape)
            cloud_shape["cloud_tail_length"] = 2.*radius*(shape-1.)
        shape = law.mixing_area(fraction, shape)
    fields = dict(mass=a.mass, temperature=T, density=a.density, velocity=a.velocity,
                  ne=ne, nH=composition.hydrogen(p, a.density, x), fractions=x, flux=flux,
                  ions=ions, dust_mass=grains.mass, grain_count=grains.number,
                  cloud_radius=radius, interface_area=area*shape,
                  filling=volume.sum(axis=(0, 2))/g.volume,
                  elements=matter.elements(net, p.medium.grains, a.material))
    fields.update(cloud_shape)
    if s.medium.interface_by_stream is not None:
        fields["interface_by_stream"] = s.medium.interface_by_stream
    if p.medium.grains is not None and p.medium.grains.area_optics is not None:
        fields["grain_area"] = grains.area
    if model.molecular is not None:
        fields["nH2"] = jnp.where(a.mass > 0., a.density*x[..., -1]*net.weight[-1], 0.)
        fields.update({"h2_"+k: s.medium.h2_rate[..., i] for i, k in enumerate(pairing.EVENTS)})
    if s.medium.cx_rate is not None:
        speed, column, intercepted = jnp.moveaxis(s.medium.cx_geometry, -1, 0)
        fields.update(cx.budget(p.medium.interface_cx, s.medium.cx_rate),
                      cx_speed=speed, cx_column=column, cx_flux=intercepted, cx_growth=s.medium.cx_growth)
    if s.medium.beam_rate is not None:
        velocity, axial, transverse = jnp.moveaxis(s.medium.beam_motion, -1, 0)
        fields.update(projectiles.budget(s.medium.beam_rate), beam_reserve=s.medium.beam_reserve,
                      beam_column=s.medium.beam_column, cx_velocity=velocity,
                      cx_axial_variance=axial, cx_perp_variance=transverse)
    if s.medium.retained_mass is not None:
        fields["cloud_retained_mass"] = s.medium.retained_mass
    if s.medium.opening is not None:
        fields["cloud_opening_count"] = s.medium.opening
    if model.internal is not None:
        K = matter.flatten(s.medium.cloud_K)
        m = a.mass[:, 1:]
        fields['cloud_dispersion'] = jnp.sqrt((GAMMA-1.)*K/jnp.where(m > 0., m, 1.))
        if interior.active(model):
            speed = matter.streams(fields["cloud_dispersion"], model.layers)
            rate = interior.rates(model.internal, model.layers, volume, radius, speed, model.beam)
            fields["cloud_mixing_rate"] = rate*s.medium.cold[..., 0, None, None]
    if model.response is not None:
        heat = matter.layers(s.medium.cold[..., 5:], model.layers)[..., -1]
        pressure = response.BETA*heat/jnp.where(volume > 0., volume, 1.)
        fields["cloud_pressure"] = matter.flatten(pressure)
        proxy = occupied.full(g, s.U, s.medium.cold, model.displacement, s.medium.cloud_V)
        ambient = buoyancy.pressure(g, proxy)
        fields["cloud_pressure_ratio"] = matter.flatten(pressure/ambient[:, None])
        if model.beam is not None and model.beam.surface_response:
            fields["beam_response_time"] = response.duration(model, a, s.medium, ambient)[..., -1].T
        if model.displacement:
            work = occupied.credit(g, s.medium.cold, s.medium.cloud_V)
            error = jnp.abs(work-ambient*volume.sum(-1)).sum(0)
            wind_heat = ambient*(g.volume-volume.sum((0, 2)))/(GAMMA-1.)
            fields["pressure_work_error"] = error/wind_heat
    if model.line_width is not None:
        number = x.reshape(T.size, -1)*net.weight*a.density.ravel()[:, None]
        at = charge.interval(net.logT, T.ravel())
        args = p, model, a, s.medium, 2.*radius, at, number, ne.ravel()
        shape = (*T.shape, *net.fine_structure.A.shape)
        if len(model.layers) == 1:
            line, count = trapping.clouds(*args)
            continuum = line.continuum
            escaped = count[..., None]*line.escaped
            destroyed = count[..., None]*line.destroyed
        else:
            line, continuum, _ = trapping.layered(*args)
            escaped, destroyed = line.escaped, line.destroyed
            fields["line_cooling"] = line.cooling.reshape(shape)
        fields.update(line_depth=line.depth.reshape(shape),
                      line_continuum=continuum.reshape(shape),
                      line_escaped=escaped.reshape(shape),
                      line_destroyed=destroyed.reshape(shape))
    return jax.device_get(fields)
