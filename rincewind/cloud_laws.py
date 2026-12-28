"""Alternative local rates for pressure-confined clouds (see docs/cloud-laws.md)."""

from dataclasses import dataclass, field
from math import isfinite

import jax.numpy as jnp

from . import cloud_cooling, cloud_ratios, cooling_front
from .cloud_cooling import isobaric_time
from .cloud_ratios import MixingRatios
from .clouds import Exchange, RadiatingExchange, TEMPERATURE_RTOL, fb22
from .physics import GAMMA


def crushing_speed(slip, sigma, efficiency=.6):
    """Effective speed from Ghosh et al., arXiv:2510.03552, equation 5.

    sigma is the 3D rms speed in the ambient gas on the driving scale.
    efficiency is their positive f_mix, distinct from the FB22 area factor.
    """
    return jnp.hypot(slip, jnp.where(sigma >= 0., sigma/efficiency, jnp.nan))


@dataclass(frozen=True)
class TurbulentInterface:
    """FB22 gross transfers at a turbulence-modified crushing speed.

    mach sets a floor on the 3D ambient rms Mach number. Use zero with a
    resolved turbulent energy. Ram drag uses only the signed mean slip.
    See docs/interface-law.md for the calibration and its limits.
    """

    mach: float = 0.
    efficiency: float = .6

    def __post_init__(self):
        if not isfinite(self.mach) or self.mach < 0.:
            raise ValueError("mach must be nonnegative and finite")
        if not isfinite(self.efficiency) or self.efficiency <= 0.:
            raise ValueError("efficiency must be positive and finite")

    def ambient(self, s):
        """Ambient rms speed including the configured Mach floor."""
        sigma = s.sigma
        if self.mach:
            floor = self.mach*jnp.sqrt(GAMMA*s.temperature*s.temperature_ratio)
            sigma = jnp.where(sigma >= 0., jnp.maximum(sigma, floor), jnp.nan)
        return sigma

    def speed(self, s):
        return crushing_speed(s.slip, self.ambient(s), self.efficiency)

    def mixing_rate(self, s, model):
        """Inverse eddy time. Rebuild it so ambient motions enter only once."""
        return model.f_turb*jnp.where(s.active, self.speed(s)/s.radius, 0.)

    def __call__(self, s, model, cooling):
        inv_mix = self.mixing_rate(s, model)
        return fb22(s._replace(inv_mix=inv_mix), model, cooling)


@dataclass(frozen=True)
class MixingParcel(TurbulentInterface):
    """Competing cooling and escape of gas mixed at the geometric mean T.

    residence is the mean escape time in eddy times. Equal f_mix and
    f_cool imply sqrt(T_hot/T_cold) of cold mass per unit hot mass.
    cooling_path uses the time from mixed to cold at constant pressure
    for the cooling probability. deterministic uses a fixed travel time.
    partial_cooling also lets escaping material cool along that path.
    Supply s.inv_capture and s.release to override the tabulated trajectory.
    See docs/interface-law.md for the assumptions and empirical tests.
    """

    residence: float = 5.
    stretch: float = 0.
    cooling_path: bool = False
    deterministic: bool = False
    partial_cooling: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.residence) or self.residence <= 0.:
            raise ValueError("residence must be positive and finite")
        if not isfinite(self.stretch) or self.stretch < 0.:
            raise ValueError("stretch must be nonnegative and finite")
        for key in ("cooling_path", "deterministic", "partial_cooling"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be a boolean")

    def escape_rate(self, s, model):
        """Inverse mean time before a parcel leaves the interface."""
        return self.mixing_rate(s, model)/self.residence

    def stretch_rate(self, s, grow, loss):
        """Production of excess area relative to spheres [1/time]."""
        sigma = self.ambient(s)
        eddy = sigma*jnp.cbrt(s.radius/jnp.maximum(s.radius, s.driving_length))
        cold = jnp.sqrt(GAMMA*s.temperature)
        mixed = cold*s.temperature_ratio**.25
        agitation = jnp.hypot(s.slip, eddy)
        limit = jnp.hypot(cold, jnp.minimum(sigma, mixed))
        fraction = grow/jnp.where(grow+loss > 0., grow+loss, 1.)
        return self.stretch*fraction*jnp.minimum(agitation, limit)/s.radius

    def __call__(self, s, model, cooling):
        mix = self.mixing_rate(s, model)
        cool = s.inv_cool
        capture = s.inv_capture
        if capture is None and (self.cooling_path or self.partial_cooling):
            if cooling is None:
                raise ValueError("A cooling path requires a cooling table or an inv_capture field")
            mixed = s.temperature*jnp.sqrt(s.temperature_ratio)
            path = isobaric_time(s.temperature, mixed, s.pressure, cooling)
            capture = 1./jnp.where(path > 0., path, jnp.inf)
        capture = cool if capture is None else jnp.where(cool > 0., capture, 0.)
        escape = mix/self.residence
        if self.deterministic:
            depth = jnp.where(capture > 0., escape/jnp.where(capture > 0., capture, 1.), jnp.inf)
            p, lost = jnp.exp(-depth), -jnp.expm1(-depth)
        else:
            total = jnp.where(escape+capture > 0., escape+capture, 1.)
            p, lost = capture/total, escape/total
        # mix * max(1, (cool/mix)^.25), regular at zero shear and cooling.
        root = jnp.sqrt(mix)
        rate = jnp.maximum(mix, root*jnp.sqrt(root*jnp.sqrt(cool)))
        # Hot supply uses area times ambient density. Parcel enthalpy
        # fixes the mass ratio even when density and temperature contrasts differ.
        supply = 3*s.M/s.chi * rate
        if self.stretch:
            supply *= s.shape
        hot = model.f_cool*supply
        cold = model.f_mix*supply*jnp.sqrt(s.temperature_ratio)
        exchange = Exchange(hot*p, cold*lost, s.drag)
        if not self.partial_cooling:
            return exchange

        release = s.release
        if release is None:
            if cooling is None:
                raise ValueError("partial_cooling requires a cooling table or a release field")
            mixed = s.temperature*jnp.sqrt(s.temperature_ratio)
            release = cloud_cooling.released_fraction(s.temperature, mixed, s.pressure,
                                                       cooling, escape, self.deterministic)
        # Captured gas already pays its full excess enthalpy. Escaping
        # gas can radiate up to the rest of the mixture's available heat.
        fraction = jnp.clip(release-p, 0., lost)
        excess = (GAMMA/(GAMMA-1))*s.temperature*(s.temperature_ratio-1.)
        return RadiatingExchange(*exchange, hot*fraction*excess)


@dataclass(frozen=True)
class Dutta25:
    """Inflow floor of Dutta, Sharma & Gronke (2025), equations 10 and C1.

    Defaults use their expanding-wind prescription. Zero length selects the
    current cloud radius. A positive length fixes the eddy scale in code units.
    Set isobaric=False to use the FB22 internal-energy cooling time throughout.
    """

    f_sat: float = .19
    isobaric: bool = True
    length: float = 0.

    def __post_init__(self):
        for name in ("f_sat", "length"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0.:
                raise ValueError(f"{name} must be nonnegative and finite")
        if not isinstance(self.isobaric, bool):
            raise ValueError("isobaric must be a boolean")

    def __call__(self, s, model, cooling):
        factor = GAMMA if self.isobaric else 1.
        shear = fb22(s._replace(inv_cool=s.inv_cool/factor), model, cooling)
        if self.f_sat == 0. or (cooling is None and s.inv_cold is None):
            return shear

        # Use the cooling-side limit at Tc = cutoff. Gas stays at the floor,
        # but the layer immediately above Tc can still radiate.
        Tc = s.temperature
        if s.inv_cold is None:
            inv_cold = (GAMMA-1)/factor * (s.confining/Tc) * cooling.rate_at(Tc)/Tc
            inv_cold = jnp.where(Tc >= cooling.cutoff*(1.-TEMPERATURE_RTOL), inv_cold, 0.)
        else:
            inv_cold = s.inv_cold/factor
        inv_cold = jnp.where(s.inv_cool > 0., inv_cold, 0.)
        cs = jnp.sqrt(GAMMA*Tc)
        length = self.length or s.radius
        vin = self.f_sat*cs*jnp.sqrt(jnp.sqrt(length*inv_cold/cs))
        floor = 3*model.f_cool*s.M*vin/(jnp.sqrt(s.chi)*s.radius)
        return Exchange(jnp.maximum(shear.grow, floor), shear.loss, shear.drag)


@dataclass(frozen=True)
class NG24Loss:
    """FB22 growth with Nikolis & Gronke (2024), equation 24, for loss.

    This hybrid keeps spherical geometry and FB22 drag. The stripping time
    is a*tcc*sqrt(1 + Mach_hot). It is independent of f_mix and f_turb.
    """

    a: float = 2.

    def __post_init__(self):
        if not isfinite(self.a) or self.a <= 0.:
            raise ValueError("a must be positive and finite")

    def __call__(self, s, model, cooling):
        base = fb22(s, model, cooling)
        mach = jnp.abs(s.slip)/jnp.sqrt(GAMMA*s.temperature*s.temperature_ratio)
        loss = s.M/s.tcc/(self.a*jnp.sqrt(1.+mach))
        return Exchange(base.grow, loss, base.drag)


@dataclass(frozen=True)
class FB22Net:
    """Control experiment retaining only the net FB22 mass transfer."""

    def __call__(self, s, model, cooling):
        base = fb22(s, model, cooling)
        net = base.grow-base.loss
        return Exchange(jnp.maximum(net, 0.), jnp.maximum(-net, 0.), base.drag)


def stagnation_excess(mach_squared):
    """Stagnation pressure above ambient, in units of ambient pressure.

    Decelerate subsonic gas isentropically. Above Mach one, first cross
    a normal shock. expm1 keeps the small-slip limit accurate.
    """
    upstream = jnp.maximum(1., mach_squared)
    jump = (2.*GAMMA/(GAMMA+1.))*(upstream-1.)
    b = (GAMMA-1.)/2.
    post = (1.+b*upstream)/(GAMMA*upstream-b)
    post = jnp.where(mach_squared < 1., mach_squared, post)
    compression = GAMMA/(GAMMA-1.)*jnp.log1p(b*post)
    return jump+(1.+jump)*jnp.expm1(compression)


def tail_encounters(radius, width, length, count, volume):
    """Mean count within reach of a ray or cylinder in a Poisson cloud field."""
    if volume is None:
        raise ValueError("Supply shell volume to estimate cloud overlap")
    density = count/volume
    if radius.ndim == 1:
        radius, density = radius[None, :], density[None, :]
    # Sum n_j (width_i + R_j)^2 without making a stream-pair matrix.
    cover = ((density*radius**2).sum(0) + 2.*width*(density*radius).sum(0)
             + width**2*density.sum(0))
    return jnp.pi*length*cover


def share_wind(grow, inverse_time, mass, policy):
    """Steady rates of completed cooling across all paths in each shell."""
    # The last axis labels shells. Others label streams and cooling paths.
    mass = jnp.asarray(mass)
    if mass.ndim and mass.shape != grow.shape[-1:]:
        raise ValueError("Supply one hot mass per shell")
    axes = tuple(range(grow.ndim-1))
    grow = jnp.where(inverse_time == 0., 0., grow)
    clock = jnp.where(inverse_time > 0., inverse_time, 1.)
    if policy == "reserve":
        # Commit each parcel until it cools. Only free material can enter.
        waiting = (grow/clock).sum(axes)
    elif policy == "interrupt":
        # Compete each cooling rate with the frequency of new contacts.
        waiting = grow.sum(axes)/clock
    else:
        raise ValueError("Choose 'reserve' or 'interrupt' to share the wind")
    return grow*(mass/jnp.where(mass > 0., mass+waiting, 1.))


def _layer_fraction(grow, demand, paths):
    """Fit the radiating layers into each cloud stream and the shared wind."""
    needed = grow[..., None]*demand
    if paths > 1:
        needed = needed.sum(0)
    # Preserve the relative uptake of patches in each stream. Then fit
    # the remaining demand into the shared wind mass and open volume.
    cloud = 1./jnp.maximum(1., needed[..., 0])
    wind = cloud[..., None]*needed[..., 1:]
    if cloud.ndim > 1:
        wind = wind.sum(0)
    return cloud/jnp.maximum(1., wind.max(axis=-1))


@dataclass(frozen=True)
class CloudTail:
    """Pressure on the surviving head and entrainment along a radiative tail.

    Try f_cool=f_mix=1, f_turb=.1 and c_drag=.5. In a radiating wind
    set Medium(slip_heat=1.) to include shear heat in the cooling time.
    Requires a retained mass per stream. Optional ratios divide the
    donors among cooling paths. With postshock=True the hot donor
    passes through an unresolved shock. Use annuli > 1 to integrate
    oblique shocks on a spherical head and shock_pressure=True to cool
    before the mixture decompresses. With EntropyDrive and annuli > 1
    only the supersonic windward face sees the shock. See
    docs/windward-cloud.md. donor_ratio chooses which contrast
    sets the mass of cloud gas mixed with each gram of wind.
    See docs/cloud-mixtures.md.
    The supply option accounts for hot gas cooling in other parcels.
    With capsule=True a solid wake of head radius fits inside the
    volume of the material acquired since launch. See docs/cloud-growth.md.
    thin_front=p takes the cooling time from a radiating shear layer
    with diffusivity proportional to density**(-p). See docs/thin-front.md.
    """

    stretch: float = 1.
    cooling_fraction: float = 1.
    bow_shock: bool = False
    dispersal: float = 0.
    overlap: str = "none"
    thin_front: float | None = field(default=None, kw_only=True)
    postshock: bool = False
    ratios: MixingRatios = MixingRatios()
    annuli: int = 1
    shock_pressure: bool = False
    supply: str = field(default="unlimited", kw_only=True)
    donor_ratio: str = field(default="enthalpy", kw_only=True)
    capsule: bool = field(default=False, kw_only=True)
    retained_mass = True
    cooling_path = True

    def __post_init__(self):
        if not isfinite(self.stretch) or self.stretch < 0.:
            raise ValueError("stretch must be nonnegative and finite")
        if not 0. < self.cooling_fraction <= 1.:
            raise ValueError("cooling_fraction must be in (0, 1]")
        if self.thin_front is not None:
            if isinstance(self.thin_front, bool) or not 0. <= self.thin_front <= 2.:
                raise ValueError("thin_front requires a density exponent in [0, 2]")
            if self.cooling_fraction != 1.:
                raise ValueError("A thin front uses the whole energy drop")
            if self.supply != "unlimited":
                raise ValueError("Sharing the wind supply requires a parcel residence time")
        if not isinstance(self.bow_shock, bool):
            raise ValueError("bow_shock must be True or False")
        if not isfinite(self.dispersal) or self.dispersal < 0.:
            raise ValueError("dispersal must be nonnegative and finite")
        if self.overlap not in ("none", "ray", "head", "chord"):
            raise ValueError("Choose 'none', 'ray', 'head' or 'chord' for cloud overlap")
        if not isinstance(self.postshock, bool):
            raise ValueError("postshock must be True or False")
        if self.donor_ratio not in ("enthalpy", "density", "surface_density"):
            raise ValueError("Choose 'enthalpy', 'density' or 'surface_density' for donor_ratio")
        if isinstance(self.ratios, dict):  # A serialized law
            object.__setattr__(self, "ratios", MixingRatios(**self.ratios))
        if (not isinstance(self.ratios, MixingRatios)
                or min(self.ratios.hot + self.ratios.cold) <= 0.):
            raise ValueError("CloudTail needs positive fractions of both donors in each mixture")
        if type(self.annuli) is not int or self.annuli < 1:
            raise ValueError("annuli must be a positive integer")
        if not isinstance(self.shock_pressure, bool):
            raise ValueError("shock_pressure must be True or False")
        if (self.annuli > 1 or self.shock_pressure) and not self.postshock:
            raise ValueError("Annuli and shock pressure require postshock=True")
        if self.annuli > 1 and len(self.ratios.hot) > 1:
            raise ValueError("Choose annuli or a distribution of mass ratios")
        if self.supply not in ("unlimited", "reserve", "interrupt"):
            raise ValueError("Choose 'unlimited', 'reserve' or 'interrupt' for capture supply")
        if not isinstance(self.capsule, bool):
            raise ValueError("capsule must be True or False")

    @property
    def n_paths(self):
        return max(len(self.ratios.hot), self.annuli)

    def active_shape(self, retained, shape):
        """One plus the length available for capture in equivalent diameters."""
        if not self.capsule:
            return shape
        # At the mean cloud density, the acquired material can fill
        # pi R_head² L <= (1-z) 4 pi R³/3. Obstruction acts afterward.
        z = jnp.asarray(retained)
        head2 = jnp.cbrt(z)**2
        length = (2./3.)*(1.-z)/jnp.where(z > 0., head2, 1.)
        return jnp.where(z > 0., jnp.minimum(shape, 1.+length), 1.)

    @staticmethod
    def mixing_area(retained, shape, mach2=None):
        """Area in spherical units for an active shape, optionally sheltered."""
        head = jnp.cbrt(retained)
        tail = shape-1.
        if mach2 is not None:
            # Use the normal shock speed ratio as the exposed tail fraction.
            tail *= .25 + .75/jnp.maximum(1., mach2)
        return head*(head+tail)

    def capture_area(self, retained, shape, mach2, radius, count, volume):
        """Accessible area in spherical units, shared by rates and profiles."""
        shape = self.active_shape(retained, shape)
        if self.overlap != "none":
            L = 2.*radius*(shape-1.)
            width = radius*jnp.cbrt(retained) if self.overlap == "head" else 0.
            tau = tail_encounters(radius, width, L, count, volume)
            if self.overlap == "chord":
                # For disjoint spheres the mean open gap is the open
                # length divided by the number of intercepted spheres.
                filling = (4.*jnp.pi/3.)*count*radius**3/volume
                if filling.ndim > 1:
                    filling = filling.sum(0)
                tau = tau/jnp.where(filling < 1., 1.-filling, 1.)
                tau = jnp.where(filling < 1., tau, jnp.inf)
            # Expected unobstructed length divided by L, including L = 0.
            share = -jnp.expm1(-tau)/jnp.where(tau > 0., tau, 1.)
            shape = 1.+(shape-1.)*jnp.where(tau > 0., share, 1.)
        return self.mixing_area(retained, shape, mach2 if self.bow_shock else None)

    def stretch_rate(self, s, grow, loss):
        """Rate of increase in tail length, in units of two cloud radii."""
        z = s.retained
        factor = (1.-z)/jnp.maximum(z, 1.-z)
        return .5*self.stretch*factor*jnp.abs(s.slip)/s.radius

    def shape_decay(self, s):
        """Lose coherent tail area when lateral motions cross a head radius."""
        if not self.dispersal:
            return 0.
        if s.cold_sigma is None:
            raise ValueError("CloudTail dispersal requires internal cloud turbulence")
        head = jnp.cbrt(s.retained)
        spread = 2.*(s.shape-1.)*s.cold_sigma
        q = head*jnp.abs(s.slip)/jnp.where(spread > 0., spread, 1.)
        # Rayleigh probability for two independent transverse velocities.
        chance = jnp.exp(-.5*q*q)
        rate = self.dispersal*s.cold_sigma/(s.radius*jnp.where(head > 0., head, 1.))
        return jnp.where((spread > 0.) & (head > 0.), chance*rate, 0.)

    def contributions(self, s, cool):
        """Capture speed and escape probability, weighted by each donor."""
        # v * min(Da^1/2, Da^1/4), Da = R_head / (v t_cool).
        core = s.radius*jnp.cbrt(s.retained)
        v = s.radius*s.inv_mix
        slow = jnp.sqrt(v*core*cool)
        cs2 = GAMMA*s.pressure/s.rho
        speed = jnp.minimum(jnp.sqrt(cs2), jnp.minimum(slow, jnp.sqrt(v*slow)))
        if getattr(s, "capture_limit", None) is not None:
            scale = jnp.where(s.f_cool > 0., s.f_cool, 1.)
            speed = jnp.minimum(speed, s.capture_limit/scale)
        wind = jnp.maximum(jnp.abs(s.slip), v)
        norm = wind+s.chi*core*cool
        escaped = wind/jnp.where(norm > 0., norm, 1.)
        if self.n_paths > 1:
            hot, cold = cloud_ratios.weights(s, self)
            speed, escaped = hot*speed, cold*escaped
        if getattr(s, "layer_demand", None) is not None:
            if self.supply != "unlimited":
                raise ValueError("Layer inventories exclude the parcel supply models")
            grow = self._growth(s, speed, cool, s.f_cool)
            speed *= _layer_fraction(jnp.where(s.active, grow, 0.), s.layer_demand, self.n_paths)
        return speed, escaped

    def shares(self, s):
        """Fraction of total capture attributable to each cooling path."""
        if s.inv_capture is None:
            raise ValueError("Supply inv_capture to compute the share of each path")
        weight, _ = self.contributions(s, s.inv_capture)
        if self.supply != "unlimited":
            weight = self._growth(s, weight, s.inv_capture, s.f_cool)
        total = weight if self.n_paths == 1 else weight.sum(0)
        return weight/jnp.where(total > 0., total, 1.)

    def exposed(self, s):
        """Exposed area in units of the area of the equivalent spheres."""
        mach2 = s.slip**2/(GAMMA*s.pressure/s.rho)
        count = jnp.where(s.present, s.N, 0.)
        return self.capture_area(s.retained, s.shape, mach2, s.radius, count, s.volume)

    def _growth(self, s, speed, cool, f_cool):
        """Use the same rates for transfer, radiation and grain processing."""
        scale = 3.*s.M/(s.chi*s.radius)
        grow = f_cool*scale*self.exposed(s)*speed
        if self.supply == "unlimited":
            return grow
        mass = s.hot_mass
        if mass is None:
            if s.volume is None:
                raise ValueError("Supply hot_mass or volume to share the wind")
            mass = s.rho*s.volume
        return share_wind(jnp.where(s.active, grow, 0.), cool, mass, self.supply)

    def __call__(self, s, model, cooling):
        cool = s.inv_capture
        if cool is None and self.thin_front is not None:
            _, b, pressure = cloud_ratios.blends(s, model)
            thermal = s.pressure/s.rho + .5*(1.-b*b)*s.slip**2*(GAMMA-1.)/GAMMA
            cool = cooling_front.rate(s.temperature, thermal, b*s.slip, pressure,
                                      cooling, self.thin_front)
        if cool is None:
            # The blended parcel keeps bulk speed b*x*slip in the cloud frame.
            x, b, pressure = cloud_ratios.blends(s, model)
            peak = s.temperature*(1.+x*(s.temperature_ratio-1.))
            peak += .5*(GAMMA-1.)/GAMMA*x*(1.-b*b*x)*s.slip**2
            stop = s.temperature+(1.-self.cooling_fraction)*(peak-s.temperature)
            travel = isobaric_time(stop, peak, pressure, cooling)
            cool = 1./jnp.where(travel > 0., travel, jnp.inf)

        speed, escaped = self.contributions(s, cool)
        windward = self.annuli > 1 and getattr(s, "shock_variance", None) is not None
        if windward and self.bow_shock:
            # Only wind captured through the projected supersonic cap
            # pays part of the pressure impulse on the head.
            incident = speed[1:].sum(0)
        if self.n_paths > 1:
            escaped = escaped.sum(0)
            if self.supply == "unlimited":
                speed = speed.sum(0)
        grow = self._growth(s, speed, cool, model.f_cool)
        if self.n_paths > 1 and self.supply != "unlimited":
            grow = grow.sum(0)

        # N * 4 pi R^2 * rho. Only the surviving head intercepts pressure.
        head = jnp.cbrt(s.retained)
        cs2 = GAMMA*s.pressure/s.rho
        v = s.radius*s.inv_mix
        scale = 3.*s.M/(s.chi*s.radius)
        mach2 = s.slip**2/cs2
        loss = model.f_mix*scale*head**2*jnp.sqrt(s.chi)*v*escaped
        pressure = stagnation_excess(mach2)
        force = model.c_drag*.25*scale*head**2*pressure*(cs2/GAMMA)
        if self.bow_shock:
            # Capture brings the full incident momentum. Discount at most
            # that impulse from pressure above one ambient pressure on A.
            ambient = .25*scale*head**2*(cs2/GAMMA)
            direct = model.f_cool*scale*self.exposed(s)*incident if windward else grow
            force = jnp.maximum(force-direct*jnp.abs(s.slip), jnp.minimum(force, ambient))
        return Exchange(grow, loss, jnp.sign(s.slip)*force)


@dataclass(frozen=True)
class StirredTail(CloudTail):
    """Estimate inward flux and tail growth from the motions of paired donors.

    Set f_turb=.25 and Wake(entrainment=.25) for isotropic incidence.
    The cloud's internal dispersion enters even at zero slip. Set
    dispersion=False to keep the centroid growth law of CloudTail.
    See docs/inward-mixing.md for the assumptions and comparison tests.
    """

    dispersion: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.dispersion, bool):
            raise ValueError("dispersion must be True or False")

    def supply_rate(self, s, model):
        """Inward speed over radius, excluding motion of the center of mass."""
        # inv_mix already combines shear with hot eddies on the cloud scale.
        rate = s.inv_mix
        if s.cold_sigma is not None:
            cold = jnp.sqrt(3.)*s.cold_sigma  # one component to 3D rms
            rate = jnp.hypot(rate, model.f_turb*cold/s.radius)
        ratio = jnp.sqrt(s.chi)
        return rate*jnp.sqrt(ratio)/(1.+ratio)

    def stretch_rate(self, s, grow, loss):
        """Local estimate of the axial spread from independent capture events."""
        if not self.dispersion:
            return super().stretch_rate(s, grow, loss)
        # Use the thermal donor ratio to estimate the average hot admixture.
        # A vanished head has no coherent tail to stretch.
        x = 1./(1.+jnp.sqrt(s.temperature_ratio))
        depth = -jnp.log(jnp.where(s.retained == 0., 1., s.retained))
        width = jnp.sqrt(jnp.expm1(jnp.minimum(x*depth, 1.)))
        factor = jnp.minimum(1., 1.5*width)
        return .5*self.stretch*factor*jnp.abs(s.slip)/s.radius


LAWS = {"dutta25": Dutta25, "ng24-loss": NG24Loss, "fb22-net": FB22Net,
        "turbulent-interface": TurbulentInterface, "mixing-parcel": MixingParcel,
        "cloud-tail": CloudTail, "stirred-tail": StirredTail}
