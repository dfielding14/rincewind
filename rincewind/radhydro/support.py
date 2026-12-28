"""Check cloud pressure and growth rates and resolve individual cooling layers."""

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .. import clouds, cloud_ratios, layer_depth, shear
from ..cooling_bounds import cooling_times
from ..cloud_laws import tail_encounters
from ..physics import GAMMA
from . import capture, entropy_drive, events, interface, line_cooling, matter, response
from .gravity import G, binding as _binding


@partial(jax.jit, static_argnames="opt")
def _rates(p, opt, g, state):
    cfg, extra = opt.medium, state.medium
    material = jnp.column_stack((state.ions, extra.grains))
    record = matter.distribute(material, jnp.zeros(len(state.U)), cfg.layers)
    hot = jnp.column_stack((state.U, record))
    cooling = p.medium.collisions
    fields = partial(interface.cooling_times, p, opt)
    local, _ = events.conditions(g, hot, extra, cfg, cooling, fields)
    moments = {key: getattr(extra, key) for key in clouds._moments(cfg.clouds)}
    s = local(extra.cold, extra.cloud_K, extra.cloud_V, moments, state.time)
    return s, clouds._rates(s, cfg.clouds, cooling)


def cloud_rates(wind, state):
    """Instantaneous local conditions and gross exchange rates in cgs units.

    Return clouds.Local and clouds.Rates before timestep donor limits,
    collisions and remnant destruction. Rates have axes (stream, radial cell). The
    inverse cooling times in Local.inv_capture, limits in capture_limit
    and turbulent shares in layer_drive can have a leading path axis.
    With EntropyDrive(inventory=True), multiply layer_demand by the rate
    on each path for upper bounds on the fractions of available cloud
    mass, wind mass and open volume, in that order on the last axis.
    For amounts transferred over time use wind.transfers(state).
    """
    cfg = wind.options.medium
    if cfg is None or cfg.clouds is None or cfg.stripped is not None:
        raise ValueError("Supply a cloudy wind without detached streams")
    return _rates(wind.inputs, wind.options, wind.grid(state), state)


def _donors(cfg, s, stream, cell, path):
    """Select one encounter before allocating its temperature axis."""
    blends = cloud_ratios.blends(s, cfg.clouds)
    at = (stream, cell)
    index = at if blends.hot.ndim == 2 else (path, *at)
    blend = jax.tree.map(lambda x: x[index], blends)
    s = s._replace(pressure=s.pressure[cell], rho=s.rho[cell],
                   present=s.present[at], active=s.active[at],
                   slip=s.slip[at], temperature=s.temperature[at], sigma=s.sigma[at],
                   passive_hot=s.passive_hot[cell], passive_cold=s.passive_cold[at])
    if cfg.layer_support:
        face = s.face_variance[at]
        sigma = s.cold_sigma[at] if cfg.shear_drive is None else jnp.sqrt(face)
        s = s._replace(confining=s.confining[cell], cold_pressure=s.cold_pressure[at],
                       face_variance=face, cold_sigma=sigma)
    return s, blend


@partial(jax.jit, static_argnames="opt")
def _cooling_curve(p, opt, s, stream, cell, path):
    """Extract the actual captured donors and their equilibrium loss curve."""
    cfg = opt.medium
    s, blend = _donors(cfg, s, stream, cell, path)
    if cfg.layer_support:
        # Compare to an isobaric parcel without the front's extra support.
        opt = replace(opt, medium=replace(cfg, layer_support=0., shear_drive=None))
    _, ok, total, last, E, rate, _, _, abundance = capture._mixture(p, opt, s, blend)
    upper = rate
    if cfg.capture_lines:
        upper = capture._mixture(p, opt, s, blend, ceiling=True)[5]
    theta = capture.thermal(p.medium.capture, opt.mode, E, abundance)
    f, b, pressure = blend
    stored = .5*cfg.slip_heat*f*(1.-f)*(b*s.slip)**2+f*capture.eddy_heat(cfg, s)
    goal = capture.goal(cfg.clouds.law, total, last)
    return ok, total-stored, total, goal, theta, E, pressure*rate, pressure*upper


def _conditions(wind, state, cell, stream, path, *, driven=False):
    opt, p = wind.options, wind.inputs
    cfg = opt.medium
    if cfg is None or p.medium.capture is None or (p.curve is not None and not driven):
        raise ValueError("Use a per-ion equilibrium capture path")
    s, rate = cloud_rates(wind, state)
    n = getattr(cfg.clouds.law, "n_paths", 1)
    if not (0 <= stream < s.M.shape[0] and 0 <= cell < s.M.shape[1] and 0 <= path < n):
        raise IndexError("Cloud stream, cell or path is out of range")
    args = p, opt, s, stream, cell, path
    return (args, rate) if driven else args


def capture_times(wind, state, cell, *, stream=0, path=0):
    """Cooling times [s] and optimal shear plateau [erg/g] for one mixture.

    Vary when shear and incoming eddies dissipate while holding pressure
    and composition fixed. Use per-ion equilibrium capture tables, even
    if ions evolve in the resolved gas. See docs/cooling-bounds.md.
    """
    cfg = wind.options.medium
    if cfg is not None and cfg.capture_nei:
        raise ValueError("Use a per-ion equilibrium capture path")
    args = _conditions(wind, state, cell, stream, path)
    curve = jax.device_get(_cooling_curve(*args))
    ok, mixed, total, goal, theta, E, rate, upper = curve
    if not ok:
        raise ValueError("Select an active cloud inside the temperature table")
    if goal >= total:
        raise ValueError("No downward equilibrium cooling path to this cloud")
    params = dict(mixed=mixed, total=total, goal=goal, theta=theta)
    times = cooling_times(E, rate, **params)
    if cfg.capture_lines and mixed < total:
        # Collisional quenching weakens when motions support the gas.
        limit = cooling_times(E, upper, **params)
        times = times._replace(isotropic=limit.isotropic)
    return times


@partial(jax.jit, static_argnames=("opt", "driven"))
def _shear_curve(p, opt, s, stream, cell, path, composition, *, driven=False):
    cfg = opt.medium
    if cfg.shear_drive is not None:
        opt = replace(opt, medium=replace(cfg, shear_drive=None))
    s, blend = _donors(cfg, s, stream, cell, path)
    fixed = blend if composition is None else blend._replace(hot=composition)
    _, ok, _, cold, h, _, electrons, loss, z = capture._mixture(p, opt, s, fixed)
    grid = p.medium.capture
    theta = capture.thermal(grid, opt.mode, h, z)
    density = blend.pressure / capture.front_theta(cfg, s, blend, theta)
    hot, slip = capture.incident(p, opt, s, blend)
    curve = ok, cold, hot, slip, h, density, loss * density**2, grid.logT
    if driven:
        variance, ratio = capture.background(cfg, s, blend)
        return curve, variance, blend.pressure*ratio, electrons, z
    return curve


def _layer_inputs(wind, state, cell, stream, path, composition, exponent, to_cloud):
    if composition is not None and not 0. <= composition <= 1.:
        raise ValueError("The wind contribution to the composition must lie in [0, 1]")
    args = _conditions(wind, state, cell, stream, path)
    model = wind.options.medium
    if model.shear_drive is not None:
        raise ValueError("Use driven_layer for an interface with shear-generated pressure")
    if model.molecular is not None:
        raise ValueError("The equilibrium shear layer requires atomic donors")
    ok, cold, hot, slip, h, rho, power, logT = jax.device_get(_shear_curve(*args, composition))
    if not ok:
        raise ValueError("Select an active cloud inside the temperature table")
    thin = getattr(model.clouds.law, "thin_front", None)
    if exponent is None:
        exponent = 1. if thin is None else thin
    if to_cloud is None:
        to_cloud = 0. if thin is None else model.skin_heat
    gas = dict(cold=float(cold), hot=float(hot), slip=float(slip),
               exponent=exponent, to_cloud=to_cloud)
    return h, rho, power, logT, gas


def shear_limits(wind, state, cell, *, stream=0, path=0, composition=0.,
                 exponent=None, to_cloud=None):
    """Lower bounds on time, volume and mass per unit uptake in cgs units.

    Use the same composition, exponent and surface heat as shear_layers.
    See docs/layer-limits.md.
    """
    h, rho, power, _, gas = _layer_inputs(wind, state, cell, stream, path, composition,
                                          exponent, to_cloud)
    return shear.limits(h, rho, power, **gas)


def shear_layers(wind, state, cell, *, stream=0, path=0, composition=0.,
                 exponent=None, to_cloud=None, refine=0, stability=False):
    """Steady CIE profiles [cgs] at the pressure of one cloud encounter.

    Hold elemental abundances fixed at a blend of the cloud (composition=0)
    and wind (1). Use the incident wind energy, full slip heating and the
    cloud temperature. Use None for the composition of the chosen path.
    Set to_cloud to the fraction of incident power that heats the cloud
    without first being radiated. By default use the thin front's exponent
    and skin_heat, or 1 and 0 for a parcel. Ignore external radiation
    and eddy heating. Set refine > 0 before tracking rapid reactions.
    With stability=True, test for growing modes at fixed uptake.
    These diagnostics leave the wind unchanged. See docs/shear-layers.md.
    """
    h, rho, power, logT, gas = _layer_inputs(wind, state, cell, stream, path, composition,
                                             exponent, to_cloud)
    profiles = shear.layers(h, rho, power, refine=refine, stability=stability, **gas)
    return tuple(replace(s, temperature=10.**np.interp(s.enthalpy, h, logT)) for s in profiles)


def _blend(local, model, path):
    v = cloud_ratios.blends(local, model.clouds)
    return jax.tree.map(lambda x: x[path], v) if model.clouds.law.n_paths > 1 else v


def _driven(wind, state, cell, stream, path=0):
    """Read the wind's offer to one supported surface and its loss table."""
    model = wind.options.medium
    if model is None or model.shear_drive is None:
        raise ValueError("Choose a wind with ShearDrive or EntropyDrive")
    args, rate = _conditions(wind, state, cell, stream, path, driven=True)
    local = args[2]
    point = stream, cell
    if rate.grow[point] <= 0.:
        raise ValueError("Select a cloud with positive uptake")
    data = jax.device_get(_shear_curve(*args, None, driven=True))
    if not data[0][0]:
        raise ValueError("Select an active cloud inside the temperature table")
    # Use the same area as the mass source, without evaluating radiation
    # and all the other phase diagnostics again for each surface.
    spheres = 4.*np.pi*local.radius[point]**2*local.N[point]
    law = model.clouds.law
    area = spheres*law.exposed(local)[point]
    uptake = float(rate.grow[point])
    if law.n_paths > 1:
        area *= cloud_ratios.weights(local, law)[0][path][point]
        uptake *= float(law.shares(local)[path][point])
        if uptake <= 0. or area <= 0.:
            raise ValueError("Select a path with positive uptake")
        local = local._replace(inv_capture=local.inv_capture[path],
                               capture_limit=local.capture_limit[path],
                               layer_drive=local.layer_drive[path])
    flux = float(uptake/area)
    marker = float(_blend(local, model, path).hot[point])
    return local, uptake, flux, marker, data


def _inventory(state, local, point, uptake, flux, volume, resident, captured, time):
    cell = point[1]
    head = float(local.radius[point]*jnp.cbrt(local.retained[point]))
    return dict(
        time_ratio=time*float(local.inv_capture[point]),
        width_over_radius=flux*volume/head,
        cloud_fraction=uptake*resident/float(local.M[point]),
        diffuse_fraction=uptake*captured/float(state.U[cell, 0]),
        volume_fraction=uptake*volume/float(local.volume[cell]),
        fill_time=captured)


def _storage(wind, state, point, energy):
    """Compare the energy in a layer to the entire resolved cloud stream."""
    model = wind.options.medium
    material = np.asarray(state.medium.cold[point])[5:]
    layers = matter.layers(material, model.layers)
    # Thermal and turbulent enthalpy, including pressure work.
    available = layers[:, -1].sum()
    if wind.options.mode == "nei":
        binding = np.asarray(wind.inputs.plasma.binding)
        available += layers[:, :len(binding)].sum(0) @ binding
    return dict(stored_energy=energy, cloud_energy_fraction=energy/available)


def _local_loss(wind, curve, electrons, z):
    lines = wind.inputs.medium.capture.lines
    if lines is not None:
        _, _, _, _, h, rho, power, _ = curve
        return line_cooling.variable_density(lines, h, rho, power, electrons, z)


def _supported(wind, local, point, data, refine=0, path=0):
    """Solve the supported isobar independently of the wind's estimate."""
    from .. import layer_entropy

    curve, background, pressure, electrons, z = data
    _, cold, hot, _, h, rho, power, logT = curve
    theta = pressure/rho-background
    cooling = _local_loss(wind, curve, electrons, z)
    if cooling is None:
        def cooling(energy, density):
            return density**2*np.interp(energy, h, power/rho**2)

    model = wind.options.medium
    blend = _blend(local, model, path)
    edge = entropy_drive.edges(model, local, blend)
    P, low, high = (float(x[point]) for x in edge)
    return layer_entropy.table(h, theta, cooling, cold=cold, hot=hot, logT=logT,
                               pressure=P, cold_variance=low, hot_variance=high, refine=refine)


def forming_layer(wind, state, cell, ages, *, fraction, stream=0, path=0, cells=256,
                  time=None, step=.01, supply=None, entry=1.):
    """Expose a fraction of one cloud to fresh wind. Ages in seconds.

    Return snapshots with physical mass, light and rates delivered to
    the cloud. By default the supply and diffusivity follow ShearDrive.
    Override its time with a steady profile's layer.time and use
    supply(t) as a multiplier of the incident rate. Conditions and
    equilibrium cooling stay fixed. Set entry=0 to deposit the energy
    from braking at the wind edge elsewhere. The wind is unchanged.
    See docs/forming-layer.md.
    """
    from .. import _formation, shear_pressure

    if not 0. < fraction <= 1.:
        raise ValueError("Choose a fraction of cloud mass in (0, 1]")
    local, uptake, flux, marker, data = _driven(wind, state, cell, stream, path)
    curve, variance, pressure, electrons, z = data
    _, cold, hot, slip, h, rho, power, logT = curve
    point = stream, cell
    if time is None:
        time = 1./float(local.inv_capture[point])

    if isinstance(wind.options.medium.shear_drive, entropy_drive.EntropyDrive):
        isobar = _supported(wind, local, point, data, path=path)
        available = isobar.hot+.5*slip**2
        maximum = isobar.enthalpy[-1]
        density = isobar.state(isobar.hot).density
        properties = isobar.properties(available)
    else:
        cooling = _local_loss(wind, curve, electrons, z)
        available = hot-cold+.5*slip**2
        maximum = h[-1]-cold
        density = np.interp(hot, h, rho)
        table = shear_pressure._state(h, rho, power, cold, available, pressure, variance, cooling)
        strength = float(local.layer_drive[point])

        def properties(y, e):
            gas, r, stress, loss = table(y, e, strength)
            return 10.**np.interp(gas, h, logT), r, stress, loss

    k = .5*slip**2/available
    if k > .5 and .25*available/k > maximum:
        raise ValueError("Extend the table to include maximum shear heating")

    return tuple(_formation.evolve(
        ages, properties, rate=uptake, flux=flux, mass=fraction*float(local.M[point]),
        energy=available, slip=slip, hot_density=density, time=time,
        marker=marker, cells=cells, step=step, supply=supply, entry=entry))


def driven_limits(wind, state, cell, *, stream=0, path=0, strength=None, pivot=.01, refine=1):
    """Lower bounds on material, energy and depth in driven_layer.

    No steady profile needs to be computed. Use the wind's pressure law
    or allow its strength to vary with depth within 'strength=(lo, hi)'.
    'pivot' selects a test enthalpy in units of incident energy.
    See docs/shear-drive.md for assumptions and numerical checks.
    """
    from .._driven_limits import budgets

    local, uptake, flux, marker, data = _driven(wind, state, cell, stream, path)
    model, point = wind.options.medium, (stream, cell)
    curve, _, pressure, electrons, z = data
    _, cold, hot, slip, h, rho, power, _ = curve
    if isinstance(model.shear_drive, entropy_drive.EntropyDrive):
        if strength is not None or pivot != .01:
            raise ValueError("Only ShearDrive uses strength and pivot")
        isobar = _supported(wind, local, point, data, refine, path=path)
        b = shear.limits(isobar.enthalpy, isobar.density, isobar.loss, cold=0., hot=isobar.hot,
                         slip=slip, to_cloud=model.skin_heat)
        # Correct a linear density chord to bound the curved isobar.
        # Density decreases, so it is never below the right endpoint.
        ratio = np.min(isobar.density[1:]/isobar.density[:-1])
        resident = ratio*(1.-marker)*b.cloud_time
        captured = ratio*(b.wind_time+marker*b.cloud_time)
        checks = _inventory(state, local, point, uptake, flux, b.volume, resident, captured, b.time)
        return checks | _storage(wind, state, point, uptake*isobar.pressure*b.volume/(GAMMA-1.))
    lines = wind.inputs.medium.capture.lines
    light, quench = line_cooling.quenching_bound(lines, rho, power, electrons, z)
    g = float(local.layer_drive[point])
    volume, resident, captured = budgets(
        h, rho, light, quench, cold=cold, hot=hot, slip=slip, pressure=pressure,
        strength=(g, g) if strength is None else strength, marker=marker, beta=model.skin_heat,
        pivot=pivot, refine=refine)
    time = 2.*volume*np.interp(hot, h, rho)
    checks = _inventory(state, local, point, uptake, flux, volume, resident, captured, time)
    return checks | _storage(wind, state, point, uptake*pressure*volume/(GAMMA-1.))


def _entropy_profile(path, slip, flux, beta, branch, refine):
    from .. import shear_pressure

    layers = path.layers(slip, to_cloud=beta, refine=refine)
    if not 0 <= branch < len(layers):
        raise ValueError("No such steady layer on the supported isobar")
    layer = layers[branch]
    q = path.state(layer.enthalpy)
    w = 1.-layer.fraction
    dy = np.divide(layer.volume*layer.hot_density/layer.time, w,
                   out=np.zeros_like(w), where=w > 0.)
    light = np.interp(layer.enthalpy, path.enthalpy, path.loss)
    dissipation = w*((1.-path.share)*slip**2 + path.share*layer.time*light/layer.hot_density)
    cold = path.gas_enthalpy[0]
    layer = replace(layer, enthalpy=cold+layer.enthalpy, maximum=cold+layer.maximum)
    return shear_pressure._profile(layer, q.gas_enthalpy, q.density, q.variance,
                                   dissipation, dy, slip, flux)


def driven_layer(wind, state, cell, *, stream=0, path=0, branch=0, tol=1.e-5, refine=1):
    """Resolve a steady ShearDrive or EntropyDrive layer [cgs].

    Hold the incident abundance blend fixed. Reevaluate line quenching
    at the local density throughout the layer. Return a Profile so
    the caller can check dissipation, stress, material and depth. The
    diagnostic leaves the state unchanged. With EntropyDrive, refine
    subdivides every enthalpy bin and tol is unused. For an oblique
    shock, path=0 gives the unshocked area and path>0 selects one
    shocked annulus. See docs/windward-cloud.md.
    """
    from .. import shear_pressure

    local, uptake, flux, marker, data = _driven(wind, state, cell, stream, path)
    model, point = wind.options.medium, (stream, cell)
    curve, variance, pressure, electrons, z = data
    _, cold, hot, slip, h, rho, power, logT = curve
    strength = float(local.layer_drive[point])
    entropy = isinstance(model.shear_drive, entropy_drive.EntropyDrive)
    if entropy:
        isobar = _supported(wind, local, point, data, refine, path=path)
        profile = _entropy_profile(isobar, slip, flux, model.skin_heat, branch, refine)
        layer = profile.layer
        variance = isobar.variance[0]
        strength = isobar.share
    else:
        cooling = _local_loss(wind, curve, electrons, z)

        profile = shear_pressure.layer(
            h, rho, power, cold=cold, hot=hot, slip=slip, pressure=pressure,
            variance=variance, mass_flux=flux,
            strength=strength, to_cloud=model.skin_heat,
            cooling=cooling, branch=branch, tol=tol, refine=refine)
        T = 10.**np.interp(profile.gas_enthalpy, h, logT)
        layer = replace(profile.layer, temperature=T)
    wind_fraction = marker+(1.-marker)*layer.fraction
    captured = layer.mass @ wind_fraction
    resident = layer.mass @ (1.-wind_fraction)
    # If stirring alone carries the imposed heat, bound the fluctuations
    # of gas enthalpy at the cloud by the normal velocity dispersion.
    gas_heat = model.skin_heat*(1.-strength)*layer.available
    surface_rms = flux*gas_heat/(profile.density[0]*np.sqrt(variance)*cold)
    checks = _inventory(state, local, point, uptake, flux, layer.volume.sum(),
                        resident, captured, layer.time)
    # Thermal, random and binding energy. Even in a frame moving
    # with the mean of this surface, the shear costs kinetic energy.
    P = isobar.pressure if entropy else pressure
    specific = profile.gas_enthalpy+capture.CP*profile.variance-P/profile.density
    center = np.average(layer.fraction, weights=layer.mass)
    specific += .5*(slip*(layer.fraction-center))**2
    checks.update(_storage(wind, state, point, uptake*(layer.mass @ specific)))
    checks.update(
        marker=marker,
        correlation=np.max(profile.covariance/profile.variance),
        surface_rms=surface_rms, dissipation_min=np.min(profile.dissipation)/layer.available,
        power_deficit=profile.dy @ np.maximum(-profile.dissipation, 0.)/layer.available)
    if entropy:
        ram = flux**2*np.abs(1./profile.density - 1./layer.hot_density)/isobar.pressure
        blend = _blend(local, model, path)
        u = float(local.slip[point])
        theta = float(local.pressure[cell]/local.rho[cell])+.5*(u*u-slip**2)/capture.CP
        raw = capture.CP*(theta-float(local.temperature[point])) + .5*slip**2 + isobar.imported
        capacity = layer_depth.capacity(isobar.enthalpy, isobar.loss, 0., isobar.hot, slip, model.skin_heat)
        head = float(local.radius[point]*jnp.cbrt(local.retained[point]))
        depth = flux/(head*capacity) if capacity > 0. else np.inf
        face = float(local.cold_pressure[point]*jnp.sqrt(local.face_variance[point]))
        checks.update(share=strength, imported=isobar.imported, ram=ram.max(),
                      depth_bound=depth,
                      face_rms=flux*model.skin_heat*(1.-strength)*raw/(capture.CP*face),
                      share_error=float(local.layer_drive[point])-strength,
                      hot_density_ratio=layer.hot_density*theta/float(blend.pressure[point]),
                      cold_density_ratio=isobar.density[0]*float(local.temperature[point]/
                                                               local.cold_pressure[point]),
                      energy_ratio=layer.available/raw if raw > 0. else np.nan)
    return replace(profile, layer=layer, checks=checks)


def cloud_checks(wind, state, *, previous=None, net_heat=None):
    """Gravity and pressure-balance checks, indexed by [stream, radial cell].

    virial_ratio = 3 P V / |W|, for one cloud. Both thermal and
    internal turbulent pressure support the gas. The ratio omits the
    confining surface term. With internal turbulence, thermal_virial_ratio
    excludes that support and decay_time estimates K divided by its current
    heating rate. Times are in seconds. Motions are surface speed / mean sound speed.

    A single state assumes a steady flow. Supply a previous state to
    include temporal change. inferred_motion uses the measured change in
    radius, which can also reflect changes in mean cloud mass or mixing
    of dissimilar clouds. Optional net_heat [stream, cell] is the
    net rate of heat input in erg/s after recoil and atomic binding costs.
    This estimate assumes constant individual cloud masses and numbers.
    Empty cells and points outside the earlier radial grid return NaN.
    """
    gas = wind.profile(state)
    fields = wind.phases(state)
    gamma = GAMMA
    r, P = gas["radius"], gas["total_pressure"]
    R = fields["cloud_radius"]
    streams, cells = R.shape
    if streams == 0:
        raise ValueError("The acoustic check requires pressure-confined clouds")

    def layers(name):
        return fields[name][:, 1:].reshape(cells, streams, -1).swapaxes(0, 1)

    rho = layers("density")
    mass = layers("mass")
    volumes = np.divide(mass, rho, out=np.zeros_like(mass), where=rho > 0.)
    total = volumes.sum(-1)
    total = np.where(total > 0., total, np.nan)
    radii = R[..., None]*np.cbrt(volumes.cumsum(-1)/total[..., None])
    local = P[None, :, None]
    if "cloud_pressure" in fields:
        local = fields["cloud_pressure"].reshape(cells, streams, -1).swapaxes(0, 1)
        local = np.where(local > 0., local, np.nan)
    inv_sound = np.sqrt(rho/(gamma*local))
    crossing = (np.diff(radii, axis=-1, prepend=0.)*inv_sound).sum(-1)
    u = layers("velocity")[..., 0]
    slope = u*np.gradient(np.log(P), r)
    size = np.log(np.where(R > 0., R, np.nan))
    motion = u*np.gradient(size, r, axis=-1)
    if previous is not None:
        dt = float(state.time-previous.time)
        if dt <= 0.:
            raise ValueError("Supply an earlier snapshot")
        before = wind.profile(previous)
        p0 = np.interp(r, before["radius"], np.log(before["total_pressure"]),
                       left=np.nan, right=np.nan)
        slope += (np.log(P)-p0)/dt
        old = wind.phases(previous)["cloud_radius"]
        for k, row in enumerate(np.log(np.where(old > 0., old, np.nan))):
            x0 = np.interp(r, before["radius"], row, left=np.nan, right=np.nan)
            motion[k] += (size[k]-x0)/dt
    adiabatic = -crossing*slope/(3.*gamma)
    volume = (4.*np.pi/3.)*R**3
    binding = _binding(mass*(volume/total)[..., None], radii)
    ratio = 3.*P*volume/binding
    supported = P*total
    if "cloud_pressure" in fields:
        supported = (local*volumes).sum(-1)
        ratio = 3.*supported*(volume/total)/binding
    freefall = np.sqrt(3.*np.pi*total/(32.*G*mass.sum(axis=-1)))
    result = dict(virial_ratio=ratio, freefall_time=freefall,
                  surface_volume_fraction=volumes[..., -1]/total,
                  sound_time=crossing, adiabatic_motion=adiabatic,
                  inferred_motion=crossing*motion)
    if "cloud_pressure" in fields:
        x = supported/(P*total)
        path = np.diff(radii, axis=-1, prepend=0.)
        sound = (path*np.sqrt(rho/(gamma*P[None, :, None]))).sum(-1)
        lag = wind.options.medium.response*sound*response.impedance(x, xp=np)
        result.update(pressure_ratio=x, response_time=lag,
                      response_motion=crossing*(x-1.)/(3.*gamma*lag))
    if "cloud_dispersion" in fields:
        sigma = fields["cloud_dispersion"].reshape(cells, streams, -1).swapaxes(0, 1)
        support = mass*sigma**2
        fraction = support.sum(-1)/supported
        rate = wind.options.medium.internal.decay*np.sqrt(3.)*(support*sigma).sum(-1)
        lifetime = np.divide(R*support.sum(-1), rate,
                             out=np.full_like(R, np.inf), where=rate > 0.)
        result.update(internal_fraction=fraction, thermal_virial_ratio=ratio*(1.-fraction),
                      decay_time=np.where(support.sum(-1) > 0., lifetime, np.nan))
    if net_heat is not None:
        H = gamma/(gamma-1.)*P*total
        result["required_motion"] = adiabatic+crossing*net_heat/(3.*H)
    if "cloud_tail_length" in fields:
        number = np.asarray(state.medium.cold[..., 4])
        cells_volume = np.asarray(wind.grid(state).volume)
        h = fields["cloud_head_radius"]
        L = np.where((h > 0.) & (number > 0.), fields["cloud_tail_length"], np.nan)
        radius = np.where(number > 0., R, 0.)
        result.update(tail_radius_ratio=L/r,
                      tail_pressure_change=L*abs(np.gradient(np.log(P), r)),
                      tail_encounters=tail_encounters(radius, h, L, number, cells_volume),
                      tail_covering=tail_encounters(radius, 0., L, number, cells_volume))
    return result
