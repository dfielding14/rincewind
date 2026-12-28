"""Set up, advance and inspect a spherical or confined wind in cgs units."""

from functools import cached_property
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import bands, cascade, checkpoint, cloud_registry, flux_memory
from ..physics import GAMMA
from ..radiation.atoms import K_B, M_H
from . import (beam, charge, composition, electrons, entropy_mixing, gas, grain_budget, material, matter,
               interface_cx, medium as components, occupied, pairing, pores, rays)
from .advance import Inputs, Options, State, clouds_full, integrate
from .tables import checked
from . import tube as lobe


def fractions(net, value, n):
    y = np.broadcast_to(np.asarray(value, float), (n, len(net.weight)))
    if not np.all(y >= 0.) or not np.allclose(y @ net.members, 1., rtol=0., atol=1.e-12):
        raise ValueError("Each element needs nonnegative ion fractions summing to one")
    return y


def history(age, mass, power, photons, ng):
    t = np.atleast_1d(age).astype(float)
    if (t.ndim != 1 or not t.size or not np.all(np.isfinite(t))
            or not np.all(np.diff(t) > 0.) or t[0] < 0.):
        raise ValueError("Need increasing source ages in seconds")
    rates = [np.broadcast_to(v, t.shape) for v in (mass, power)]
    rates.append(np.broadcast_to(photons, (len(t), ng)))
    return t, checked(np.column_stack(rates), (len(t), 2+ng), "source rates")


def sky_history(value, ages, ng):
    """One fixed spectrum, or one spectrum per source age."""
    if np.iscomplexobj(value):
        raise ValueError("Need real background intensities")
    if np.ndim(value) < 2:
        if np.size(value) == 1:
            value = np.broadcast_to(value, ng)
        return checked(value, (ng,), "background")[None, :]
    return checked(value, (len(ages), ng), "background")


def inventory(net, U, ions):
    return np.append(U.sum(axis=0), ions.sum(axis=0) @ net.binding)


def flow_states(value, n):
    q = np.asarray(value, float)
    if q.shape != (n, 3) or not np.isfinite(q).all() or np.any(q[:, ::2] <= 0.):
        raise ValueError("Need (density, velocity, pressure) with positive density and pressure")
    return q


def collisional(net, q):
    """Temperature and dark ion fractions at the specified gas pressures."""
    rho, _, pressure = q.T
    x = np.broadcast_to(charge.neutral(net), (len(q), len(net.weight))).astype(float)
    zero = np.zeros_like(x)
    y, error = jax.jit(charge.at_pressure)(net, rho, pressure, x, (zero, zero))
    if not error <= 1.e-8:
        raise ValueError("Failed to find collisional equilibrium at the initial pressure")
    return charge.thermal(net, rho, pressure, y)[1], y


def boundary(net, edge, reservoir, pressure_sink=False):
    """The subsonic sink state and fresh, wind-free gas at the outer edge."""
    if callable(reservoir):
        q = flow_states(reservoir(edge[[0, -1]]), 2)
        _, ions = collisional(net, q[1:])
    else:
        q = flow_states([reservoir.inner, reservoir.outer], 2)
        ions = reservoir.ions
    if edge[0] == 0. or np.any(q[:, 1] > 0.):
        raise ValueError("A reservoir needs a positive inner radius and nonpositive velocities")
    ions = fractions(net, ions, 1)[0]
    if pressure_sink:
        return gas._PressureReservoir(q[0, 2], q[1], ions)
    return gas.Reservoir(*q, ions)


class AdvanceError(RuntimeError):
    """An integration stopped early. state contains the last accepted step."""

    def __init__(self, state, reason):
        self.state = state
        super().__init__(f"{reason} at {float(state.time):.8g} s after "
                         f"{int(state.steps)} steps and {int(state.rejected)} retries")


class Wind:
    """Radial flow with uniform injection, optional gravity and ionizing light.

    Use radius and cell edges in cm, ages in s, mass injection in g/s and
    mechanical power in erg/s. photons gives the stars' group rates [1/s].
    background is an isotropic incident intensity [1/cm²/s/sr] per group.
    Both accept a fixed spectrum or one spectrum per source age.
    enrichment={8: 3.} triples O/H in the hot source at fixed mass rate.
    The initial gas, injected clouds and reservoir use plasma abundances.
    pressure_sink=True prescribes the inner reservoir pressure at a
    one-way outlet. It can drain gas even as the innermost cell expands.
    Medium(molecular=Molecular(...), implicit=True) adds H₂ as the final
    species in inputs.plasma. All original atomic and group indices survive.
    For a variable area, give a geometry and set tube to the number of
    polar angles per hemisphere for an open circular lobe.
    In NEI, light_travel=True approximates delays in a fixed lobe or
    spherical shells. Check arrival times by refining cells and max_step.
    On a fixed grid, light_grid=(target_seconds, max_pieces) splits
    the photon paths without changing the gas cells.
    With individually tracked material_cells, material_substeps > 1 allows
    several hydrodynamic steps per radiation and chemistry update.
    See docs/radhydro.md for the chemistry, boundaries and limitations.
    """

    def __init__(self, edges, radius, plasma, *, mass=0., power=0., photons=0.,
                 age=0., background=0., potential=None, injected=None, enrichment=None,
                 annuli=None, mode="nei", self_light=None, cie_curve=None,
                 cfl=.4, change=.1, field_tol=1.e-6, comoving=False,
                 light_travel=False, light_grid=None, max_step=np.inf, screen=None, temperature_floor=0.,
                 material_face=None, material_cells=0, material_substeps=1, focus=None,
                 reservoir=None, pressure_sink=False,
                 geometry=None, tube=None, tube_faces=None, medium=None, cloud_scale=None,
                 conduction=None):
        if mode not in ("nei", "pie", "cie"):
            raise ValueError("Choose nei, pie or cie")
        if conduction is not None:
            if not isinstance(conduction, electrons.Spitzer):
                raise ValueError("Set conduction to a Spitzer model or None")
            n = len(edges)-1
            if not conduction.left+2 <= (conduction.right or n) <= n:
                raise ValueError("Conducting region must fit inside the radial grid")
        if plasma.binding[-1] < 0.:
            raise ValueError("Build Wind with the original atomic plasma before adding H₂")
        min_tol = 1.e-12 if mode == "nei" else 1.e-8
        if not (0 < cfl <= .5 and 0 < change < 1 and min_tol <= field_tol < 1):
            raise ValueError("Check CFL, maximum thermal change and field tolerance")
        if light_travel and mode != "nei":
            raise ValueError("Evolving photon inventories requires time-dependent ionization")
        if light_grid is not None:
            if not light_travel or material_face is not None:
                raise ValueError("light_grid requires light_travel=True and a fixed grid")
            if not isinstance(light_grid, (tuple, list)) or len(light_grid) != 2:
                raise ValueError("Give light_grid=(target_seconds, max_pieces)")
        if not 0. <= temperature_floor < np.inf:
            raise ValueError("The temperature floor must be finite and nonnegative")
        if not max_step > 0.:
            raise ValueError("max_step is a positive time in seconds")
        g = gas.grid(edges, radius, potential, geometry=geometry)
        if not isinstance(pressure_sink, (bool, np.bool_)):
            raise ValueError("Choose pressure_sink=True or False")
        if pressure_sink and (reservoir is None or g.midplane is not None):
            raise ValueError("A pressure sink needs a reservoir and an open inner cutout")
        if pressure_sink and medium is not None and medium.displacement is not None:
            raise ValueError("A pressure sink requires dilute cloud volumes")
        if geometry is None:
            if tube is not None or tube_faces is not None:
                raise ValueError("Choose an area geometry for tube transport")
            if annuli is None:
                annuli = np.unique(np.r_[0., g.edge])
            elif isinstance(annuli, (int, np.integer)):
                annuli = rays.source_annuli(g.edge[0], radius, g.edge[-1], annuli)
            chords = rays.chords(g.edge, annuli)
            if light_grid is not None:
                chords = rays.subdivide(chords, *light_grid)
        else:
            if annuli is not None:
                raise ValueError("annuli require spherical shells")
            if light_travel and material_face is not None:
                raise ValueError("light_travel requires a fixed grid in a lobe")
            if tube is None and mode != "cie":
                raise ValueError("Set tube=16 to choose transport in an open circular lobe")
            if tube is not None and (not isinstance(tube, (int, np.integer)) or tube < 3):
                raise ValueError("tube must be an integer of at least 3 angles per hemisphere")
            if tube_faces is not None:
                faces = np.asarray(tube_faces, float)
                if faces.ndim != 1 or not np.all((g.edge[0] <= faces) & (faces <= g.edge[-1])):
                    raise ValueError("tube_faces must be heights inside the modeled lobe [cm]")
                faces = np.unique(faces[faces != radius])
                tube_faces = faces if faces.size else None
            annuli = []
            chords = None if mode == "cie" else lobe.paths(g, geometry, int(tube), tube_faces)
            if light_grid is not None:
                chords = lobe.subdivide(chords, *light_grid)
        mesh = None
        if material_face is not None:
            if screen is not None:
                raise ValueError("Use fixed shells for a stationary screen")
            mesh = material.setup(g, material_face, radius, annuli, focus, potential, material_cells)
        elif focus is not None or material_cells != 0:
            raise ValueError("Set material_face before requesting focus or material_cells")
        if (isinstance(material_substeps, (bool, np.bool_))
                or not isinstance(material_substeps, (int, np.integer)) or material_substeps < 1):
            raise ValueError("material_substeps must be a positive integer")
        if material_substeps > 1 and (not material_cells or medium is not None):
            raise ValueError("material_substeps > 1 requires material_cells and a single gas phase")
        ng = len(plasma.photon)
        source = history(age, mass, power, photons, ng)
        sky = sky_history(background, source[0], ng)
        sky_table = sky if np.any(sky != sky[0]) else None
        if screen is not None:
            if mode == "cie":
                raise ValueError("An absorbing screen requires radiation")
            screen = checked(screen, (len(g.center), ng), "stationary opacity [1/cm]")
        if self_light is None:
            self_light = mode != "cie"
        if mode == "cie" and (self_light or np.any(photons) or sky.any()):
            raise ValueError("Collisional equilibrium requires zero incident light")
        if mode == "cie" and plasma.exchange is not None:
            raise ValueError("For CIE remove charge exchange or choose PIE with zero photons")
        if injected is not None:
            injected = fractions(plasma, injected, 1)[0]
        ejecta = composition.ejecta(plasma, enrichment)
        if medium is not None and medium.beam is not None and ejecta is None:
            # Stopped H and O change the elemental ratios even at solar injection.
            ejecta = np.ones(len(plasma.nuclei))
        curve = None
        if cie_curve is not None:
            if ejecta is not None:
                raise ValueError("Enrichment requires per-ion cooling")
            T, L = np.asarray(cie_curve, float)
            if (mode != "cie" or T.ndim != 1 or len(T) < 2
                    or not np.isfinite(T).all() or T[0] <= 0 or not np.all(np.diff(T) > 0)):
                raise ValueError("A cooling curve requires cie and increasing temperatures [K]")
            curve = np.log10(T), checked(L, T.shape, "cooling coefficients per n_H squared")
        model = setup = None
        if medium is not None:
            if medium.line_width is not None and (mode == "cie" or plasma.fine_structure is None
                                                  or plasma.atomic_weight is None):
                raise ValueError("Line trapping needs illuminated per-ion rates and ground terms")
            if medium.scattering and mode == "cie":
                raise ValueError("Scattering needs a radiation field")
            if medium.implicit and mode != "nei":
                raise ValueError("Implicit temperature and charge evolution requires NEI")
            if medium.capture_nei and mode != "nei":
                raise ValueError("capture_nei requires evolving ions in the wind")
            if medium.source_fraction and mesh is not None:
                raise ValueError("Implicit launch heating requires a fixed grid")
            model, setup = components.setup(medium, plasma, radius, g, curve)
            if ejecta is not None:
                if setup.collisions is not None:
                    raise ValueError("Radiative sticking uses fixed abundances")
                if setup.grains is not None:
                    atom = M_H*plasma.atomic_weight
                    if not np.allclose(setup.grains.atomic_mass, atom, rtol=1.e-12, atol=0.):
                        raise ValueError("Use the same atomic weights in grains and plasma")
        if cloud_scale is not None:
            if model is None or model.clouds is None:
                raise ValueError("A cloud source history requires clouds")
            ages = source[0].shape
            factor = checked(np.broadcast_to(cloud_scale, ages), ages, "cloud injection factors")
            setup = setup._replace(cloud_scale=factor)
        if reservoir is not None:
            reservoir = boundary(components.ambient(plasma, model, setup), g.edge, reservoir, pressure_sink)
        if model is not None and model.molecular is not None:
            if light_travel:
                raise ValueError("Molecular chemistry requires instantaneous photon transport")
            plasma, setup = pairing.setup(plasma, model.molecular, setup)
            if injected is not None:
                injected = np.append(injected, 0.)
            if reservoir is not None:
                reservoir = reservoir._replace(ions=np.append(reservoir.ions, 0.))
        self.inputs = jax.device_put(
            Inputs(g, plasma, chords, source, sky[0], injected, curve, screen,
                   mesh, reservoir, setup, ejecta, background_table=sky_table))
        self.options = Options(mode, self_light, cfl, change, field_tol, comoving,
                               light_travel, float(max_step), float(temperature_floor),
                               geometry=geometry, medium=model, conduction=conduction,
                               material_substeps=int(material_substeps))

    @property
    def geometry(self):
        """Stationary area model, or None for spherical shells."""
        return self.options.geometry

    def background(self, time):
        """Incident sky intensity [photons/cm²/s/sr] per group at time [s]."""
        if np.ndim(time) != 0:
            raise ValueError("Give a scalar time in seconds")
        return self.inputs.sky(time)

    def _background_light(self, sky):
        paths, mesh = self.inputs.chords, self.inputs.mesh
        if mesh is not None:
            g = material.grid(mesh, self.inputs.grid.edge[len(mesh.hot)])
            paths = rays.geometry(rays.split(g, mesh.source).edge, mesh.annuli)
        if self.options.medium is not None and self.options.medium.scattering:
            sky = np.tile(sky, 2)
        if self.geometry is not None:
            return lobe.isotropic(paths, sky)
        return rays.isotropic(paths, sky)

    def initial(self, nH, temperature, velocity=0., *, ions=None, time=0.,
                clouds=None, eddies=None):
        """Shell gas with n_H [cm^-3], T [K], v [cm/s] and optional ion fractions.

        The default charges balance the optically thin background at time.
        Molecular winds accept atomic inputs or one additional last entry
        for the fraction of diffuse H nuclei in H₂.
        The initial gas has zero wind tracer. Injection starts on advance().
        With separate wakes, initial eddies (rms cm/s, length cm) join stellar eddies.
        With cascade delay they share energy equally among the three stages.
        """
        net, g = self.inputs.plasma, self.inputs.grid
        n = len(g.center)
        nH, T, v = [np.broadcast_to(np.asarray(a, float), (n,))
                    for a in (nH, temperature, velocity)]
        if (not np.isfinite([nH, T, v]).all() or not np.all((nH > 0) & (T > 0))
                or not 0 <= time < np.inf):
            raise ValueError("Need positive density and temperature, finite velocity and time")
        if np.any(T < self.options.temperature_floor):
            raise ValueError("Initial gas is colder than the temperature floor")
        sky = self.background(time)
        field = np.broadcast_to(4*np.pi*sky, (n, len(net.photon)))
        free = components.ambient(net, self.options.medium, self.inputs.medium)
        molecular = self.inputs.medium is not None and self.inputs.medium.molecular is not None
        if molecular and np.ndim(ions) and np.shape(ions)[-1] == len(net.weight)-1:
            ions = np.insert(ions, len(net.weight)-1, 0., axis=-1)
        x = charge.equilibrium(free, T, nH, field) if ions is None else fractions(net, ions, n)
        M = (nH/net.nuclei[0])*g.volume
        particles = x @ net.weight if molecular else net.nuclei.sum()
        internal = K_B*T*(x @ net.electrons + particles)/(GAMMA-1)
        U = np.column_stack((M, M*v, M*(internal+.5*v*v+g.phi), np.zeros(n)))
        populations = np.asarray(M[:, None]*x)
        model = self.options.medium
        extra, carried = None, 0.
        if model is not None:
            U, populations, extra = components.initial(
                self.inputs, model, U, populations, T, clouds, eddies)
            carried = matter.inventory(net, extra.cold, model.layers)
        elif clouds is not None or eddies is not None:
            raise ValueError("Choose a Medium before supplying clouds or eddies")
        zero = np.zeros(5)
        mesh = self.inputs.mesh
        radius = 0. if mesh is None else g.edge[len(mesh.hot)]
        stored = self._background_light(sky) if self.options.light_travel else None
        varying = self.inputs.background_table is not None
        boundary = None
        if self.geometry is not None and self.options.mode != "cie":
            rows = 5 if self.inputs.chords.twin is None else 6
            boundary = np.zeros((rows, len(net.photon)))
        separate = self.inputs.reservoir is not None or g.midplane is not None
        return jax.device_put(State(
            element_out=None if self.inputs.enrichment is None else np.zeros((2, len(net.nuclei))),
            conducted=None if self.options.conduction is None else np.zeros_like(g.edge),
            light_boundary=boundary,
            medium=extra,
            contact_radius=np.float64(radius),
            layer_edges=None if mesh is None else mesh.layer,
            boundary=np.zeros((2, 5)) if separate else None,
            time=np.float64(time), cap=np.float64(np.inf), U=U, ions=populations, flux=field,
            initial=inventory(net, U, populations)+carried, source=zero, boost=np.zeros(2), out=zero,
            energy=zero, photons=np.zeros((4, len(net.photon))), shielded=np.zeros(len(net.photon)),
            steps=np.int64(0), rejected=np.int64(0), sweeps=np.int64(0),
            stored=stored, initial_background=sky if varying and stored is not None else None,
            floor_heat=np.float64(0.)))

    def initial_flow(self, profile, *, time=0., clouds=None, eddies=None):
        """Sample a cgs (rho, v, P) profile with collisional equilibrium ions.

        Radiation and chemical evolution begin on advance, so the initial
        gas is identical for dark, illuminated and wind experiments.
        """
        net, r = self.inputs.plasma, np.asarray(self.inputs.grid.center)
        q = flow_states(profile(r), len(r))
        free = components.ambient(net, self.options.medium, self.inputs.medium)
        T, ions = collisional(free, q)
        floor = self.options.temperature_floor
        T = np.where(np.isclose(T, floor, atol=0., rtol=1.e-8), floor, T)
        return self.initial(q[:, 0]*net.nuclei[0], T, q[:, 1], ions=ions, time=time,
                            clouds=clouds, eddies=eddies)

    def advance(self, state, stop, *, limit=100000):
        """Return a new state at absolute time stop [s]. The input is unchanged."""
        if not float(state.time) <= stop < np.inf or limit < 1:
            raise ValueError("Need a later finite stop time and positive step limit")
        law = self.options.medium.stripped if self.options.medium else None
        if law and law.cohorts:
            scale = max(stop, abs(law.cohorts.origin))
            if law.cohorts.width <= 64.*np.finfo(float).eps*scale:
                raise ValueError("Birth interval too short to resolve at this age")
        result = integrate(self.inputs, self.options, state, float(stop), int(limit))
        if float(result.time) != stop or (law and law.cohorts and clouds_full(result)):
            trials = result.steps-state.steps + result.rejected-state.rejected
            reason = "Step limit reached" if trials >= limit else "No acceptable step"
            if clouds_full(result):
                filling = self.phases(result)["filling"]
                i = filling.argmax()
                radius = float(self.grid(result).center[i])
                detail = ("The diffuse volume is nearly exhausted" if self.options.medium.displacement
                          else "The dilute model breaks down")
                reason = (f"Clouds filled nearly a whole shell. {detail} "
                          f"(current maximum filling {filling[i]:.8g} in shell {i}, r={radius:.6g} cm)")
            raise AdvanceError(result, reason)
        return result

    def grid(self, state):
        """Shell geometry at the time of state, including edges in centimeters."""
        mesh = self.inputs.mesh
        if mesh is None:
            return self.inputs.grid
        return material.grid(mesh, state.contact_radius, state.layer_edges, geometry=self.geometry)

    def profile(self, state):
        """Cell averages and the photon field from the last accepted source step.

        Ionic densities [cm⁻³] equal density[:, None]*fractions*plasma.weight.
        Use wind.inputs.plasma. With molecular chemistry the last density
        is nH2 and nH still counts all H nuclei.
        With separate wakes, k [erg/g] and energy-weighted length [cm]
        also appear with _stellar and _wake suffixes.
        Cascade delay adds k_stages, length_stages and cascade_rates [erg/g/s]
        indexed by shell, source and stage. Only the last rate heats the gas.
        Flux memory adds instantaneous signed face powers and caps [erg/s],
        a per-cell flux ratio and a flag for clipping at the current state.
        With displacement it adds the open fraction perceived by eddies
        and the adjustment time in units of the nominal flux response time.
        Entropy mixing also gives entropy_work_rate [erg/s] received by the eddies.
        Separate currents give turbulent_power_stellar and turbulent_power_wake [erg/s].
        Conduction adds electron_power and electron_limit [erg/s] and
        the signed cumulative outward heat conducted across each face [erg].
        """
        net, g = self.inputs.plasma, self.grid(state)
        full, U = g, state.U
        if state.medium is not None:
            g, U = occupied.intrinsic(g, U, state.medium.cold, self.options.medium.displacement,
                                      state.medium.cloud_V)
        rho, v, p, tracer = gas.primitive_gas(g, U).T
        x = state.ions/state.U[:, :1]
        other = {}
        if state.medium is not None:
            mass, KL = state.U[:, 0], state.medium.KL
            other["total_pressure"] = p
            p = p-(GAMMA-1.)*cascade.energy(KL)/g.volume
            other["k"], other["length"] = cascade.fields(mass, KL)
            other["sigma"] = (2.*other["k"]/3.)**.5
            if state.medium.stages is not None:
                other["k_stages"], other["length_stages"], other["cascade_rates"] = bands.fields(
                    self.options.medium.turbulence, mass, KL, state.medium.stages)
            if KL.shape[1] == 4:
                other["k_stellar"], other["length_stellar"] = cascade.fields(mass, KL[:, :2])
                other["k_wake"], other["length_wake"] = cascade.fields(mass, KL[:, 2:])
            if state.medium.axial is not None:
                f = other["wake_axial_fraction"] = state.medium.axial
                base = 2.*other["k_stellar"]/3.
                for direction, coefficient in (("axial", 2.*f), ("transverse", 1.-f)):
                    variance = base+coefficient*other["k_wake"]
                    other["sigma_"+direction] = variance**.5
                    other["pressure_"+direction] = p+rho*variance
            if state.medium.J.shape[1]:
                model = self.options.medium.turbulence
                if self.options.medium.entropy_mixing:
                    other.update(entropy_mixing.powers(model, g, U, KL, state.medium.J,
                                                       axial=state.medium.axial))
                elif state.medium.log_open is not None:
                    other.update(pores.profile(self.options.medium, full, g, U, state.medium))
                else:
                    other.update(flux_memory.powers(model, g, U, KL, state.medium.J,
                                                    axial=state.medium.axial))
        variable = state.medium is not None or self.inputs.enrichment is not None
        ne, T = charge.thermal(net, rho, p, x, depleted=variable)
        if state.conducted is not None:
            model = self.options.conduction
            hot = occupied.open_area(self.grid(state), g)
            G, limit = electrons.links(hot, model, T, ne)
            active = state.time >= model.start
            other.update(electron_power=jnp.pad(jnp.where(active, -G*jnp.diff(T), 0.), 1),
                         electron_limit=jnp.pad(jnp.where(active, limit, 0.), 1),
                         conducted=state.conducted)
        nH = composition.hydrogen(self.inputs, rho, x)
        if state.medium is not None and state.medium.h2_rate is not None:
            other["nH2"] = rho*x[:, -1]*net.weight[-1]
        return jax.device_get(dict(radius=g.center, density=rho, velocity=v, pressure=p,
                                   temperature=T, wind=tracer, ne=ne, nH=nH,
                                   fractions=x, flux=state.flux, **other))

    def phases(self, state):
        """Per-shell diffuse and cloud-layer properties. Phase zero is diffuse.

        Molecular h2_* fields give event or energy rates [s⁻¹ or erg/s]
        in each phase from the last implicit update. nH2 is in cm⁻³.
        InterfaceCX rates instead have leading axes [shell, stream].
        See docs/interface-cx.md for the charge and line order.
        """
        if state.medium is None:
            raise ValueError("Supply a Medium to follow more than one reservoir")
        return components.profile(self.inputs, self.options.medium, self.grid(state), state)

    def pressure_modes(self, state, wavelength):
        """Local complex phase speeds [cm/s] in the displacement model.

        Supply wavelengths in cm. Each shell has two modes per occupied
        stream, including diffuse gas, plus an entropy mode where the
        local unsaturated diffusivity is positive. Active flux memory
        adds two more modes there, for the energy flux and the open
        fraction. Finite response adds one volume mode per cloud stream.
        The linearization assumes pressure balance. Multiply imaginary speeds by
        2π/wavelength for rates [1/s]. See docs/displacement.md.
        """
        model = self.options.medium
        if model is None or model.displacement is None:
            raise ValueError("Pressure modes require Displacement")
        D = 0.
        if model.turbulence is not None and model.turbulence.mixing:
            k, length = cascade.fields(state.U[:, 0], state.medium.KL)
            D = model.turbulence.mixing*length*cascade.speed(k, length)
        if model.response is not None or state.medium.log_open is not None:
            from . import compression
            return compression.modes(self.grid(state), state, model, wavelength, D)
        return occupied.modes(self.grid(state), state.U, state.medium.cold,
                              model.displacement.viscosity, wavelength, D)

    def transfers(self, state):
        """Cumulative mass, number and energy transfers in the optional medium.

        Dust mass arrays [g] have rows for diffuse gas and clouds, and
        columns for graphite and silicate. See docs/dust.md.
        Optional interface_cx counts are in events and photons,
        integrated over all shells and streams.
        Molecular h2_* entries have rows for diffuse gas and all clouds.
        See docs/molecular-wind.md for units and signs.
        Entropy mixing reports entropy_work [erg] as a signed part of eddy_work.
        """
        if state.medium is None:
            return {}
        names = components.accounts(state.medium.cloud_K, self.options.medium.entropy_mixing)
        result = dict(zip(names, np.asarray(state.medium.totals)))
        if state.medium.viscous_heat is not None:
            result["viscous_heat"] = np.asarray(state.medium.viscous_heat)
        if state.medium.compression_bias is not None:
            result["compression_bias"] = np.asarray(state.medium.compression_bias)
        if state.medium.separation_work is not None:
            result["separation_work"] = np.asarray(state.medium.separation_work)
        if state.medium.stripped is not None:
            for name, values in zip(components.Budget._fields, np.asarray(state.medium.stripped)):
                result["parcel_"+name] = values
        if state.medium.cx_total is not None:
            table = self.inputs.medium.interface_cx
            result.update(interface_cx.budget(table, np.asarray(state.medium.cx_total)))
        if state.medium.beam_total is not None:
            result.update(beam.budget(np.asarray(state.medium.beam_total)))
        if state.medium.h2_total is not None:
            result.update(zip(("h2_"+k for k in pairing.TOTALS), np.asarray(state.medium.h2_total)))
        for key, value in grain_budget.transfers(np.asarray(state.medium.dust_budget)).items():
            result["dust_"+key] = value
        return result

    def residuals(self, state):
        """Signed conservation residuals in grams, g cm/s, erg and photon counts."""
        net = self.inputs.plasma
        inventory_now = inventory(net, state.U, state.ions)
        if state.medium is not None:
            cold = matter.inventory(net, state.medium.cold, self.options.medium.layers)
            inventory_now += np.asarray(cold+state.medium.cloud_out)
            losses = self.transfers(state)
            work = losses.get("separation_work", 0.)
            inventory_now[2] += work
            inventory_now[2] += sum(losses[k] for k in
                                    ("projection_loss", "stream_loss", "gravity_error"))
        mass, momentum, energy, wind, stored = inventory_now-state.initial-state.source+state.out
        radiated, absorbed, impulse, _, assigned = state.energy
        external, emitted, intercepted, escaped = state.photons
        change = 0.
        if state.stored is not None:
            sky = self.inputs.background if state.initial_background is None else state.initial_background
            initial_light = self._background_light(sky)
            if self.geometry is None:
                change = rays.inventory(state.stored)-rays.inventory(initial_light)
            else:
                delta = tuple(a-b for a, b in zip(state.stored, initial_light))
                change = lobe.inventory(delta)
        paired = self.options.medium is not None and self.options.medium.scattering
        stored_energy = 0.
        if paired and state.stored is not None:
            change, shifted = np.split(change, 2)
            stored_energy = shifted @ net.photon
        light = change+escaped+intercepted+state.shielded-external-emitted
        result = dict(mass=mass, momentum=momentum-impulse, wind=wind,
                      energy=energy+stored+radiated-absorbed-assigned-state.floor_heat,
                      photons=light)
        if self.inputs.enrichment is not None:
            result["element_mass"] = composition.residual(self.inputs, self.options.medium, state)
        if paired:
            result["light_energy"] = (stored_energy + absorbed + losses["escaped_light"]
                                      + losses["shielded_light"] - (external+emitted) @ net.photon)
        if state.light_boundary is not None:
            impulse = state.light_boundary[3:].sum(0)
            if state.stored is not None:
                # For scattering the last groups carry the shifted energy.
                impulse += lobe.momentum(self.inputs.chords, delta)[-len(net.photon):]
            result["light_momentum"] = impulse*(net.photon/rays.C)
        if state.medium is not None:
            gain = sum(losses[k] for k in ("initial_K", "stellar_K", "eddy_work", "wake"))
            sink = sum(losses[k] for k in ("eddy_export", "eddy_limited", "dissipated", "dropout"))
            result["turbulent_energy"] = cascade.energy(state.medium.KL).sum()-gain+sink
            if state.medium.cloud_K is not None:
                gain = sum(losses["internal_"+name] for name in ("seed", "launch", "drive", "work"))
                sink = sum(losses["internal_"+name] for name in ("shed", "decay", "export"))
                result["internal_energy"] = state.medium.cloud_K.sum()-gain+sink+work
            if self.inputs.medium.grains is not None:
                result["dust_mass"] = grain_budget.residual(self.inputs, state.medium)
            if state.medium.h2_total is not None:
                result["h2"] = pairing.residual(net, self.options.medium.layers, state)
        return jax.device_get(result)

    @property
    def _signature(self):
        """Recheck the user's sources and parameters at each save or restart."""
        model = self.options.medium
        clouds = None if model is None else model.clouds
        if clouds and (cloud_registry.registered(clouds.law) or cloud_registry.registered(clouds.population)):
            data = clouds.metadata(checkpoint=True)
            return sha256((self._solver_digest + repr(data)).encode()).hexdigest()
        return self._solver_digest

    @cached_property
    def _solver_digest(self):
        """Identify the exact source, plasma, geometry, solver and options."""
        model = self.options.medium
        if model is not None and model.clouds is not None:
            # As in the bubble solver, reject unverifiable Python callbacks.
            model.clouds.metadata(checkpoint=True)
        h = sha256(repr((jax.__version__, self.options, checkpoint.code_digest())).encode())
        root = Path(__file__).parent.parent
        for package in ("radhydro", "radiation", "dust"):
            for script in sorted((root/package).glob("*.py")):
                h.update(script.relative_to(root).as_posix().encode())
                h.update(script.read_bytes())
        for leaf in jax.tree_util.tree_leaves(self.inputs):
            array = np.asarray(leaf)
            h.update(repr((array.shape, array.dtype.str)).encode())
            h.update(array.tobytes())
        return h.hexdigest()

    def save(self, state, path):
        """Atomically replace a checkpoint. Use one path per wind."""
        signature = self._signature
        data = state._asdict()
        if data.pop("stored") is not None:
            data.update(zip(("inward", "outward", "cavity"), state.stored))
        if data.pop("medium") is not None:
            data.update(("medium."+k, v) for k, v in state.medium._asdict().items())
        data = {k: v for k, v in data.items() if v is not None}
        with checkpoint.atomic(Path(path)) as out:
            np.savez(out, signature=signature, **data)

    def resume(self, path):
        """Read a checkpoint into an identically configured Wind."""
        with np.load(path) as data:
            if data["signature"] != self._signature:
                raise ValueError("Checkpoint needs the same solver, JAX version and wind setup")
            mesh = self.inputs.mesh
            if mesh is not None and mesh.layer is not None and "layer_edges" not in data:
                raise ValueError("Checkpoint lacks the moving layer positions")
            separate = self.inputs.reservoir is not None or self.inputs.grid.midplane is not None
            if separate and "boundary" not in data:
                raise ValueError("Checkpoint lacks the gas boundary budget")
            if self.inputs.enrichment is not None and "element_out" not in data:
                raise ValueError("Checkpoint lacks the element boundary budget")
            if self.options.conduction is not None and "conducted" not in data:
                raise ValueError("Checkpoint lacks the electron heat budget")
            if self.geometry is not None and self.options.mode != "cie" and "light_boundary" not in data:
                raise ValueError("Checkpoint lacks the radiation boundary budget")
            values = {k: data[k] for k in State._fields if k in data}
            if self.options.light_travel:
                if self.inputs.background_table is not None and "initial_background" not in data:
                    raise ValueError("Checkpoint lacks the initial background")
                names = ("inward", "outward")
                if self.geometry is None:
                    names += ("cavity",)
                if any(k not in data for k in names):
                    raise ValueError("Checkpoint lacks stored photon counts")
                values["stored"] = tuple(data[k] for k in names)
            if self.options.medium is not None:
                model = self.options.medium
                optional = dict(cloud_K=model.internal, stripped=model.stripped,
                                cloud_V=model.response, viscous_heat=model.displacement)
                optional["axial"] = model.stress if model.stress and model.stress.return_time else None
                optional["stages"] = model.turbulence if model.cascade_delay else None
                optional["retained_mass"] = model.clouds if model.clouds and model.clouds.retained_mass else None
                for key in ("cx_growth", "cx_geometry", "cx_rate", "cx_total"):
                    optional[key] = self.inputs.medium.interface_cx
                for key in ("beam_reserve", "beam_column", "beam_motion", "beam_rate", "beam_total"):
                    optional[key] = model.beam
                optional["h2_rate"] = optional["h2_total"] = model.molecular
                optional["interface_by_stream"] = model.interface_sources
                optional["opening"] = model.breakup
                optional["separation_work"] = model.breakup.binding if model.breakup else None
                optional["compression_bias"] = model.response if model.displacement else None
                delay = model.displacement and model.displacement.porosity_lag
                optional["log_open"] = delay or None
                fields = {k: data["medium."+k] for k in components.Components._fields
                          if k not in optional or optional[k] is not None}
                values["medium"] = components.Components(**fields)
            return jax.device_put(State(**values))
