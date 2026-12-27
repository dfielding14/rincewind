"""Conservative two-level time integration on moving radial cells."""

from collections import namedtuple

import jax
import jax.numpy as jnp

from . import budgets, flux_memory, material_shell, stirred
from .cascade import Cascade
from .history import record
from .mesh import shell_bounds
from .outer_contact import stage_motion, swept_edges
from .physics import GAMMA, conduct, potential
from .radial import centers, primitives, rate, volumes
from .turbulence import advected, mix


# U holds shell integrals of mass, momentum, energy including gravity and wind
# mass. Extra columns hold Mach variance and length or the cascade inventories.
State = namedtuple("State", "t x U rad out force steps substeps retries peaks caps fraction track budgets moving",
                   defaults=[None, None, None])
Patch = namedtuple("Patch", "tau U rad flux impulse peaks caps steps retries fraction rows sources probes")
StepResult = namedtuple("StepResult",
                        "U loss outward impulse peaks caps substeps retries ok rows inner_flux sources budgets probes x",
                        defaults=[None])

# Aim below the rejection threshold so a small increase in the rate is safe.
THERMAL_TARGET = .045
THERMAL_LIMIT = .05


def thermal_step(U, x, dt, gravity, cooling, transport, *, cool_first, thermal=None,
                 probes=None, geometry=None, turbulence=None):
    """At fixed mass, volume and velocity the shell energy changes by cv dT."""
    rho, velocity, p, _ = primitives(stirred.thermal(U, turbulence), x, gravity, geometry).T
    mass = U[:, 0]
    temp = p/rho
    cv = mass/(GAMMA-1)

    def diffuse(t):
        if transport is None:
            return t, None if probes is None else jnp.zeros(probes.shape, dtype=t.dtype)
        result = conduct(t, rho, velocity, mass, x, centers(x, geometry), dt, transport, probes=probes, geometry=geometry)
        return (result, None) if probes is None else result

    before, integral = (temp, None) if cool_first else diffuse(temp)
    if thermal is None:
        cooled = before if cooling is None else cooling.cooled(before, rho, dt)
        loss = cv * (before-cooled)
    else:
        # For steady inflow, hydro leaves the advected power here so it can
        # balance radiation even in a shell straddling the cooling cutoff.
        power, weight = thermal
        available = dt*power + cv*(before-cooling.cutoff)
        amount = dt*weight*rho*mass  # dt times the weighted integral of rho^2 dV
        cooling_rate = cooling.rate[0]
        if cooling.slope[0] != 0.:
            # Midpoint of the net source, which vanishes in equilibrium.
            mid = before + .5*(dt*power-amount*cooling.rate_at(before))/cv
            cooling_rate = cooling.rate_at(mid)
        loss = jnp.clip(available, 0., amount*cooling_rate)
        cooled = before + (dt*power-loss)/cv
    final = cooled
    if cool_first:
        final, integral = diffuse(cooled)
    # Test actual split changes, including the cutoff and nonlinear heat flux.
    heat = abs(final-cooled)/cooled if cool_first else abs(before-temp)/temp
    change = jnp.stack((loss/(cv*before), heat))
    # At fixed density each operator changes ln K by ln(T_out/T_in).
    # In the balanced control, separate radiation from the advected power.
    dlog_rad = jnp.log(cooled/before) if thermal is None else -2*loss/(cv*(before+cooled))
    dlog_cond = jnp.log(final/cooled if cool_first else before/temp)
    sources = jnp.column_stack((loss/mass, dlog_rad, dlog_cond))
    return U.at[:, 2].add(cv*(final-temp)), loss, change, sources, integral


def valid(q):
    rho, _, p, wind = q.T
    return (jnp.all(jnp.isfinite(q)) & jnp.all((rho > 0.) & (p > 0.))
            & jnp.all((wind >= -1.e-10) & (wind <= 1.+1.e-10)))


def hydro_step(U, x, xn, dt, gravity, reservoir, src, probes=None, *, geometry=None, turbulence=None, contacts=None):
    """RK2 with mean face area chosen so area * (xn - x) is the swept volume.

    With contacts, xn is a prediction. Integrate the extra swept volume
    with the same weights as the gas flux and return the corrected grid too.
    """
    if contacts is not None and geometry is not None:
        raise ValueError("Stage contact motion requires spherical volumes")
    area = (4*jnp.pi/3)*(x*x+x*xn+xn*xn) if geometry is None else geometry.mean_area(x, xn, jnp)
    speed = (xn-x)/dt
    if contacts is not None:
        # The dual fit passes two indices. The material mesh tests every face.
        material = len(contacts) == len(x)
        correct = material_shell.stage_motion if material else stage_motion
        faces = jnp.arange(len(x)) if material else contacts

    cascade = isinstance(turbulence, Cascade)
    gas = U[:, :4] if cascade else U
    source = src[:, :4] if cascade else src

    def rhs(state, edges):
        q = primitives(state, edges, gravity, geometry)
        w, volume = speed, None
        if contacts is not None:
            w, shift = correct(edges, q, speed, contacts, gravity)
            volume = dt*area[faces]*shift
        du, flux, force, *parts = rate(q, edges, area, w, gravity, reservoir, probes=probes, geometry=geometry)
        ok = valid(q)
        if turbulence is not None and not cascade:
            # The ALE mass flux already includes the swept face area.
            scalars = state[:, 4:]/state[:, :1]
            F = advected(flux[:, :1], scalars, reservoir)
            flux = jnp.column_stack((flux, F))
            du = jnp.column_stack((du, -jnp.diff(F, axis=0)))
            ok &= jnp.all(scalars >= 0.) & jnp.all(scalars[:, 0] <= turbulence.max_mach**2+1.e-12)
        if reservoir is not None and reservoir.thermal is not None:
            du = du.at[:, 2].add(-reservoir.thermal[0])
        return dt*(du+source), dt*flux, dt*force, ok, parts[0] if parts else None, volume

    k1, flux1, impulse1, ok1, p1, vol1 = rhs(gas, x)
    trial = xn if contacts is None else swept_edges(xn, faces, vol1)
    k2, flux2, impulse2, ok2, p2, vol2 = rhs(gas+k1, trial)
    parts = None if probes is None else .5*dt*(p1+p2)
    if contacts is not None:
        ok2 &= jnp.all(jnp.diff(trial) > 0.)
        xn = swept_edges(xn, faces, .5*(vol1+vol2))
    final, flux = .5*(gas+(gas+k1+k2)), .5*(flux1+flux2)
    if cascade:
        final, extra = stirred.advect(U, gas+k1, final, x, trial, xn, dt*src,
                                      flux1, flux2, gravity, geometry, reservoir, turbulence)
        flux = jnp.column_stack((flux, extra))
    result = final, flux, .5*(impulse1+impulse2), ok1 & ok2, parts
    if contacts is not None:
        return (*result, xn)
    return result


def split_step(U, x, xn, dt, src, cooling, transport, gravity, reservoir, *, geometry=None, turbulence=None):
    """Uninstrumented one-level update."""
    return _split_step(U, x, xn, dt, src, cooling, transport, gravity, reservoir, None,
                       turbulence=turbulence, geometry=geometry)[:-1]


def turbulent_step(U, x, dt, gravity, model, cooling=None, *, geometry=None):
    """Advance the optional eddy model and measure energy crossing each face."""
    if isinstance(model, Cascade):
        return stirred.mix(U, x, dt, gravity, model, geometry)
    rho, v, p, wind = primitives(U, x, gravity, geometry).T
    T, mass = p/rho, U[:, 0]
    L = U[:, 5]/mass if model.length_growth else None
    final, X, H, *length = mix(T, rho, v, U[:, 4]/mass, mass, x, centers(x, geometry), dt, model,
                               wind, L, cooling, geometry=geometry)
    if length:
        U = U.at[:, 5].set(mass*length[0])
    return U.at[:, 2].add(-jnp.diff(H)).at[:, 4].set(mass*X), (final-T)/T, H


def _split_step(U, x, xn, dt, src, cooling, transport, gravity, reservoir, probes, turbulence=None, *, geometry=None, contacts=None):
    """Cool, conduct and mix on the old mesh. Reverse the order after hydro."""
    thermal = None if reservoir is None else reservoir.thermal
    first, loss1, change1, sources1, q1 = thermal_step(
        U, x, .5*dt, gravity, cooling, transport, cool_first=True, thermal=thermal,
        probes=probes, geometry=geometry, turbulence=turbulence)
    if turbulence is not None:
        first, mix1, h1 = turbulent_step(first, x, .5*dt, gravity, turbulence, cooling, geometry=geometry)
    gas, flux, impulse, ok, parts, *edges = hydro_step(first, x, xn, dt, gravity, reservoir, src, probes,
                                                        turbulence=turbulence, contacts=contacts, geometry=geometry)
    if contacts is not None:
        xn, = edges
    second = gas
    if turbulence is not None:
        second, mix2, h2 = turbulent_step(gas, xn, .5*dt, gravity, turbulence, cooling, geometry=geometry)
        width = turbulence.width if isinstance(turbulence, Cascade) else 2
        for cells in (gas, second):
            ok &= jnp.all(jnp.isfinite(cells[:, 4:])) & jnp.all(cells[:, 4:4+width] >= 0.)
            if not isinstance(turbulence, Cascade):
                ok &= jnp.all(cells[:, 4] <= cells[:, 0]*(turbulence.max_mach**2+1.e-12))
    final, loss2, change2, sources2, q2 = thermal_step(
        second, xn, .5*dt, gravity, cooling, transport, cool_first=False, thermal=thermal, probes=probes,
        geometry=geometry, turbulence=turbulence)
    if turbulence is not None:
        # Bound the combined change even if the two heat fluxes oppose.
        change1 = change1.at[1].add((1.+change1[1])*abs(mix1))
        change2 = change2.at[1].add((1.+change2[1])*abs(mix2))
        sources1 = sources1.at[:, 2].add(jnp.log1p(mix1)+jnp.log1p(mix2))
        if probes is not None:
            q1 = q1+(h1+h2)[probes]
    ok &= (valid(primitives(stirred.thermal(gas, turbulence), xn, gravity, geometry))
           & valid(primitives(stirred.thermal(final, turbulence), xn, gravity, geometry))
           & jnp.all(jnp.diff(xn) > 0.))
    loss = loss1+loss2
    # In subcycled runs, adding back radiation isolates the conducted heat.
    heat = (first[:, 2]-U[:, 2]) + (final[:, 2]-gas[:, 2]) + loss
    result = final, flux, impulse, loss, heat, jnp.maximum(change1, change2), ok, sources1+sources2
    measured = None if probes is None else jnp.column_stack((flux[probes][:, (0, 3, 2)], parts, q1+q2))
    return (*result, measured, *edges)


def wave_limits(q, x, w, cfl, turbulence=None):
    """Wave crossing time including gas motion relative to both faces."""
    rho, v, p, _ = q.T
    sound = jnp.sqrt(GAMMA*p/rho)
    if isinstance(turbulence, Cascade) and turbulence.flux_memory:
        sound *= flux_memory.SIGNAL
    signal = sound + jnp.maximum(abs(v-w[1:]), abs(v-w[:-1]))
    return cfl*jnp.diff(x)/signal


def span(array, start, size):
    return jax.lax.dynamic_slice_in_dim(array, start, size)


def cuts(flux, heat, lo, hi):
    """Integrated outward fluxes across the two faces bounding cells [lo, hi)."""
    # The ends are insulated. Outward conduction cools the cells left of
    # the inner cut and heats the cells right of the outer cut.
    i = jnp.arange(len(heat))
    left = -jnp.where(i < lo, heat, 0.).sum()
    right = jnp.where(i >= hi, heat, 0.).sum()
    return jnp.stack((flux[lo], flux[hi])).at[:, 2].add(jnp.array([left, right]))


def face_budgets(previous, source_end, flux, heat):
    """Accumulate gas fluxes at the inner boundary and edge of a powered source."""
    if previous is None:
        return None
    gas = flux[:, :4]
    if source_end:
        # The inner boundary is insulated. Heat gained inside the source
        # entered through its exterior face and counts as negative outflow.
        launch = gas[source_end].at[2].add(-heat[:source_end].sum())
        return previous + jnp.stack((gas[0], launch))
    return previous + gas[:1]


def timestepper(motion, src, vmax, gravity, reservoir, cooling, transport, cfl, reference, width, observe=None,
                *, subcycle_enabled=True, thermal_limit=THERMAL_LIMIT, geometry=None, turbulence=None):
    """Advance to a common time, subcycling the fastest shells when they fit."""
    n = len(src)
    g = 5  # Two RK2 reconstruction stencils and one conduction guard.
    size = width+2*g  # Fine cells including the overlap, excluding the guards.
    source_end = int(jnp.count_nonzero(src[:, 0]))
    # Never form a proxy cell spanning a turbulent contact and its shock guard.
    fits = turbulence is None and subcycle_enabled and source_end > 0 and n >= source_end+4*g+width
    target = THERMAL_TARGET * (thermal_limit/THERMAL_LIMIT)
    index = jnp.arange(n)

    def step(state, stop, rows, used):
        t, x, U = state.t, state.x, state.U
        probes = state.moving.faces if state.moving is not None else None
        q = primitives(U, x, gravity, geometry)
        w, horizon, move, *pair = motion(t, x, q, **stirred.shell_options(U, x, turbulence, geometry))
        can_subcycle = fits and not pair
        limits = jnp.minimum(wave_limits(q, x, w, cfl, turbulence), state.caps)
        if vmax:
            limits = limits.at[0].min(cfl*(x[1]-x[0])/vmax)
        short = limits.min()
        # Keep a radiative shell together, even if only its inner edge limits dt.
        needed = limits < 2*short
        if cooling is not None:
            ambient = reference(centers(x, geometry)) if callable(reference) else reference
            swept, inner, outer_edge, _ = shell_bounds(q, ambient, cooling.cutoff, source_end)
            contact = index == jnp.where(q[:, 3] >= .5, index, -1).max()
            needed |= (outer_edge > inner) & (swept | contact)
        first = jnp.where(needed, index, n).min()
        last = jnp.where(needed, index, -1).max()
        # Center [a, b) on the fast cells, leaving room on each side for
        # g overlap cells and g guard cells outside the wind source.
        a = jnp.clip((first+last+1-width)//2, source_end+2*g, n-width-2*g)
        b = a+width
        exterior_dt = jnp.where((index < a) | (index >= b), limits, jnp.inf).min()
        remaining = jnp.minimum(stop-t, horizon)
        # The exterior step must span 3 to 16 initial short timesteps.
        large = jnp.minimum(remaining, jnp.minimum(exterior_dt, 16*short))
        local = can_subcycle & (first >= a) & (last < b) & (large >= 3*short) & (state.fraction == 1.)
        dt = jnp.where(local, large, state.fraction*jnp.minimum(remaining, short))
        xn = move(dt)

        def single():
            fit = {"contacts": pair[0]} if pair else {}
            final, flux, impulse, loss, heat, change, ok, sources, measured, *edges = _split_step(
                U, x, xn, dt, src, cooling, transport, gravity, reservoir, probes, turbulence, geometry=geometry, **fit)
            cap = target*dt/change.max(0)
            return StepResult(U=final, loss=loss, outward=flux[-1]-flux[0], impulse=impulse.sum(),
                              peaks=change.max(1), caps=cap, substeps=0, retries=0, ok=ok, rows=rows,
                              inner_flux=flux[0], sources=sources if observe else None,
                              budgets=face_budgets(state.budgets, source_end, flux, heat), probes=measured,
                              x=edges[0] if edges else None)

        def subcycle():
            # The predictor merges [a, b) into one shell. The fine solve
            # replaces [left, right), including the overlap on both sides.
            left, right = a-g, b+g
            coarse_right = right-(width-1)
            full_face = jnp.arange(n-width+2)
            full_face += jnp.where(full_face > a, width-1, 0)
            coarse_cell = index-jnp.clip(index-a, 0, width-1)
            xc = x[full_face]
            core = span(U, a, width)
            merged = core.sum(0)
            if gravity[0]:
                # Preserve gas energy in the proxy cell despite its different potential.
                phi = potential(span(centers(x, geometry), a, width), *gravity)
                merged = merged.at[2].add(merged[0]*potential(centers(xc, geometry)[a], *gravity)-core[:, 0]@phi)
            coarse = U[full_face[:-1]].at[a].set(merged)
            coarse_probes = fine_probes = None
            if probes is not None:
                coarse_probes = probes-jnp.clip(probes-a, 0, width-1)
                fine_probes = jnp.clip(probes-left+g, g, g+size)
            pred, flux, impulse, loss, heat, change, good, sources, measured = _split_step(
                coarse, xc, xn[full_face], dt, src[full_face[:-1]], cooling, transport, gravity, reservoir,
                coarse_probes, geometry=geometry)
            outer = (index < left) | (index >= right)
            outer_change = jnp.where(outer, change[:, coarse_cell], 0.)
            outer_peak = outer_change.max(1)
            good &= outer_peak.max() <= thermal_limit
            coarse_flux = cuts(flux, heat, left, coarse_right)

            # Interpolate guard states and face positions along the same
            # trajectory as the predictor, from tau = 0 to tau = dt.
            guards = jnp.stack([left-g+jnp.arange(g), coarse_right+jnp.arange(g)])
            old, new = coarse[guards], pred[guards]
            xf = span(x, left-g, size+2*g+1)
            wf = (span(xn, left-g, size+2*g+1)-xf)/dt

            # A tube's cell volume varies nonlinearly along the predictor.
            # Interpolate densities in the guards to preserve uniform gas.
            if geometry is not None:
                old = old/volumes(xc, geometry)[guards, None]
                new = new/volumes(xn[full_face], geometry)[guards, None]
                outer_guards = jnp.stack([jnp.arange(g), g+size+jnp.arange(g)])

            def substep(s):
                ghost = old+(s.tau/dt)*(new-old)
                start = xf+s.tau*wf
                if geometry is not None:
                    ghost *= volumes(start, geometry)[outer_guards, None]
                full = jnp.concatenate((ghost[0], s.U, ghost[1]))
                wave = wave_limits(primitives(full, start, gravity, geometry), start, wf, cfl).min()
                h = s.fraction*jnp.minimum(dt-s.tau, jnp.minimum(s.caps.min(), wave))
                end = xf+(s.tau+h)*wf
                updated, flux, impulse, loss, heat, change, ok, thermal, integrals = _split_step(
                    full, start, end, h, 0., cooling, transport, gravity, None, fine_probes, geometry=geometry)
                # Discard the guards. Only accepted steps advance the history index.
                updated, loss, change = updated[g:-g], loss[g:-g], change[:, g:-g]
                ok &= (change.max() <= thermal_limit) & (s.tau+h > s.tau)
                buf = s.rows
                if buf is not None:
                    buf = record(buf, used+s.steps, t+(s.tau+h), h, 1, updated, end[g:-g],
                                 loss, cooling, gravity, reference, left, geometry=geometry)
                take = Patch(tau=s.tau+h, U=updated, rad=s.rad+loss, flux=s.flux+cuts(flux, heat, g, g+size),
                             impulse=s.impulse+impulse[g:-g].sum(), peaks=jnp.maximum(s.peaks, change.max(1)),
                             caps=target*h/change.max(0), steps=s.steps+1, retries=s.retries, fraction=1.,
                             rows=buf, sources=s.sources+thermal[g:-g] if observe else None,
                             probes=None if probes is None else s.probes+integrals)
                retry = s._replace(retries=s.retries+1, fraction=s.fraction*.5, rows=buf)
                return jax.lax.cond(ok, lambda: take, lambda: retry)

            patch = Patch(tau=0., U=span(U, left, size), rad=jnp.zeros(size), flux=jnp.zeros((2, 4)),
                          impulse=0., peaks=jnp.zeros(2), caps=span(state.caps, left, size),
                          steps=0, retries=0, fraction=1., rows=rows, sources=jnp.zeros((size, 3)) if observe else None,
                          probes=None if probes is None else jnp.zeros_like(measured))
            fine = jax.lax.while_loop(
                lambda s: good & (s.tau < dt) & (s.fraction > 2.**-20), substep, patch)

            # Replace the predictor flux at each cut by the fine time integral.
            # An outward excess leaves the left neighbor and enters the right.
            delta = fine.flux-coarse_flux
            pred = pred.at[left-1].add(-delta[0]).at[coarse_right].add(delta[1])
            final = jax.lax.dynamic_update_slice_in_dim(pred[coarse_cell], fine.U, left, axis=0)
            losses = jax.lax.dynamic_update_slice_in_dim(loss[coarse_cell], fine.rad, left, axis=0)
            cap = target*dt/outer_change.max(0)
            cap = jax.lax.dynamic_update_slice_in_dim(cap, fine.caps, left, axis=0)
            push = jnp.where(outer, impulse[coarse_cell], 0.).sum()+fine.impulse
            ok = good & (fine.tau == dt) & valid(primitives(final, xn, gravity, geometry))
            peak = jnp.maximum(outer_peak, fine.peaks)
            if observe:
                sources = jax.lax.dynamic_update_slice_in_dim(sources[coarse_cell], fine.sources, left, axis=0)
            if probes is not None:
                # Reflux replaces both bounding faces as well as the patch interior.
                measured = jnp.where(((probes >= left) & (probes <= right))[:, None], fine.probes, measured)
            return StepResult(U=final, loss=losses, outward=flux[-1]-flux[0], impulse=push,
                              peaks=peak, caps=cap, substeps=fine.steps, retries=fine.retries,
                              ok=ok, rows=fine.rows, inner_flux=flux[0], sources=sources if observe else None,
                              budgets=face_budgets(state.budgets, source_end, flux, heat), probes=measured)

        result = jax.lax.cond(local, subcycle, single) if can_subcycle else single()
        if result.x is not None:
            xn = result.x
        ok = result.ok & ((t+dt > t) & (result.peaks.max() <= thermal_limit))
        track = None
        if observe:
            # Only the ambient part of the inner flux advances the mass labels.
            inner = result.inner_flux
            track = observe(state.track, t+dt, dt, xn, result.U, inner[3]-inner[0], result.sources)
        moving = None
        if probes is not None:
            moving = budgets.advance(state.moving, xn, result.U[:, :4], result.loss, result.probes,
                                     source_end, gravity, cooling, reference, geometry=geometry,
                                     **stirred.shell_options(result.U, xn, turbulence, geometry))
        take = State(t=t+dt, x=xn, U=result.U, rad=state.rad+result.loss, out=state.out+result.outward,
                     force=state.force+result.impulse, steps=state.steps+1, substeps=state.substeps+result.substeps,
                     retries=state.retries+result.retries, peaks=jnp.maximum(state.peaks, result.peaks),
                     caps=result.caps, fraction=1., track=track, budgets=result.budgets, moving=moving)
        # A failed synchronization rolls back both levels and retries on one clock.
        retry = state._replace(retries=state.retries+result.retries+1, fraction=state.fraction*.5)
        rows = result.rows
        if rows is not None:
            rows = record(rows, used+result.substeps, t+dt, dt, 0, result.U, xn, result.loss,
                          cooling, gravity, reference, source_end=source_end, geometry=geometry)
        used += jnp.where(ok, result.substeps+1, 0)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used

    return step
