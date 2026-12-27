"""Graded radial mesh and continuous tracking of the radiative shell."""

from functools import partial

import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from .material_shell import motion as material_motion, recover_spacing
from .outer_contact import propose as fit_contact
from .outer_contact import propose_inner as fit_inner
from .physics import COLD, GAMMA
from .radial import centers, volumes


def tracer_contact(x, fraction, xp=np, *, geometry=None):
    """Outermost downward crossing of half wind by mass."""
    crossing = (fraction[:-1] >= .5) & (fraction[1:] < .5)
    i = xp.where(crossing, xp.arange(len(crossing)), -1).max()
    r = centers(x, geometry=geometry)
    jump = xp.where(i >= 0, fraction[i]-fraction[i+1], 1.)
    return xp.where(i >= 0, r[i]+(r[i+1]-r[i])*(fraction[i]-.5)/jump, xp.nan)


def stationary(t, x, q, *, pturb=0.):
    return jnp.zeros_like(x), jnp.inf, lambda dt: x


def grid(n, rin, rsrc, rout, profile, cooling, inflow_cells, fixed, off, *, precursor_cells=0):
    """Keep source faces fixed. Each exterior mesh starts at exactly R_star."""
    rc = focus = None
    if inflow_cells:
        rc, focus = inflow_focus(profile, rin, rout, cooling, inflow_cells)
    if off:
        x = jnp.geomspace(rin, rout, n+1)
        return (x if focus is None else focus(x)), rc, None

    # Resolve the supersonic sink even when the inflow cools inside the source.
    extra = n//8 if rc is not None and rc <= rsrc else 0
    ns = n//4 + extra if profile else max(2, n//32)
    spacing = jnp.geomspace if profile else jnp.linspace
    source = spacing(rin, rsrc, ns+1).at[-1].set(rsrc)
    if extra:
        source = focus(source, fraction_limit=extra/ns)
        focus = None

    if fixed:
        x = jnp.concatenate((source[:-1], spacing(rsrc, rout, n-ns+1)))
        return (x if focus is None else focus(x, ns)), rc, None

    # Reserve a finite interval for the free wind on launch and recollapse.
    start = rsrc + .05*min(rsrc, rout-rsrc)
    x = graded(source, start, rout, n)
    if precursor_cells and focus is not None:
        focus = partial(focus, protect=n//2+shell_cells(n)[0])
    return (x if focus is None else focus(x, n//2)), rc, focus


def spacing_at_contact(c, rsrc, rout, inner, outer, xp=jnp):
    # Keep the same width on both sides, even when the bubble is small.
    return xp.minimum(xp.minimum(.1*c, .8*(c-rsrc))/inner, .04*(rout-c)/outer)


def graded(source, c, rout, n, *, spacing=None):
    """Join the contact to each boundary, optionally refining a thin shell."""
    k, ns = n//2, len(source)-1
    coarse = spacing_at_contact(c, source[-1], rout, k-ns, n-k)
    h = coarse if spacing is None else jnp.minimum(coarse, spacing)

    def stretch(z):
        if spacing is None:
            return z**4
        # As the desired width falls, delay stretching to leave more of
        # the cells next to the contact close to the requested width.
        ratio = (h/coarse)**2
        return z**4*(ratio+(1.-ratio)*z**2)

    left = jnp.arange(k-ns-1, 0, -1)
    right = jnp.arange(n-k)
    inner = h*left + (c-source[-1]-h*(k-ns))*stretch(left/(k-ns))
    outer = h*right + (rout-c-h*(n-k))*stretch(right/(n-k))
    return jnp.concatenate((source, c-inner, c+outer, jnp.array([rout])))


def follow_contact(x, q, start, *, geometry=None):
    """Advect the half-wind surface and damp the position error in two cell crossings."""
    k = len(q)//2
    r = centers(x, geometry=geometry)
    contact = tracer_contact(x, q[:, 3], jnp, geometry=geometry)
    target = jnp.where(jnp.isfinite(contact), jnp.maximum(contact, start), start)
    velocity = jnp.interp(target, r, q[:, 1])
    sound = jnp.sqrt(GAMMA*jnp.interp(target, r, q[:, 2]/q[:, 0]))
    signal = abs(velocity) + sound
    tau = 2*(x[k+1]-x[k])/signal
    drift = jnp.clip((target-x[k])/tau, -signal, signal)
    return jnp.where(contact > start, velocity, 0.) + drift, signal, tau


def inflow_focus(profile, rin, rout, cooling, cells):
    """Add a fixed radial concentration where the undisturbed inflow first cools."""
    cut = cooling.cutoff

    def crossing(r):
        rho, _, p = profile(r)
        return p/rho - (1+1.e-8)*cut

    if crossing(rin) > 0:
        return None, None
    rc = brentq(crossing, rin, rout)
    rho, v, _ = profile(rc)
    length = abs(v)*cut/((GAMMA-1)*rho*cooling.rate[0])

    # Cover the displaced front as well as its initial position. Taper both wings.
    h = length/(rc*cells)
    lo, hi = np.log([.94, 1.22])
    # Leave half a core width in log radius for the inner taper.
    inner_wing = rc*np.exp(lo-.5*(hi-lo))
    wing = np.geomspace(1.e-5, .5, 32)
    y = np.r_[lo-wing[::-1], lo, hi, hi+wing]
    density = 1/(h+.15*np.maximum(0., np.maximum(lo-y, y-hi)))
    count = np.r_[0., np.cumsum(np.diff(y)*.5*(density[1:]+density[:-1]))]
    knots, count = jnp.asarray(rc*np.exp(y)), jnp.asarray(count)

    def focus(x, start=0, fraction_limit=.6, *, protect=0):
        if protect:
            # The inflow monitor can pull the future outer shell face past
            # the shock. Preserve the grading up to the inner taper.
            first = jnp.minimum(protect, jnp.searchsorted(x, inner_wing)-1)
            reserved = jnp.maximum(first-start, 0)
            start += reserved
        # Integrate both monitors on their union so a coarse cell can span the front.
        index = jnp.arange(len(x), dtype=float)
        radii = jnp.sort(jnp.concatenate((x, knots)))
        base = jnp.interp(radii, x, index)
        first = jnp.interp(x[start], knots, count)
        extra = jnp.interp(radii, knots, count) - first
        total = jnp.interp(x[-1], knots, count) - first
        budget = index[-1]-start
        if protect:
            # Retain the original inflow allowance. Ramp up the fraction of
            # cells taken from the remaining grid to avoid a width jump.
            ramp = reserved/4
            z = jnp.clip(base-start, 0., ramp)
            removed = base-start-z+.5*z*z/jnp.maximum(ramp, 1.e-30)
            share = removed/jnp.maximum(budget-.5*ramp, 1.)
            allocated = jnp.minimum(fraction_limit*(budget+reserved), total)
            target = base + allocated*(extra/jnp.maximum(total, 1.e-30)-share)
        else:
            fraction = jnp.minimum(fraction_limit, total/jnp.maximum(budget, 1.))
            target = start + (1-fraction)*(base-start) + fraction*budget*extra/jnp.maximum(total, 1.e-30)
        result = jnp.interp(index, target, radii)
        return jnp.where((index > start) & (index < index[-1]) & (total > 0), result, x)

    return rc, focus


def shell_bounds(q, rho0, cutoff, start=0, xp=jnp, *, pturb=0.):
    """Swept gas, cold interval [a, b) around peak compression, and shock face."""
    rho, _, pressure, wind = q.T
    index = xp.arange(len(q))
    swept = (index >= start) & (rho > 1.1*rho0) & (wind < .5)
    shock = xp.where(swept, index+1, 0).max()
    # Locate the shell in swept gas, then include its contiguous cold wind side.
    # The material contact can lie inside the shell, far from its temperature drop.
    cold = (index >= start) & (rho > 4.1*rho0) & ((pressure-pturb)/rho < COLD*cutoff)
    seed = cold & swept
    peak = xp.where(seed, rho/rho0, 0.).argmax()
    a = xp.where((index < peak) & ~cold, index+1, 0).max()
    b = xp.where((index > peak) & ~cold, index, shock).min()
    return swept, a, xp.where(seed[peak], b, 0), shock


def has_inner_edge(T, cold, a, b):
    """A compressed cold band with a hot inner neighbor and room outside."""
    return (a > 0) & (a < b) & (b < len(T)) & (T[a-1] >= cold)


def field_length(i, formed, target, r, p, v, T, cooling, transport, xp=jnp):
    """Balance conduction against cooling just above the temperature cutoff."""
    cut = cooling.cutoff
    # Extrapolate the local pressure to the cooling side of the cutoff.
    edge_p = xp.where(formed, p[i-1], p[i])
    edge_rho = edge_p/cut
    kappa = transport.background(cut, edge_rho, v[i], target, xp=xp)
    sp = transport.spitzer*cut**2.5
    if transport.saturation:
        grad = abs((T[i-1]-T[i])/(r[i]-r[i-1]))
        sp /= 1 + sp*grad/transport.limit(edge_rho, cut)
    kappa += sp
    return xp.sqrt(kappa*cut**3/cooling.rate[0])/edge_p


def field_spacing(coarse, field, field_cells, active=True, approach=0., xp=jnp):
    """Keep the coarse spacing until the local Field length calls for refinement."""
    return xp.where(active & (field > 0),
                    xp.minimum(coarse, xp.maximum(field/field_cells, coarse*approach)), coarse)


def shell_thickness(x, rho, selected, radius, pressure, cut, *, geometry=None):
    """Thin-shell width if the selected mass cools to the cutoff at fixed P."""
    mass = jnp.sum(jnp.where(selected, rho*volumes(x, geometry), 0.))
    area = 4*jnp.pi*radius**2 if geometry is None else geometry.area(radius, jnp)
    return mass/(area*(pressure/cut))


def cooling_scales(rho, v, T, shock, cooling, xp=jnp):
    """Cooling time and distance traveled in the shock frame by mass conservation."""
    tcool = T/((GAMMA-1)*rho*cooling.rate_at(T, xp))
    u = xp.minimum(shock+2, len(rho)-1)
    relative = abs(v-v[u])*rho[u]/xp.maximum(rho-rho[u], .1*rho[u])
    return tcool, relative*tcool


def shell_cells(n):
    """Cells between the shell faces, to the end of the fine band, and in the cooling layer."""
    gap, band = n//10, n//4
    return gap, band, band-gap-n//32  # Keep a buffer ahead of the shock.


def layer_spacing(x, r, cold_out, shock, h, local, budget, cooling_cells, xp=jnp):
    """Widths requested between the outer cold edge and the shock."""
    # Even a very long cooling length must leave cells across a hot shocked layer.
    max_width = 2*(x[shock]-x[cold_out])/budget
    # Start at the cold edge. Limit how quickly spacing increases away from it.
    return xp.maximum(h, xp.minimum(xp.minimum(local, max_width), h+2.5*(r-x[cold_out])/cooling_cells))


def precursor_scale(x, q, swept, cold_out, diffusivity, xp=jnp, *, geometry=None):
    """Find the outermost swept shock and estimate its upstream thermal length."""
    rho, v, p, wind = q.T
    i = xp.arange(2, len(q)-2)
    dv = -xp.diff(v)
    drop = dv[1:-2]  # across face i
    peak = (drop > dv[:-3]) & (drop >= dv[2:-1])
    connected = (drop > 0) & (p[1:-3] > p[2:-2])
    ambient = swept[1:-3] & (wind[2:-2] < .5) & (wind[:-4] < .5) & (wind[4:] < .5)
    keep = (i >= cold_out) & ambient & peak & connected & (rho[1:-3] > rho[2:-2])

    # Like the parcel diagnostic, reject gradual compression and require a
    # supersonic to subsonic transition in the shock frame, even at stall.
    # Use fixed samples at i-2 and i+2 for the mesh update.
    jump = v[:-4]-v[4:]
    drho = rho[:-4]-rho[4:]
    sound = xp.sqrt(GAMMA*p/rho)
    sharp = (drop > .025*sound[4:]) & (drop > .3*jump)
    sonic = (drho > 0) & (rho[:-4]*jump > drho*sound[4:]) & (rho[4:]*jump < drho*sound[:-4])
    valid = keep & sharp & sonic
    # A stronger, separate shell compression can trail the shock. Group
    # overlapping stencils and peaks along a continuous precursor ramp.
    outer = xp.where(valid, i, 0).max()
    inner = xp.where((i < outer) & ~connected, i, 0).max()
    k = xp.where(valid & ((i > inner) | (i > outer-5)), jump, 0.).argmax()
    j, pre = k+2, k+4

    # Mass conservation gives the speed relative to cell pre. Sample farther
    # ahead on fine meshes without ever interpolating through a coarse jump.
    floor = xp.maximum(sound[pre], 1.e-30)
    incoming = rho[k]*jump[k]/xp.where(valid[k], drho[k], 1.)
    thermal = (GAMMA-1)*diffusivity
    trial = thermal/xp.maximum(incoming, floor)
    r = centers(x, geometry=geometry)
    upstream = xp.interp(xp.maximum(x[j]+5*trial, r[pre]), r, v)
    relative = xp.maximum(incoming+(v[pre]-upstream), floor)
    return j, thermal/relative, relative, valid[k]


def precursor_grid(x, r, cold_out, front, h, local, cooling_cells, length, cells,
                   second_face, xp=jnp):
    """Grade from the shell tracking face to both sides of the measured jump."""
    n = len(r)
    gap, band, _ = shell_cells(n)
    # Keep the same cooling-layer budget for different precursor targets.
    # Reserve the other half for the thermal precursor and postshock gas.
    budget = (band-gap)//2
    m = xp.arange(n-n//2-gap+1)
    width = length/cells
    # The tracking face x[n//2+gap] can lie on either side of the cold
    # edge. Keep shell spacing until both are passed, and anchor the fine
    # band to the measured jump in physical radius.
    start = xp.maximum(cold_out, n//2+gap)
    # Leave at least one cell for a fractional crossing of the band edge.
    behind = xp.maximum(1.25*cells, cells+1)
    # A retreating shock moves into the cooling layer during one mesh
    # response time. Add up to one length behind it, preserving as much
    # room ahead and at least half the gap left to the shell.
    inner_edge = xp.maximum(second_face, x[cold_out])
    spare = .5*((x[front]-inner_edge)/width-behind)
    reserve = .5*(band-gap-budget)-behind
    # Near the outer boundary, only add padding if the exterior can
    # still fit even when the cooling layer uses none of its budget.
    outside = (x[-1]-x[front])/width-(len(m)-1-behind)
    behind += xp.clip(xp.minimum(spare, xp.minimum(reserve, outside)), 0., cells)
    end = x[front]-behind*width
    spacing = layer_spacing(x, r, start, front, h, local, budget, cooling_cells, xp)
    spacing = xp.minimum(spacing, width+.15*xp.maximum(end-r, 0.))
    # Integrate right up to the band, even when it cuts through a cell.
    edges = xp.clip(x, second_face, xp.maximum(second_face, end))
    count = xp.cumsum(xp.diff(edges)/spacing)
    # Spend any shortfall in the middle, preserving the two end spacings.
    z = xp.minimum(m/budget, 1.)
    goal = m+xp.maximum(count[-1]-budget, 0.)*z*z*(3-2*z)
    cell = xp.minimum(xp.searchsorted(count, goal, side='right'), n-1)
    rad = edges[cell+1]-(count[cell]-goal)*spacing[cell]
    used = xp.minimum(count[-1], budget)
    y = xp.where(m < used, rad, x[front]+(m-used-behind)*width)
    room = x[-1]-y[-1]
    wing = (xp.maximum(m+gap-band, 0.)/(n-n//2-band))**4
    fits = (room > 0) & (end > inner_edge)
    grid = xp.concatenate((xp.asarray(second_face)[None], (y+room*wing)[1:-1], x[-1:]))
    return grid, fits, count[-1] > budget


def redistribute(x0, rsrc, cooling, transport, ambient, field_cells, cooling_cells, focus=None,
                 *, precursor_cells=0, launch_radius=None, shell_target=0., outer_contact=False,
                 inner_contact=False, material_shell=False, gravity=None, geometry=None):
    """Follow the wind tracer until a radiative shell exposes its inner edge."""
    n = len(x0)-1
    k, ns = n//2, int(jnp.count_nonzero(x0 < rsrc))
    index = jnp.arange(n)
    start = x0[k] if launch_radius is None else launch_radius
    rout = x0[-1]

    if inner_contact and geometry is not None:
        raise ValueError("inner_contact requires a spherical single-phase wind")
    if inner_contact and not outer_contact:
        raise ValueError("inner_contact requires outer_contact")
    if material_shell and geometry is not None:
        raise ValueError("material_shell requires a spherical single-phase wind")
    if material_shell and (outer_contact or shell_target < 4 or field_cells or gravity is None
                           or cooling is None or transport is not None or focus is not None):
        raise ValueError("material_shell needs the cooling shell mesh without other contact fits")
    if outer_contact and (shell_target < 4 or field_cells or gravity is None or cooling is None
                          or transport is not None or focus is not None):
        raise ValueError("outer_contact needs the cooling shell mesh and the hydro gravity parameters")

    def motion(t, x, q, *, fitted_face=False, pturb=0.):
        c = x[k]
        bulk, speed, tau = follow_contact(x, q, start, geometry=geometry)
        if field_cells or shell_target:
            bulk, speed, tau, desired, second, formed, focus_start, precursor = shell_motion(
                t, x, q, bulk, speed, pturb)
        else:
            desired = graded(x[:ns+1], c, rout, n)
            second, formed, focus_start = 0., False, k
        if focus is not None:
            desired = focus(desired, focus_start)
        if outer_contact:
            ref = ambient(centers(x, geometry)) if callable(ambient) else ambient
            _, a, b, shock = shell_bounds(q, ref, cooling.cutoff, ns, pturb=pturb)
            options = dict(by_radius=True) if inner_contact else {}
            fit = fit_contact(x, q, desired, a, b, shock, cooling.cutoff, gravity,
                              geometry=geometry, pturb=pturb, **options)
            if inner_contact:
                inside_fit = fit_inner(x, q, desired, fit, a, cooling.cutoff, gravity,
                                       outer=b, shocked=shock, pturb=pturb)
                contacts = jnp.stack((inside_fit.selected(), fit.selected()))
            if fitted_face:
                return contacts if inner_contact else jnp.where(fit.weight[fit.face] > 0., fit.face, -1)
            desired = inside_fit.target if inner_contact else fit.target

        # Stretch each side with the contact. Relax the spacing independently.
        # A timestep <= tau prevents the central face crossing either buffer.
        bulk = jnp.clip(bulk, (start-c)/tau, (.5*(rout+c)-c)/tau)
        stretch = jnp.minimum((x-rsrc)/(c-rsrc), (rout-x)/(rout-c))
        relax = jnp.where(formed & (x > c), tau/8, tau)
        adjust = jnp.clip((desired-x)/relax, -1.5*speed, 1.5*speed)
        w = stretch*bulk + second
        if precursor_cells:
            # A shock retreating toward an expanding shell can cross the
            # mesh faster than the gas enters the shock. Use the shorter
            # crossing time, keeping the physical precursor length fixed.
            front, thermal, incoming, use = precursor
            crossing = jnp.maximum(incoming, abs(q[front+2, 1]-w[front]))
            shock_tau = jnp.where(use, jnp.minimum(tau/8, thermal/crossing), jnp.inf)
            limit = jnp.maximum(1.5*speed, crossing)+abs(desired-x)/tau
            fast = jnp.clip((desired-x)/shock_tau, -limit, limit)
            adjust = jnp.where((x > x[k+gap]) & use, fast, adjust)
        w = jnp.where((x > rsrc) & (x < rout), w + adjust, 0.)
        if outer_contact:
            w = fit.velocity(w)
        if inner_contact:
            w = inside_fit.velocity(w)
        if material_shell:
            ref = ambient(centers(x)) if callable(ambient) else ambient
            _, _, _, shock = shell_bounds(q, ref, cooling.cutoff, ns, pturb=pturb)
            tracer = w[k]
            w, contacts = material_motion(t, x, q, w, rsrc, ref, cooling, gravity, shock,
                                          start=start, tau=tau, pturb=pturb)
            w, contacts = recover_spacing(x, q, tracer, w, contacts, ns, cooling.cutoff)
            if fitted_face:
                return contacts == 1.
        horizon = jnp.where(formed, tau/32, tau/4) if field_cells else tau
        if precursor_cells:
            horizon = jnp.minimum(horizon, .5*shock_tau)
        prediction = w, horizon, lambda dt: x+dt*w
        if inner_contact or material_shell:
            # Hydro updates the speed at each selected face after heating
            # and again after the predictor. Detached contacts pass
            # indices. A material layer passes a weight at every face.
            return (*prediction, contacts)
        return prediction

    if not (field_cells or shell_target):
        return motion

    cut = cooling.cutoff
    cold = COLD*cut
    # Before collapse use a broad band spanning the predicted shock.
    m = jnp.arange(n-k+1)
    gap, band, budget = shell_cells(n)
    ramp = gap/5*jnp.minimum(m/gap, 1.)**5 + jnp.maximum(m-gap, 0.)
    wing = (jnp.maximum(m-band, 0.)/(n-k-band))**4
    inside = jnp.arange(k-ns, 0, -1)
    inner = (inside/(k-ns))**6
    # Leave fine spacing at both ends of the cold shell.
    z = jnp.clip((m[:gap]/gap-.125)/.75, 0., 1.)
    blend = z**4*(35-84*z+70*z**2-20*z**3)
    outer = m[:-gap]

    def cooling_layer(x, r, cold_out, shock, second_face, h, local):
        """Place faces from the outer cold edge to the shock and on to the boundary."""
        layer = (index >= cold_out) & (index < shock)
        spacing = layer_spacing(x, r, cold_out, shock, h, local, budget, cooling_cells)
        # Invert the integral of dr / spacing. Relax the target if the layer fills its budget.
        weight = jnp.where(layer, jnp.diff(x)/spacing, 0.)
        count = jnp.cumsum(weight)
        step = jnp.maximum(1., count[-1]/budget)
        goal = outer*step
        cell = jnp.minimum(jnp.searchsorted(count, goal, side='right'), n-1)
        rad = x[cell+1]-(count[cell]-goal)*spacing[cell]
        ahead = jnp.minimum(.04*(rout-second_face)/(n-k), jnp.where(layer, spacing, h).max())
        y = jnp.where(goal < count[-1], rad, x[shock]+(outer-count[-1]/step)*ahead)-x[cold_out]
        y += (rout-second_face-y[-1])*wing[gap:]
        return second_face+y

    def shell_motion(t, x, q, tracer_speed, signal, pturb):
        rho, v, p, _ = q.T
        T = (p-pturb)/rho
        r = centers(x, geometry=geometry)
        ref = ambient(r) if callable(ambient) else ambient
        swept, cold_in, cold_out, shock = shell_bounds(q, ref, cut, ns, pturb=pturb)
        # Lead the collapse at the density peak, then follow the inner temperature drop.
        compression = rho/ref
        peak = jnp.where(swept & (index < shock-2), compression, 0.).argmax()
        # The outer gas can cool through the threshold while the inner
        # interface still needs Field spacing. Keep following that interface.
        formed = has_inner_edge(T, cold, cold_in, cold_out)
        i = jnp.where(formed, cold_in, peak)
        frac = (T[i-1]-cold)/jnp.maximum(T[i-1]-T[i], 1.e-30)
        target = jnp.where(formed, r[i-1]+(r[i]-r[i-1])*jnp.clip(frac, 0., 1.), r[i])
        c = x[k]

        # The material speed can change sign. Only the relaxation scale is positive.
        sound_floor = jnp.sqrt(cut)
        tcool, length = cooling_scales(rho, v, T, shock, cooling)
        cooling_time = tcool[i]
        active = formed | (swept[peak] & (compression[peak] > 4.1) & (cooling_time < t) & (T[peak] > cold))
        speed = jnp.where(active, jnp.maximum(abs(v[i]), sound_floor), signal)
        # Correct one cell of lag at half the cold isothermal sound speed.
        gain = .5*sound_floor
        error = (target-c)/(x[k+1]-c)
        drift = v[i]+jnp.clip(gain*error, -.45*speed, .45*speed)
        bulk = jnp.where(active, drift, tracer_speed)

        coarse = spacing_at_contact(c, rsrc, rout, k-ns, n-k)
        # Tighten the mesh as the cooling time falls below half a flow time.
        approach = jnp.where(formed, 0., jnp.minimum(1., cooling_time*2*speed/c)**3)
        if shell_target:
            # Lead collapse with the swept mass. Once cold, use only the
            # contiguous dense band. No conductivity enters the width estimate.
            mass_mask = jnp.where(formed, (index >= cold_in) & (index < cold_out), swept)
            pressure = jnp.where(formed, p[i-1], p[i])
            thickness = shell_thickness(x, rho, mass_mask, target, pressure, cut, geometry=geometry)
            h = field_spacing(coarse, thickness, shell_target, active, approach)
            # Keep the tracer anchor and its relaxation time. Moving it to
            # the temperature drop can move the contact into a shock guard.
            desired = graded(x[:ns+1], c, rout, n, spacing=h)
            focus_start = jnp.where(formed, jnp.maximum(k, cold_out), k)
            return tracer_speed, signal, 2*(x[k+1]-c)/signal, desired, 0., False, focus_start, None

        field = field_length(i, formed, target, r, p-pturb, v, T, cooling, transport)
        h = field_spacing(coarse, field, field_cells, active, approach)

        local = length/cooling_cells
        # Before the cold shell forms, sample four cells behind the shock
        # and leave a 35% margin around the measured shocked region.
        initial = local[jnp.maximum(shock-4, 0)]
        fit = 1.35*jnp.maximum(x[shock]-c, 0.)/ramp[band]
        shock_width = jnp.minimum(.04*(rout-c)/(n-k), jnp.maximum(h, jnp.maximum(fit, initial)))
        right = h*m+(shock_width-h)*ramp
        right += (rout-c-right[-1])*wing
        left = h*inside+(c-rsrc-h*(k-ns))*inner

        # Interpolate only across a temperature rise inside the swept gas.
        # Otherwise follow the end of the compressed band, even if a
        # separate shock is farther out.
        last = jnp.maximum(cold_out-1, 0)
        outside = jnp.minimum(cold_out, n-1)
        rise = (cold_out < shock) & (T[outside] >= cold)
        frac = (cold-T[last])/jnp.maximum(T[outside]-T[last], 1.e-30)
        edge = jnp.where(rise, r[last]+(r[outside]-r[last])*jnp.clip(frac, 0., 1.), x[cold_out])
        second_face = x[k+gap]
        # Restore the grading in 0.4% of a local crossing time.
        tau = .004*c/speed
        offset = (edge-second_face)/h
        # Even during collapse the two tracking faces must leave room for the shell.
        closing = jnp.minimum(0., (gap*h-(second_face-c))/(tau/8))
        drift = jnp.clip(v[last]-bulk+gain*offset, jnp.maximum(closing, -.6*speed), .6*speed)

        postshock = cooling_layer(x, r, cold_out, shock, second_face, h, local)
        precursor = None
        focus_start = jnp.minimum(n, jnp.maximum(k+gap, shock+2))
        if precursor_cells:
            front, thermal, relative, found = precursor_scale(
                x, q, swept, cold_out, transport.diffusivity, geometry=geometry)
            refined, fits, _ = precursor_grid(x, r, cold_out, front, h, local, cooling_cells, thermal,
                                              precursor_cells, second_face)
            use = formed & found & fits
            postshock = jnp.where(use, refined, postshock)
            precursor = front, thermal, relative, use
            focus_start = jnp.where(use, k+band, focus_start)
        bridge_h = jnp.minimum(h, (second_face-c)/gap)
        bridge = bridge_h*m[:gap]+(second_face-c-gap*bridge_h)*blend
        resolved = jnp.concatenate((c+bridge, postshock))
        desired = jnp.concatenate((x[:ns], c-left, jnp.where(formed, resolved, c+right)))
        # No inflow focus may displace either shell edge or its cooling layer.
        focus_start = jnp.where(formed, focus_start, k)
        track = jnp.clip(jnp.minimum((x-c)/(second_face-c), (rout-x)/(rout-second_face)), 0., 1.)
        return bulk, speed, tau, desired, jnp.where(formed, track*drift, 0.), formed, focus_start, precursor

    return motion
