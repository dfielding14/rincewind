"""First-order implicit NEI with pressure balance or a finite cloud response."""

import jax
import jax.numpy as jnp

from .. import cascade, cloud_internal
from ..dust.thermal import collisions
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import charge, composition, compression, exchange, internal, irradiance, matter, occupied, pairing, reactions, response
from . import interface_cx as cx


def weights(mass, model):
    """Weight errors in tenuous streams. Every skin gets its whole stream's weight."""
    if not model.cloud_trace:
        return (mass > 0.).astype(float)
    layer = matter.streams(mass[:, 1:], model.layers)
    stream = jnp.broadcast_to(layer.sum(-1, keepdims=True), layer.shape)
    ratio = matter.flatten(stream)/(mass[:, :1]*model.cloud_trace)
    return jnp.column_stack((jnp.ones(len(mass)), jnp.minimum(1., ratio)))


def _mix(x, r):
    """Anderson acceleration per layer. Drop nearly dependent directions."""
    def dot(a, b):
        return jnp.sum(a*b, axis=1, keepdims=True)

    guess = x[0]+r[0]
    basis = []
    for i in range(1, len(x)):
        q = r[i]-r[0]
        d = x[i]-x[0]+q
        noise = 1.e-8*(dot(q, q)+dot(r[0], r[0])) + 1.e-50
        for z, b, size in basis:
            step = dot(q, z)/size
            q, d = q-step*z, d-step*b
        size = jnp.where(dot(q, q) > noise, dot(q, q), jnp.inf)
        basis.append((q, d, size))
        guess -= jnp.clip(dot(q, r[0])/size, -30., 30.)*d
    return guess


def _slope(net, i, ne, y):
    """Positive part of the fixed-population thermal loss slope [erg/g/s per ln T]."""
    def diff(table):
        return table[i+1]-table[i]

    # Radiative capture releases stored binding. Impact stores thermal energy.
    bound = net.binding
    d = diff(net.power)*net.weight
    d += diff(net.impact)*(jnp.roll(bound, -1)-bound)
    d += diff(net.alpha)*(jnp.roll(bound, 1)-bound)
    slope = ne*(d*y).sum(1)/(jnp.log(10.)*diff(net.logT))
    return jnp.maximum(0., slope)


def solve(p, opt, g, chords, a, extra, dt, stars, flux, stored, *, rate=None, graphite=None):
    """Close the charge, thermal energy and photon equations at the end of dt.

    Each sweep uses the trial populations, electron density, T and cloud radii.
    The energy ledger uses that sweep directly. Approximate local slopes affect
    only the next guess. A failed solve triggers the usual time step retry.
    """
    net, model, grains = p.plasma, opt.medium, p.medium.grains
    m = a.mass.ravel()
    safe = jnp.where(m > 0., m, 1.)
    x0 = matter.fractions(net, a)
    T0 = matter.thermal(net, a, x0)[1].ravel()
    x0 = x0.reshape(len(m), -1)
    variable = composition.variable(p)
    total = x0 @ net.members if variable else 1.
    particles = net.weight+net.electrons
    cold = jnp.broadcast_to(jnp.arange(a.mass.shape[1]) > 0, a.mass.shape).ravel()
    cv = K_B/(GAMMA-1.)*jnp.where(cold, GAMMA, 1.)
    floor = jnp.where(cold, model.cloud_floor, opt.temperature_floor)
    lower = jnp.log(floor/T0)
    scale = jnp.sqrt(net.weight/net.weight[0])+1.e-20
    weight = weights(a.mass, model).ravel()
    incident = jnp.concatenate((flux[:, None], extra.flux), 1).reshape(len(m), -1)
    down = survive = None
    if graphite is not None:
        down = graphite.down.reshape(x0.shape)
        sink = graphite.sink.reshape(x0.shape)
        survive = 1./(1.+dt*sink)

    if rate is not None:
        cv = K_B/(GAMMA-1.)*(1.+(GAMMA-1.)*rate.fraction)
    elif model.internal is not None:
        k = internal.phase(extra.cloud_K).ravel()/safe
        cp = GAMMA/(GAMMA-1.)
        confining = a.pressure.ravel() + a.density.ravel()*(GAMMA-1.)*k
        bound = cloud_internal.lower(k, cp*confining/a.density.ravel())

    delayed = model.displacement and rate is not None
    if model.displacement and not delayed:
        # a.heat can include deferred launch or interface energy.
        # Recover the original heat and enthalpy from the initial pressures.
        base = (cv/K_B)*a.pressure.ravel()/a.density.ravel()
        h0 = (a.pressure[:, :1]/(occupied.BETA*a.density)).ravel()
        lower_h = None if model.internal is None else bound
        if model.turbulence is not None:
            motions = internal.support(extra, a.mass).ravel()/safe
            h0 = (a.pressure/(occupied.BETA*a.density)).ravel()+GAMMA*motions
            lower_h = cloud_internal.lower(motions, h0)

    def trial(x, light):
        y = x[:, :-1]/scale
        T = T0*jnp.exp(x[:, -1])
        theta = K_B*T*(y @ particles)
        if delayed:
            ratio = compression.trial(rate, a, theta/(GAMMA-1.))[2]
            rho = a.density.ravel()/ratio
        elif model.displacement:
            ratio, h = occupied.trial(a.mass, h0, theta/occupied.BETA, lower_h)
            expansion, mean = occupied.factors(ratio)
            rho = a.density.ravel()*ratio*h0/h
        else:
            if rate is not None:
                ratio = response.trial(rate, a, theta/(GAMMA-1.))[2]
                local = a.density.ravel()/ratio
            elif model.internal is None:
                local = a.pressure.ravel()/theta
            else:
                local = cp*confining/cloud_internal.equilibrium(cp*theta, bound)
            rho = jnp.where(cold, local, a.density.ravel())
        ne = rho*(y @ net.electrons)
        b = a._replace(density=rho.reshape(a.mass.shape),
                       pressure=(rho*theta).reshape(a.mass.shape))
        at = charge.interval(net.logT, T)
        optics = irradiance.optics(p, model, b, extra)
        motion = extra
        if model.line_width is not None and model.internal is not None:
            ratio = matter.streams((b.density/a.density)[:, 1:], model.layers)
            motion = extra._replace(cloud_K=extra.cloud_K*ratio**(GAMMA-1.))
        other = None
        if net.exchange is not None:
            other = exchange.reactions(net.exchange, rho[:, None]*(y*net.weight), at)
            prompt = m/rho*other[2]
            frequency = other[0]+other[1]
        if down is not None:
            other = (0., down) if other is None else (other[0], other[1]+down)
        if extra.cx_rate is not None and model.beam is None:
            if delayed and model.turbulence is not None:
                KL = cascade.adiabatic(extra.KL, b.density[:, 0]/a.density[:, 0])
                motion = motion._replace(KL=KL)
            surface = cx.source(p, model.layers, b, motion, dt, x0, y, ne, T, at, other, survive, light)
            motion = motion._replace(cx_rate=surface.rates)
        field = irradiance.field(p, opt, g, chords, b, motion, optics, dt, stars, stored,
                                 y, ne, at, incident=light)
        if net.exchange is not None:
            field = field._replace(lost=field.lost+prompt)
        rates = charge.photo(net, field.flux)
        pair = None
        if model.molecular is not None:
            molecules = pairing.rates(p, model.molecular, b, y, ne, T, field.h2)
            pair = molecules[0], sum(molecules[1:4])
        z = charge.advance(net, x0, ne, at, rates, dt, other,
                           depleted=variable, survive=survive, pair=pair)
        if extra.cx_rate is not None and model.beam is None:
            z, moved, cx_error = cx.finish(
                p, opt, a.mass, dt, surface, x0, y, z, rates, survive, weight, pair)
            field = field._replace(cx=(surface.rates, surface.geometry))
        impulse = dt*field.force.reshape(a.mass.shape)
        v = reactions._midpoint(model.layers, a.mass, a.velocity, impulse)
        if pair is not None:
            events, escape, offset, h2_slope = pairing.radiation(
                model.molecular, m*net.weight[-1], y, z, molecules, field.h2, v.ravel())
            field = field._replace(lost=field.lost+escape, h2=events)
        radiant = dt*(field.absorbed-field.lost-field.force*v.ravel())
        if field.cx is not None:
            radiant += dt*moved*(net.binding[1]/net.weight[1])
        slope = dt*_slope(net, at[0], ne, z)
        if pair is not None:
            slope += dt*h2_slope/safe
        if grains is not None:
            states = z.reshape(*a.mass.shape, -1)
            bands = field.flux.reshape(*a.mass.shape, -1)
            _, ir = reactions._infrared(p, b, states, field, v, bands, extra, dt, 0., graphite)
            radiant -= ir.ravel()
            solids = matter.unpack(net, a.material, grains)[1]
            power = collisions(grains, solids, ne.reshape(a.mass.shape),
                               composition.hydrogen(p, b.density, states), T.reshape(a.mass.shape))
            slope += jnp.minimum(dt*power, (4.+grains.ir_beta)*ir).ravel()/safe

        heat = (a.heat.ravel()+radiant)/safe - (z-x0) @ net.binding
        target = cv*T*(z @ particles)
        capacity = target
        if delayed:
            thermal = K_B/(GAMMA-1.)*T*(z @ particles)
            target, capacity, _ = compression.trial(rate, a, thermal)
            balance = jnp.maximum(floor/T - 1., (heat-target)/capacity)
        elif model.displacement:
            thermal = (K_B/occupied.BETA)*T*(z @ particles)
            h = thermal if lower_h is None else cloud_internal.equilibrium(thermal, expansion*lower_h)
            target = base+(h-expansion*h0)/mean
            capacity = thermal/(mean*(GAMMA-(GAMMA-1.)*thermal/h))
            balance = jnp.maximum(floor/T - 1., (heat-target)/capacity)
        elif rate is not None:
            thermal = K_B/(GAMMA-1.)*T*(z @ particles)
            target, capacity, _ = response.trial(rate, a, thermal)
            balance = jnp.maximum(floor/T - 1., (heat-target)/capacity)
        elif model.internal is not None:
            thermal = target
            heat += GAMMA*k
            target = cloud_internal.equilibrium(thermal, bound)
            capacity = thermal/(GAMMA-(GAMMA-1.)*thermal/target)
            balance = jnp.maximum(floor/T - 1., (heat-target)/capacity)
        else:
            balance = jnp.maximum(floor/T, heat/target)-1.
        # Correct the temperature guess for the new ions at fixed radiation.
        # Bound the energy mismatch incurred by depositing the original sweep.
        absorbed = (field.flux*net.photon) @ net.sigma.T
        emitted = ne[:, None]*charge.linear(net.power, at)
        delta = dt*(z-y)*net.weight
        correction = (delta*(absorbed-emitted)).sum(1)
        dose = (abs(delta)*(absorbed+emitted)).sum(1)/capacity
        if pair is not None:
            correction += dt*offset/safe
            dose += dt*abs(offset)/(safe*capacity)
            # Resolve the photon yield even for a small molecular absorber.
            mismatch = abs(z[:, -1]-y[:, -1])/jnp.maximum(z[:, -1], 1.e-20)
            dose = jnp.maximum(dose, jnp.where(molecules[1]+molecules[2] > 0., mismatch, 0.))
        error = jnp.maximum(jnp.maximum(abs(balance), dose), abs(z-y).max(1))
        ions = z-y
        if net.exchange is not None:
            error = jnp.maximum(error, exchange.count_error(x0, y, z, frequency, dt))
            # Exchange conserves free electrons. Resolve its slow drift even
            # when rapid transfer leaves successive populations nearly equal.
            free = rates[0]+2.*rates[1]+ne[:, None]*charge.linear(net.impact-net.alpha, at)
            if down is not None:
                free -= down + sink*(net.electrons > 0.)
            drift = ((z-x0) @ net.electrons - dt*((z*free) @ net.weight))/net.nuclei[0]
            if field.cx is not None:
                drift -= dt*moved/(safe*net.nuclei[0])
            error = jnp.maximum(error, abs(drift))
            # Enforce the common charge equation on H for the next guess.
            shift = drift/(1.+dt*(free[:, 0]-free[:, 1]))
            ions = ions.at[:, 0].add(shift).at[:, 1].add(-shift)
            correction += shift*(net.binding[1]+cv*T*net.weight[1])
        error = jnp.max(weight*error)
        if field.cx is not None:
            error = jnp.maximum(error, cx_error)
        if field.scattering is not None:
            error = jnp.maximum(error, field.scattering.error)
        step = (heat+correction-target)/(capacity+slope)
        dlogT = jnp.maximum(lower-x[:, -1], jnp.clip(step, -1., 1.))
        r = jnp.column_stack((ions*scale, dlogT))
        return z, field, error, b, jnp.where(m[:, None] > 0., r, 0.)

    def repeat(state):
        z, field, _, count, _, x, r = state
        guess = _mix(x, r)
        # An extrapolation can falsely erase neutral opacity in a thick
        # skin. Fall back locally if it leaves less than 5% of the H I
        # from the implicit rate equation. This changes only the guess.
        guess = jnp.where(guess[:, :1] < .05*z[:, :1], x[0]+r[0], guess)
        if model.molecular is not None:
            molecular = z[:, -1]*scale[-1]
            guess = guess.at[:, -2].set(
                jnp.where(guess[:, -2] < .05*molecular, molecular, guess[:, -2]))
        if field.cx is not None:
            # Adding the iterate and residual can erase trace H I.
            neutral = z[:, 0]*scale[0]
            guess = guess.at[:, 0].set(jnp.where(guess[:, 0] < .05*neutral, neutral, guess[:, 0]))
        y = jnp.maximum(guess[:, :-1]/scale, 0.)
        amount = (y if survive is None else y/survive) @ net.members
        factor = total/jnp.where(amount > 0., amount, 1.)
        y = jnp.where((amount > 0.)[:, net.element], y*factor[:, net.element], z)
        logT = jnp.clip(guess[:, -1], x[0, :, -1]-1., x[0, :, -1]+1.)
        u = jnp.column_stack((y*scale, jnp.maximum(logT, lower)))
        z, field, error, b, change = trial(u, field.flux)
        return (z, field, error, count+1, b, jnp.concatenate((u[None], x[:-1])),
                jnp.concatenate((change[None], r[:-1])))

    ne = a.density.ravel()*(x0 @ net.electrons)
    guess = charge.advance(net, x0, ne, charge.interval(net.logT, T0),
                           charge.photo(net, incident), dt,
                           None if down is None else (0., down),
                           depleted=variable, survive=survive)
    guess = jnp.where(jnp.any(incident > 0., axis=1, keepdims=True), guess, x0)
    u = jnp.column_stack((guess*scale, jnp.zeros_like(m)))
    z, field, error, b, r = trial(u, incident)
    shape = (4, *u.shape)
    first = (z, field, error, 1, b, jnp.broadcast_to(u, shape), jnp.broadcast_to(r, shape))
    return jax.lax.while_loop(lambda s: (s[2] > opt.field_tol) & (s[3] < 60),
                              repeat, first)[:5]
