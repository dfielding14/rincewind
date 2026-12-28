"""Transonic cooling inflows, in cgs units."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline, PPoly

from ..geometry import Flared, Fluted, Tabulated
from ..inflow import _cold_tube
from ..physics import GAMMA as g
from ..radiation.atoms import K_B
from . import charge, coupling


@jax.jit
def _cie(net, T):
    """Specific pressure and loss per density squared in dark equilibrium."""
    # Electron density multiplies every reaction and cancels in equilibrium.
    at = charge.interval(net.logT, T)
    neutral = jnp.broadcast_to(1.*charge.neutral(net), (len(T), len(net.weight)))
    x = charge.advance(net, neutral, jnp.ones_like(T), at, (0., jnp.zeros_like(neutral)),
                       charge.STEADY)
    electrons = x @ net.electrons
    theta = K_B*T*(net.nuclei.sum()+electrons)
    ions = x*net.weight
    loss = electrons*jnp.sum(ions*charge.linear(net.power, at), axis=1)
    return theta, loss + coupling.neutral_loss(net, at, ions)


def _cooling(net, vc, floor, curve, max_cs2=0.):
    """Tabulate the loss against ln(c_s²/v_c²), preserving both sets of knots."""
    if net.exchange is not None:
        raise ValueError("CIE inflow requires a plasma without charge exchange")
    knots = np.asarray(net.logT)
    if curve is not None:
        T, L = np.asarray(curve, float)
        if (T.ndim != 1 or len(T) < 2 or not np.all(np.diff(T) > 0.)
                or not np.isfinite([T, L]).all() or T[0] <= 0. or np.any(L <= 0.)):
            raise ValueError("Need increasing temperatures and positive finite CIE losses")
        floor = max(floor, T[0])
        knots = np.r_[knots, np.log10(T)]
    low = np.log10(floor)
    high = np.ceil(np.log10(max(3*vc**2, max_cs2)/(g*K_B*float(net.nuclei.sum()))))
    if low >= high:
        raise ValueError("Temperature floor exceeds the outer temperature")
    knots = np.sort(np.r_[low, knots[(knots > low) & (knots < high)], high])
    knots = knots[np.r_[True, np.diff(knots) > 1.e-10]]
    # Fit each smooth interval separately to retain kinks in the input rates.
    counts = np.maximum(3, np.ceil(1000*np.diff(knots)).astype(int))
    edges = np.r_[0, counts.cumsum()]
    grid = np.interp(np.arange(edges[-1]+1), edges, knots)
    theta, loss = map(np.asarray, _cie(net, 10.**grid))
    if curve is not None:
        loss = float(net.nuclei[0])**2 * np.interp(grid, np.log10(T), L)
    if not (np.all(np.diff(theta) > 0.) and np.all(loss > 0.)):
        raise ValueError("Need increasing equilibrium pressure and positive cooling")
    loga = np.log(g*theta/vc**2)
    coeff = [CubicSpline(loga[i:j+1], loss[i:j+1]).c
             for i, j in zip(edges[:-1], edges[1:])]
    rate = PPoly(np.hstack(coeff), loga)
    if rate.roots(extrapolate=False).size:
        raise ValueError("Loss must stay positive between temperature samples")
    return rate


def _joined(x, knots, *, inverse=False):
    """Map each interval by 3t²-2t³. Its zero end slopes smooth area kinks."""
    i = np.searchsorted(knots[1:-1], x)
    lo, width = knots[i], knots[i+1]-knots[i]
    t = np.clip((x-lo)/width, 0., 1.)
    if inverse:
        return lo+width*(.5-np.sin(np.arcsin(1-2*t)/3))
    return lo+width*t*t*(3-2*t), 6*t*(1-t)


def cooling_flow(rin, rout, vc, sonic, plasma, cie_curve=None, *, temperature_floor=1.e4,
                 geometry=None, gravity=None):
    """Return profile(r) = [rho, v, P] and the positive accretion rate [g/s].

    Radii are in cm and circular speed is in cm/s. By default an isothermal
    halo truncates at rout, where the gas has zero Bernoulli parameter. Cooling
    follows the instantaneous collisional equilibrium model in Wind, with
    optional (T [K], loss/n_H² [erg cm³/s]). The pressure counts free
    electrons. Binding energy is excluded from the enthalpy as in CIE.
    Gas reaching the floor or the first curve temperature stays isothermal.
    Use radii from min(rin, sonic) to rout. The solver selects the smaller
    regular sonic slope and requires a subsonic exterior. A nearby outer
    truncation or a steep cooling curve can preclude this branch.
    Supply the same geometry as Wind to solve in a stationary tube.
    The area must increase at the sonic point, away from any joins.

    For spherical flow, gravity may supply potential(r), speed2(r) = dPhi/dlnr
    and speed2_slope(r) = d(speed2)/dlnr for scalar or array radii.
    Give vc at rout. The potential must be attractive and negative, with
    its zero at infinity. The outer Bernoulli parameter remains zero.
    Pass gravity.potential to Wind.
    """
    if not (0. < rin < rout < np.inf and 0. < sonic < rout and 0. < vc < np.inf
            and 0. < temperature_floor < np.inf):
        raise ValueError("Need positive finite radii, speed and floor with rin and sonic below rout")
    xmax = np.log(rout/sonic)
    binding, depth, gradient, max_cs2 = 1+xmax, 1., 0., 0.
    if gravity is not None:
        if geometry is not None:
            raise ValueError("Variable gravity requires spherical geometry")
        if not np.isclose(gravity.speed2(rout)/vc**2, 1., rtol=1.e-9, atol=0.):
            raise ValueError("Supply the circular speed at rout")
        vs2 = gravity.speed2(sonic)
        if not 0. < vs2 < np.inf:
            raise ValueError("Need positive finite squared circular speed at the sonic point")
        # Normalize speeds by the local circular speed. B <= 0 bounds the
        # enthalpy everywhere by the depth of the potential at the cutout.
        vc = np.sqrt(vs2)
        depth = -gravity.potential(rout)/vc**2
        binding = -gravity.potential(sonic)/vc**2
        gradient = gravity.speed2_slope(sonic)/vc**2
        max_cs2 = -(g-1)*gravity.potential(min(rin, sonic))
        if not (0. < depth < binding < np.inf and 0. < max_cs2 < np.inf
                and np.isfinite(gradient)):
            raise ValueError("Need a negative attractive potential and finite sonic slope")
        if binding <= 1.:
            raise ValueError("Gravity at the sonic point precludes a bound cooling flow")

    def force(x):
        return 1. if gravity is None else gravity.speed2(sonic*np.exp(x))/vc**2

    loss = _cooling(plasma, vc, temperature_floor, cie_curve, max_cs2)
    floor = np.exp(loss.x[0])/g
    if g*floor >= (g-1)*depth:
        raise ValueError("Temperature floor exceeds the outer temperature")
    # x = ln(r/Rs), w = u²/vc², a = cs²/vc². At Rs, w = a = a0.
    eps = min(1.e-5, xmax/10)
    h, j = 2., 0.
    joins = np.array([])
    if geometry is not None:
        if not isinstance(geometry, (Flared, Fluted, Tabulated)):
            raise ValueError("Use a Flared, Fluted or Tabulated geometry")
        if getattr(geometry, "factor", None) != 1.:
            joins = np.log(np.asarray(getattr(geometry, "knots", [geometry.R]))/sonic)
            if np.min(abs(joins)) < 1.e-12:
                raise ValueError("Place the sonic point away from joins in the area slope or curvature")
            eps = min(eps, .1*np.min(abs(joins)))
        h, j = float(geometry.dlog_area(sonic)), float(geometry.d2log_area(sonic))
        area_s = float(geometry.area(sonic))
        if h <= 0.:
            raise ValueError("A cooling sonic point requires increasing cross-sectional area")
        if h*(1+xmax) <= 2:
            raise ValueError("Area slope too small to match zero outer Bernoulli with positive cooling")
    xmin = min(np.log(rin/sonic), -2*eps)

    def launch(a0):
        alpha = loss(np.log(a0), 1)/loss(np.log(a0))
        # L'Hopital's rule at the sonic point, as in inflow.sonic_flow.
        delta = h-1/a0
        b = g*delta-h*(g-1)
        d = h-alpha*delta
        coeff = (g-1)*d-b-2*delta
        disc = coeff**2+4*(g+1)*(b*d+(h-1)*delta+j-gradient/a0)
        y = (-coeff-np.sqrt(max(disc, 0.)))/(2*(g+1))
        return np.array([2*y, b-(g-1)*y]), disc

    def rhs(x, state, param):
        # State is (ln(w/a0), ln(a/a0)). The energy radiated per unit mass
        # per ln r is q vc²/(gamma-1), with q_s = h*a0-1 by regularity.
        a0 = param[0]
        w, a = a0*np.exp(state)
        rate = loss(np.maximum(np.log(a0)+state[1], loss.x[0]))
        if geometry is None:
            slope_A, dilution = 2., np.exp(-x-state[0])
        else:
            r = sonic*np.exp(x)
            slope_A = geometry.dlog_area(r)
            dilution = np.exp(x-state[0])*area_s/geometry.area(r)
        q = (h*a0-1)*dilution*rate/loss(np.log(a0))
        y = (slope_A*a-force(x)-q)/(w-a)
        return np.array([2*y, g*q/a-(g-1)*(slope_A+y)])

    def boundary(start, end, param):
        w, a = param[0]*np.exp(end)
        return np.r_[start-eps*launch(param[0])[0], .5*w+a/(g-1)-depth]

    # Solve for the sonic temperature and the subsonic branch together.
    # Seed with the spherical asymptotes u² ~ 1/r and P/rho ~ 2vc²/3.
    t = x = np.linspace(eps, xmax, 80)
    equation = rhs
    warp = np.any((eps < joins) & (joins <= xmax))
    if warp:
        knots = np.r_[eps, joins[(eps < joins) & (joins < xmax)], xmax]
        t = np.unique(np.r_[t, knots])
        x, _ = _joined(t, knots)

        def equation(t, state, param):
            x, dx = _joined(t, knots)
            return dx*rhs(x, state, param)

    def match(guess, blend=False):
        a = guess+(2*g/3-guess)*(1-np.exp(-x))
        a *= (1-.4*np.expm1(1.8*x)/np.expm1(1.8*xmax))*force(x)
        trial = np.array([-x, np.log(a/guess)])
        if blend:
            # A rapid area change can give a very different sonic slope.
            # Blend the regular launch into the spherical guess near Rs.
            slope, _ = launch(guess)
            trial += (slope[:, None]*x-trial)*np.exp(-x/.1)
        return solve_bvp(equation, boundary, t, trial, [guess],
                         tol=1.e-7, bc_tol=1.e-12, max_nodes=5000)

    # The Newton iteration may try unphysical temperatures and Mach numbers.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        outer = match(.82)
        if geometry is not None and not outer.success:
            outer = match(.82, blend=True)
        if gravity is not None and not outer.success and g*floor < 1. < binding/2:
            # A rising rotation curve can put cs(Rs) above vc(Rs).
            # Retry near equality if the trial is bound and above the floor.
            outer = match(1.)
    a0 = outer.p[0]
    # Cooling requires q_s > 0 and B_s/vc² = 2a0-binding < 0.
    if not outer.success or not 1/h < a0 < binding/2:
        raise ValueError("Could not match zero outer Bernoulli. Try increasing rout/sonic")
    slope, disc = launch(a0)
    if (disc <= 0. or slope[0] >= slope[1] or np.any(outer.y[0] >= outer.y[1])
            or a0*np.exp(outer.y[1].min()) < g*floor
            or (geometry is not None and a0*np.exp(-eps*abs(slope[1])) <= g*floor)):
        raise ValueError("Expected a regular sonic point and subsonic exterior above the floor")
    factor = 4*np.pi*sonic if geometry is None else area_s/sonic
    mdot = factor*vc**4*a0*(h*a0-1)/((g-1)*loss(np.log(a0)))

    def cutoff(x, state, param):
        return state[1]+np.log(a0)-loss.x[0]

    cutoff.terminal = True
    # Stop at each join so an adaptive step cannot skip a narrow throat.
    bounds = np.r_[-eps, joins[(xmin < joins) & (joins < -eps)][::-1], xmin]
    start = -eps*slope
    pieces = []
    for left, right in zip(bounds, bounds[1:]):
        # Trial steps can overshoot as the flow approaches a second sonic point.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            inner = solve_ivp(rhs, (left, right), start, args=(outer.p,), events=cutoff,
                              dense_output=True, method="DOP853", rtol=1.e-11, atol=1.e-13, max_step=.05)
        if not inner.success or np.any(inner.y[0] <= inner.y[1]):
            raise ValueError("Supersonic inflow did not reach rin or the floor")
        if np.log(a0) + max(0., outer.y[1].max(), inner.y[1].max()) > loss.x[-1]:
            raise ValueError("Inflow exceeds the temperature range of the interpolated loss")
        pieces.append(inner.sol)
        if inner.status:
            break
        start = inner.y[:, -1]
    xc = inner.t[-1]
    if inner.status and geometry is not None:
        cold_speed = _cold_tube(geometry, sonic, floor, xc, xmin, a0*np.exp(inner.y[0, -1]),
                                mdot*loss(loss.x[0])/vc**4)
    elif inner.status:
        cold = solve_ivp(lambda x, w: 2*w*(2*floor-force(x))/(w-floor), (xc, xmin),
                         a0*np.exp(inner.y[:1, -1]), dense_output=True, rtol=1.e-10, atol=1.e-12)
        if gravity is not None and (not cold.success or np.any(cold.y <= g*floor)):
            raise ValueError("Isothermal core lost its supersonic inflow")

    def profile(r):
        r = np.asarray(r, float)
        if not np.all((r >= (1-1.e-12)*min(rin, sonic)) & (r <= (1+1.e-12)*rout)):
            raise ValueError("Radius outside the solved inflow")
        x = np.log(r.ravel()/sonic)
        state = np.multiply.outer(slope, x)
        sub, sup = x >= eps, x <= -eps
        if sub.any():
            t = _joined(x[sub], knots, inverse=True) if warp else x[sub]
            state[:, sub] = outer.sol(t)
        xx = np.maximum(x, xc)
        for piece in pieces:
            inside = sup & (xx >= piece.t_min) & (xx <= piece.t_max)
            if inside.any():
                state[:, inside] = piece(xx[inside])
        w, a = a0*np.exp(state)
        if inner.status and np.any(x < xc):
            xx = x[x < xc]
            w[x < xc] = cold.sol(xx)[0] if geometry is None else cold_speed(xx)
            a[x < xc] = g*floor
        u = vc*np.sqrt(w)
        area = 4*np.pi*r.ravel()**2 if geometry is None else geometry.area(r.ravel())
        rho = mdot/(area*u)
        return np.column_stack((rho, -u, rho*a*vc**2/g)).reshape(r.shape+(3,))

    return profile, mdot
