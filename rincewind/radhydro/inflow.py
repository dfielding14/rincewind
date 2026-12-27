"""Transonic accretion in the truncated isothermal potential, in cgs units."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline, PPoly

from ..physics import GAMMA as g
from ..radiation.atoms import K_B
from . import charge, coupling


@jax.jit
def _cie(net, T):
    """Specific pressure and loss per density squared in dark equilibrium."""
    # Electron density multiplies every reaction and cancels in equilibrium.
    at = charge.interval(net.logT, T)
    neutral = jnp.broadcast_to(1.*(net.electrons == 0.), (len(T), len(net.weight)))
    x = charge.advance(net, neutral, jnp.ones_like(T), at, (0., jnp.zeros_like(neutral)),
                       charge.STEADY)
    electrons = x @ net.electrons
    theta = K_B*T*(net.nuclei.sum()+electrons)
    ions = x*net.weight
    loss = electrons*jnp.sum(ions*charge.linear(net.power, at), axis=1)
    return theta, loss + coupling.neutral_loss(net, at, ions)


def _cooling(net, vc, floor, curve):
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
    high = np.ceil(np.log10(3*vc**2/(g*K_B*float(net.nuclei.sum()))))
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


def cooling_flow(rin, rout, vc, sonic, plasma, cie_curve=None, *, temperature_floor=1.e4):
    """Return profile(r) = [rho, v, P] and the positive accretion rate [g/s].

    Radii are in cm and circular speed is in cm/s. The isothermal halo
    truncates at rout, where the gas has zero Bernoulli parameter. Cooling
    follows the instantaneous collisional equilibrium model in Wind, with
    optional (T [K], loss/n_H² [erg cm³/s]). The pressure counts free
    electrons. Binding energy is excluded from the enthalpy as in CIE.
    Gas reaching the floor or the first curve temperature stays isothermal.
    Use radii from min(rin, sonic) to rout. The solver selects the smaller
    regular sonic slope and requires a subsonic exterior. A nearby outer
    truncation or a steep cooling curve can preclude this branch.
    """
    if not (0. < rin < rout < np.inf and 0. < sonic < rout and 0. < vc < np.inf
            and 0. < temperature_floor < np.inf):
        raise ValueError("Need positive finite radii, speed and floor with rin and sonic below rout")
    loss = _cooling(plasma, vc, temperature_floor, cie_curve)
    floor = np.exp(loss.x[0])/g
    if g*floor >= g-1:
        raise ValueError("Temperature floor exceeds the outer temperature")
    # x = ln(r/Rs), w = u²/vc², a = cs²/vc². At Rs, w = a = a0.
    xmax = np.log(rout/sonic)
    eps = min(1.e-5, xmax/10)
    xmin = min(np.log(rin/sonic), -2*eps)

    def launch(a0):
        alpha = loss(np.log(a0), 1)/loss(np.log(a0))
        # L'Hopital's rule at the sonic point, as in inflow.sonic_flow.
        delta = 2-1/a0
        b = g*delta-2*(g-1)
        d = 2-alpha*delta
        coeff = (g-1)*d-b-2*delta
        disc = coeff**2+4*(g+1)*(b*d+delta)
        y = (-coeff-np.sqrt(max(disc, 0.)))/(2*(g+1))
        return np.array([2*y, b-(g-1)*y]), disc

    def rhs(x, state, param):
        # State is (ln(w/a0), ln(a/a0)). The energy radiated per unit mass
        # per ln r is q vc²/(gamma-1), with q_s = 2a0-1 by regularity.
        a0 = param[0]
        w, a = a0*np.exp(state)
        rate = loss(np.maximum(np.log(a0)+state[1], loss.x[0]))
        q = (2*a0-1)*np.exp(-x-state[0])*rate/loss(np.log(a0))
        y = (2*a-1-q)/(w-a)
        return np.array([2*y, g*q/a-(g-1)*(2+y)])

    def boundary(start, end, param):
        w, a = param[0]*np.exp(end)
        return np.r_[start-eps*launch(param[0])[0], .5*w+a/(g-1)-1.]

    # Solve for the sonic temperature and the subsonic branch together.
    # Far from either boundary, u² scales as 1/r and P/rho approaches 2vc²/3.
    x = np.linspace(eps, xmax, 80)
    guess = .82
    a = guess+(2*g/3-guess)*(1-np.exp(-x))
    a *= 1-.4*np.expm1(1.8*x)/np.expm1(1.8*xmax)
    # The Newton iteration may try unphysical temperatures and Mach numbers.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        outer = solve_bvp(rhs, boundary, x, [-x, np.log(a/guess)], [guess],
                          tol=1.e-7, bc_tol=1.e-12, max_nodes=5000)
    a0 = outer.p[0]
    # Cooling requires q_s > 0 and B_s/vc² = 2a0-1-xmax < 0.
    if not outer.success or not .5 < a0 < (1+xmax)/2:
        raise ValueError("Could not match zero outer Bernoulli. Try increasing rout/sonic")
    slope, disc = launch(a0)
    if (disc <= 0. or slope[0] >= slope[1] or np.any(outer.y[0] >= outer.y[1])
            or a0*np.exp(outer.y[1].min()) < g*floor):
        raise ValueError("Expected a regular sonic point and subsonic exterior above the floor")
    mdot = 4*np.pi*sonic*vc**4*a0*(2*a0-1)/((g-1)*loss(np.log(a0)))

    def cutoff(x, state, param):
        return state[1]+np.log(a0)-loss.x[0]

    cutoff.terminal = True
    inner = solve_ivp(rhs, (-eps, xmin), -eps*slope, args=(outer.p,), events=cutoff,
                      dense_output=True, method="DOP853", rtol=1.e-11, atol=1.e-13, max_step=.05)
    if not inner.success or np.any(inner.y[0] <= inner.y[1]):
        raise ValueError("Supersonic inflow did not reach rin or the floor")
    if np.log(a0) + max(0., outer.y[1].max(), inner.y[1].max()) > loss.x[-1]:
        raise ValueError("Inflow exceeds the temperature range of the interpolated loss")
    xc = inner.t[-1]
    if inner.status:
        cold = solve_ivp(lambda x, w: 2*w*(2*floor-1)/(w-floor), (xc, xmin),
                         a0*np.exp(inner.y[:1, -1]), dense_output=True, rtol=1.e-10, atol=1.e-12)

    def profile(r):
        r = np.asarray(r, float)
        if not np.all((r >= (1-1.e-12)*min(rin, sonic)) & (r <= (1+1.e-12)*rout)):
            raise ValueError("Radius outside the solved inflow")
        x = np.log(r.ravel()/sonic)
        state = np.multiply.outer(slope, x)
        sub, sup = x >= eps, x <= -eps
        if sub.any():
            state[:, sub] = outer.sol(x[sub])
        if sup.any():
            state[:, sup] = inner.sol(np.maximum(x[sup], xc))
        w, a = a0*np.exp(state)
        if inner.status and np.any(x < xc):
            w[x < xc] = cold.sol(x[x < xc])[0]
            a[x < xc] = g*floor
        u = vc*np.sqrt(w)
        rho = mdot/(4*np.pi*r.ravel()**2*u)
        return np.column_stack((rho, -u, rho*a*vc**2/g)).reshape(r.shape+(3,))

    return profile, mdot
