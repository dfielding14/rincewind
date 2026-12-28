"""Clouds and wind occupying complementary volumes.

The conserved diffuse energy B = E_hot − P V_cloud pairs with cloud
energy plus ambient pressure work. See docs/displacement.md.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import bounded, cloud_internal, cold_flow
from ..physics import GAMMA

BETA = (GAMMA-1.)/GAMMA


class Offset(NamedTuple):
    """Estimate the Euler energy and retain the streams for surface work."""
    energy: jax.Array
    opening: jax.Array
    pressure: jax.Array | None = None
    streams: jax.Array | None = None


@dataclass(frozen=True)
class Displacement:
    """Exclude cloud volume and transport momentum with viscosity [cm²/s].

    The effective velocity stress is required in every phase. The
    inviscid model admits unbounded short-wave growth for some relative
    velocities, even when clouds adjust slowly. With turbulent flux
    memory, also give porosity_lag in eddy response times. Its positive
    value sets a minimum delay for the eddies to respond to a change
    of open volume. See docs/displacement.md.
    """

    viscosity: float
    porosity_lag: float = field(default=0., kw_only=True)

    def __post_init__(self):
        if not isfinite(self.viscosity) or self.viscosity <= 0.:
            raise ValueError("Displacement requires a finite positive viscosity [cm²/s]")
        if not isfinite(self.porosity_lag) or self.porosity_lag < 0.:
            raise ValueError("porosity_lag must be nonnegative and finite")


def enthalpy(g, C):
    """Stream energy minus bulk kinetic and potential energy [erg]."""
    return C[..., 2] - C[..., 0]*(g.phi + .5*cold_flow.velocity(C)**2)


def _thermal(g, U):
    return U[:, 2] - U[:, 0]*g.phi - .5*U[:, 1]**2/U[:, 0]


def credit(g, C, V):
    """Exterior P V carried by each stream with independent layer energies."""
    layers = C[..., 5:].reshape(*V.shape, -1)
    return enthalpy(g, C)-layers[..., -1].sum(-1)/GAMMA


def _offset(g, U, work, volume):
    """Convert diffuse B to the Euler energy at full volume and wind pressure."""
    return work+(_thermal(g, U)+work)*volume/(g.volume-volume)


def full(g, U, C, enabled, V=None):
    """Euler state reproducing the wind pressure on the full grid."""
    if enabled and V is not None:
        return U.at[:, 2].add(_offset(g, U, credit(g, C, V).sum(0), V.sum((0, 2))))
    return U.at[:, 2].add(enthalpy(g, C).sum(0)) if enabled else U


def intrinsic(g, U, C, enabled, V=None):
    """Volume and physical energy of the diffuse gas."""
    if not enabled:
        return g, U
    if V is not None:
        return g._replace(volume=g.volume-V.sum((0, 2))), U.at[:, 2].add(credit(g, C, V).sum(0))
    return interior(g, U, enthalpy(g, C).sum(0))


def interior(g, U, H):
    """Recover the gas from its conservative state and total cloud enthalpy."""
    E = U.at[:, 2].add(BETA*H)
    thermal = _thermal(g, E)
    # Use the same residual energy in the volume and the diffuse state.
    # This preserves the inferred pressure even at nearly unit filling.
    hot = thermal/(thermal+H/GAMMA)
    return g._replace(volume=g.volume*hot), E


def open_area(g, hot):
    """The two diffuse volumes overlap across the smaller open face area."""
    f = hot.volume/g.volume
    return hot._replace(area=g.area*jnp.r_[f[0], jnp.minimum(f[:-1], f[1:]), f[-1]])


def release(g, U, C, V=None):
    """Initialize occupied volumes at the specified intrinsic density."""
    if V is not None:
        fraction = V.sum((0, 2))/g.volume
        work = (GAMMA-1.)*_thermal(g, U)*fraction
        return (U*(1.-fraction)[:, None]).at[:, 2].add(-work), 1.-fraction
    H = enthalpy(g, C).sum(0)
    hot = 1.-H/(GAMMA*_thermal(g, U))
    return (U*hot[:, None]).at[:, 2].add(-BETA*H), hot


def prepare(g, C, source, dt):
    """Predict stream enthalpy for both Runge–Kutta pressure estimates."""
    H = enthalpy(g, C)
    v = cold_flow.velocity(C)-.5*dt*jnp.diff(g.face_phi)/jnp.diff(g.edge)

    def predict(h, u=None):
        swept = jnp.r_[0., jnp.cumsum(h.volume-g.volume)]
        left = jnp.maximum(swept[:-1]-dt*v*g.area[:-1], 0.)*H/g.volume
        right = jnp.maximum(dt*v*g.area[1:]-swept[1:], 0.)*H/g.volume
        flux = jnp.r_[0., right.sum(0)]-jnp.r_[left.sum(0), 0.]
        flux = flux.at[0].set(jnp.where(g.edge[0] > 0., flux[0], 0.))
        return H.sum(0)+flux[:-1]-flux[1:]+dt*source

    return H.sum(0), predict


def _outgoing(g, streams, motion):
    """Outgoing rates for mass, momentum, volume and exterior work."""
    v = cold_flow.velocity(streams)
    left = g.area[:-1]*jnp.maximum(motion[:-1]-v, 0.)/g.volume
    right = g.area[1:]*jnp.maximum(v-motion[1:], 0.)/g.volume
    return left[..., None]*streams, right[..., None]*streams


def stages(g, U, C, V, src, injection, pressure, dt):
    """Use the same two wind pressures in the surface flux and the impulses.

    U and C have received the first impulse. Pressure is from before
    that impulse. Injection is the full launch enthalpy rate [erg/s].
    """
    dphi = jnp.diff(g.face_phi)/jnp.diff(g.edge)
    momentum = C[..., 1]-.5*dt*C[..., 0]*dphi
    streams = jnp.stack((C[..., 0], momentum, V.sum(-1), credit(g, C, V)), -1)
    work = BETA*injection
    supplied = jnp.stack((src[..., 0], src[..., 1], work/pressure, work), -1)
    hot, before = intrinsic(g, U, C, True, V)
    # Undo the first half impulse in the first pressure estimate.
    # Use its full change in the predictor for the second impulse.
    kick = (GAMMA-1.)*_thermal(hot, before)/hot.volume-pressure
    first = Offset(pressure*g.volume/(GAMMA-1.)-_thermal(g, U),
                   hot.volume/g.volume, pressure, streams)

    def predict(h, u, *, physical=False):
        swept = jnp.r_[0., jnp.cumsum(h.volume-g.volume)]
        motion = swept/(dt*jnp.where(g.area > 0., g.area, 1.))
        left, right = _outgoing(g, streams, motion)
        wall = jnp.where(g.edge[0] > 0., 0., left[:, :1].at[..., 1].multiply(-1.))
        incoming = jnp.concatenate((wall, right[:, :-1]), 1)
        incoming += jnp.concatenate((left[:, 1:], jnp.zeros_like(wall)), 1)
        moved = streams+dt*(supplied+incoming-left-right)
        volume, work = moved[..., 2:].sum(0).T
        open_volume = h.volume-volume
        energy = _thermal(h, u)
        p = (GAMMA-1.)*(energy+work)/open_volume+kick
        if physical:
            return h._replace(volume=open_volume), u.at[:, 2].add(work+kick*open_volume/(GAMMA-1.))
        return Offset(p*h.volume/(GAMMA-1.)-energy, open_volume/h.volume, p, moved)
    return first, predict


def face_pressure(g, pressure):
    """Pressure shared by flux and recoil. Limit edge extrapolation at vacuum."""
    slope = jnp.diff(pressure)/jnp.diff(g.center)
    inside = pressure[:-1]+slope*(g.edge[1:-1]-g.center[:-1])
    inner = pressure[0]+slope[0]*(g.edge[0]-g.center[0])
    outer = pressure[-1]+slope[-1]*(g.edge[-1]-g.center[-1])
    return jnp.r_[jnp.maximum(inner, 0.), inside, jnp.maximum(outer, 0.)]


def _surface_flux(g, H, lo, hi, F, motion):
    """Pressure work on the relative volume flux of clouds and wind [erg/s]."""
    P = face_pressure(g, H.pressure)
    left, right = _outgoing(g, H.streams, motion)
    zero = jnp.zeros((1, 2))
    carried = jnp.vstack((zero, right[..., 2:].sum(0)))-jnp.vstack((left[..., 2:].sum(0), zero))
    volume, work = carried.at[0].set(jnp.where(g.edge[0] > 0., carried[0], 0.)).T
    f = 1.-H.opening
    forward = F[:, 0] >= 0.
    # Occupied volume swept by the wind's advection speed [cm³/s].
    wind = F[:, 0]*jnp.where(forward, jnp.r_[0., f/hi[:, 0]], jnp.r_[f/lo[:, 0], 0.])
    donor = jnp.where(forward, jnp.r_[0., hi[:, 2]], jnp.r_[lo[:, 2], 0.])
    # Remove the fictitious wind energy from the occupied part. Replace
    # donor-cell work by a single pressure continuous across each face.
    return F.at[:, 2].add(P*(volume-wind)-work-wind*donor/(GAMMA-1.))


def flux(g, H, lo, hi, F, motion=None):
    """Convert the Euler energy flux to a flux of B on moving faces."""
    if H is None:
        return F
    if isinstance(H, Offset) and H.streams is not None:
        return _surface_flux(g, H, lo, hi, F, jnp.zeros_like(g.area) if motion is None else motion)
    density = (H.energy if isinstance(H, Offset) else H)/g.volume
    donor = jnp.where(F[:, 0] >= 0., jnp.r_[0., density/hi[:, 0]],
                      jnp.r_[density/lo[:, 0], 0.])
    return F.at[:, 2].add(-F[:, 0]*donor)


def _safe(x):
    return jnp.where(x > 0., x, 1.)


def _waves(g, U, C):
    H = enthalpy(g, C)
    hot = GAMMA*(_thermal(g, U)+BETA*H.sum(0))
    h = jnp.vstack((hot, H))
    mass = jnp.vstack((U[:, 0], C[..., 0]))
    speed = jnp.vstack((U[:, 1]/U[:, 0], cold_flow.velocity(C)))
    fraction = h/h.sum(0)
    return speed, fraction*(GAMMA-1.)*h/_safe(mass)


def crossing(g, U, C, motion, V=None, *, signal=1.):
    """Conservative crossing time for pressure waves at moving faces."""
    if V is None:
        speed, a2 = _waves(g, U, C)
    else:
        hot, E = intrinsic(g, U, C, True, V)
        pressure = (GAMMA-1.)*_thermal(hot, E)/hot.volume
        volume = jnp.vstack((hot.volume, V.sum(-1)))
        mass = jnp.vstack((U[:, 0], C[..., 0]))
        speed = jnp.vstack((U[:, 1]/U[:, 0], cold_flow.velocity(C)))
        a2 = GAMMA*pressure*(volume/hot.volume)*volume/_safe(mass)
    relative = jnp.maximum(abs(speed-motion[:-1]), abs(speed-motion[1:]))
    drift = jnp.max(jnp.where(a2 > 0., relative, 0.), 0)
    return jnp.min(jnp.diff(g.edge)/(drift+signal*jnp.sqrt(a2.sum(0))))


def modes(g, U, C, viscosity, wavelength, diffusivity=0.):
    """Complex pressure and diffusion mode speeds at one wavelength per shell."""
    length = np.broadcast_to(wavelength, g.center.shape)
    if not np.all(np.isfinite(length) & (length > 0.)):
        raise ValueError("Supply positive finite wavelengths [cm]")
    speed, a2 = (np.asarray(x).T for x in _waves(g, U, C))
    D = np.broadcast_to(diffusivity, length.shape)
    hot, _ = intrinsic(g, U, C, True)
    fraction = np.asarray(hot.volume/g.volume)
    result = []
    for u, power, k, d, f in zip(speed, a2, 2.*np.pi/length, D, fraction):
        a = np.sqrt(power[power > 0.])
        c = np.linalg.norm(a)
        drift = np.diag(u[power > 0.]-u[0])
        I = np.eye(len(a))
        matrix = np.block([[drift, c*I], [np.outer(a, a)/c, drift-1j*viscosity*k*I]])
        if d > 0.:
            # The final variable is f/a[0] times the hot entropy perturbation.
            matrix = np.pad(matrix, ((0, 1), (0, 1)))
            matrix[len(a):-1, -1] = a*a[0]/c
            matrix[-1, :len(a)] = -1j*k*d*BETA*f*a/a[0]
            matrix[-1, -1] = -1j*k*d*(1./GAMMA+BETA*f)
        result.append(u[0]+np.linalg.eigvals(matrix))
    return result


def _stress(g, mass, speed, nu_dt):
    """Integrate a radial shear stress with zero traction at both ends."""
    r = (g.center/g.center[-1] if g.moment is None
         else jnp.sqrt(g.volume/jnp.diff(g.edge)/g.area[-1]))
    density = mass/g.volume
    rho = 2.*density[1:]*(density[:-1]/_safe(density[1:]+density[:-1]))
    inertia = _safe(mass*r*r)
    b = nu_dt*g.area[1:-1]*rho*r[:-1]*r[1:]/jnp.diff(g.center)
    reduced = inertia[1:]*(inertia[:-1]/(inertia[1:]+inertia[:-1]))
    weight = reduced*(b/_safe(reduced+b))
    J = bounded.flux((speed/r)[:, None], inertia, weight)[:, 0]
    impulse = -jnp.diff(J)/r
    change = impulse/_safe(mass)
    wall = (J[1:-1]*jnp.diff(1./r)).sum()
    # Neighboring cells divide the face dissipation equally. Include
    # the kinetic energy dissipated by the backward Euler step itself.
    lost = J[1:-1]*(J[1:-1]/_safe(b))
    heat = .5*(impulse*change+jnp.r_[lost, 0.]+jnp.r_[0., lost])
    return impulse, impulse*(speed+.5*change), heat, wall


def stress(g, U, C, nu_dt):
    """Impulse, kinetic work, heat and wall impulse, diffuse phase first."""
    mass = jnp.vstack((U[:, 0], C[..., 0]))
    speed = jnp.vstack((U[:, 1]/U[:, 0], cold_flow.velocity(C)))
    return jax.vmap(_stress, (None, 0, 0, None))(g, mass, speed, nu_dt)


def factors(ratio):
    """Adiabatic factor and mean expansion weight for a constant heat source."""
    # For gamma = 5/3 cancel the removable singularity at unit ratio
    # in gamma * (ratio - ratio**beta)/(ratio - 1).
    x = ratio**.2
    return x*x, GAMMA*x*x*(x*x+x+1.)/(x**4+x**3+x*x+x+1.)


def heat_weight(P, V, diffuse, Q):
    """Weight diffuse heat added at a constant rate before reversible work."""
    z, mean = factors(1.+(GAMMA-1.)*Q/(P*V))
    # The change in energy divided by its adiabatic factor involves
    # ((1+t)^gamma - 1)/t. Cancel at t = 0 for gamma = 5/3.
    x = jnp.cbrt(1.+mean*BETA*Q/(z*P*diffuse))
    return mean/(GAMMA*z)*(x**4+x**3+x*x+x+1.)/(x*x+x+1.)


def trial(mass, h0, thermal, lower):
    """Common pressure ratio and specific enthalpies at trial temperatures.

    Fixed volume makes the pressure proportional to summed enthalpy.
    Internal motions retain their entropy as each phase changes volume.
    """
    total = (mass*h0.reshape(mass.shape)).sum(1, keepdims=True)

    def relative(h):
        summed = (mass*h.reshape(mass.shape)).sum(1, keepdims=True)
        return jnp.broadcast_to(summed/total, mass.shape).ravel()

    p = relative(thermal)
    if lower is None:
        return p, thermal

    def enthalpy(p):
        return cloud_internal.equilibrium(thermal, p**BETA*lower)

    # In log pressure the slope of log summed enthalpy lies in [0, beta].
    # Start from the larger of the thermal and turbulent lower bounds.
    def improve(_, p):
        h = enthalpy(p)
        ratio = relative(h)
        derivative = BETA*(h-thermal)/(1.-BETA*thermal/h)
        return p*(ratio/p)**(1./(1.-relative(derivative)/ratio))

    start = jnp.maximum(p, relative(lower)**GAMMA)
    p = jax.lax.fori_loop(0, 5, improve, start)
    return p, enthalpy(p)


def floor(heat, K, delta, minimum):
    """External heat [erg] required by each floor at the final common pressure."""
    H = heat.at[:, 0].multiply(GAMMA)
    minimum = minimum.at[:, 0].multiply(GAMMA)
    if K is not None:
        H = H+GAMMA*K
        lower = cloud_internal.lower(K, H)

    def cost(p):
        z, mean = factors(p)
        target = minimum if K is None else cloud_internal.equilibrium(minimum, z*lower)
        need = (target-z*H)/mean - delta
        return jnp.where(minimum > 0., jnp.maximum(need, 0.), 0.)

    def pressure(added):
        return 1.+GAMMA*(delta+added).sum(1, keepdims=True)/H.sum(1, keepdims=True)

    # The required heat decreases as the trial pressure increases.
    # The pressure from that heat therefore crosses the trial only once.
    def bisect(_, bounds):
        lo, hi = bounds
        p = jnp.sqrt(lo*hi)
        raise_lo = p < pressure(cost(p))
        return jnp.where(raise_lo, p, lo), jnp.where(raise_lo, hi, p)

    lo = jnp.maximum(pressure(0.), 1.e-30)

    def solve():
        hi = jnp.maximum(1., pressure(cost(1.)))
        p, _ = jax.lax.fori_loop(0, 52, bisect, (lo, hi))
        return cost(p)

    return jax.lax.cond(jnp.any(cost(lo) > 0.), solve, lambda: jnp.zeros_like(heat))


def common_energy(g, U, C):
    """Energy setting the common pressure, P V / (gamma - 1)."""
    return _thermal(g, U)+enthalpy(g, C).sum(0)


def merge_work(g, U, C, heat, initial=None):
    """Share pressure work during an abrupt inelastic merger."""
    thermal = common_energy(g, U, C)
    z, mean = factors(1.+heat.sum(0)/thermal)
    # The following common-pressure update multiplies all H by z.
    # Heat produced during the event takes the mean expansion factor.
    # With successive mergers, undo compression before this event too.
    if initial is not None:
        z = z*(thermal/initial)**BETA
    return (1.-mean/z)*heat
