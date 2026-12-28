"""Axisymmetric Reynolds stress of the diffuse cloud wake.

K_w is already part of the gas energy. Only its axial share f is new.
The remaining wake variance is shared equally by the transverse axes.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .. import bands, cascade, flux_memory
from ..physics import GAMMA


@dataclass(frozen=True)
class WakeStress:
    """Axial share of new wake power and isotropization time in wake turnovers.

    Zero time selects the original isotropic gas. Infinite time leaves
    the separate stresses free to evolve under strain and injection.
    """

    axial_fraction: float
    return_time: float

    def __post_init__(self):
        if not 0. <= self.axial_fraction <= 1. or not self.return_time >= 0.:
            raise ValueError("Choose an axial fraction in [0, 1] and a nonnegative return time")


def tensor(g, U, KL, axial):
    """Axial pressure, trace-to-axial ratio and squared wave speed in P_x/ρ."""
    mass, momentum, E = U[:, :3].T
    internal = E-mass*g.phi-.5*momentum**2/mass
    # The Euler predictor can overcompress the wake at an unresolved shock.
    wake = jnp.minimum(KL[:, 2], (1.-1.e-14)*internal)
    trace = (GAMMA-1.)*internal
    normal = 2.*axial*wake
    pressure = (GAMMA-1.)*(internal-wake)+normal
    return pressure/g.volume, trace/pressure, GAMMA+(3.-GAMMA)*normal/pressure


def relax(stress, model, mass, KL, axial, dt):
    """Half the integrated return over a full decay step at fixed mass."""
    k, length = cascade.fields(mass, KL[:, 2:])
    turns = dt*jnp.sqrt(2.*k)/jnp.where(length > 0., length, 1.)
    b = model.decay+model.growth
    if b:
        turns = jnp.log1p(b*turns)/b
    restored = -jnp.expm1(-.5*turns/stress.return_time)
    return axial+restored*(1./3.-axial)


def deposit(model, axial, mass, KL, source, dt, *, before=None):
    """Allocate the surviving source, allowing for return during injection."""
    k, length = cascade.fields(mass, KL[:, 2:])
    t = dt*jnp.sqrt(2.*k)/jnp.where(length > 0., length, 1.)/model.return_time
    # Average exp(-age/tau) for uniform deposition at the final clock.
    w = jnp.where(t > 0., -jnp.expm1(-t)/jnp.where(t > 0., t, 1.), 1.)
    fresh = 1./3.+w*(model.axial_fraction-1./3.)
    fraction = jnp.clip(source/jnp.where(k > 0., KL[:, 2], 1.), 0., 1.)
    direction = axial+fraction*(fresh-axial)
    if before is not None:
        # With no prior wake the source sets the entire stress. Roundoff
        # in its surviving energy must not seed a new direction.
        direction = jnp.where(before[:, 2] > 0., direction, fresh)
    return jnp.where(k > 0., direction, 1./3.)


def channels(model, before, transfer):
    """Split the signed eddy flux among the active source populations."""
    if before.shape[1] == 2:
        return transfer[:, 1:2]
    if model.flux_memory:
        total = cascade.energy(before)
        f = before[:, ::2]/jnp.where(total > 0., total, 1.)[:, None]
        share, _ = flux_memory.shares(f, transfer[1:-1, 1])
    else:
        shared = cascade._overlap(before)
        active = shared.sum(1)
        share = shared/jnp.where(active > 0., active, 1.)[:, None]
    return transfer[:, 1:2]*jnp.pad(share, ((1, 1), (0, 0)))


def mix(model, mass, KL, axial, transfer, dt):
    """Move axial variance only with wake energy on already open faces."""
    before, _ = cascade.decay(model, mass, KL, .5*dt)
    K = before[:, 2]
    moved = channels(model, before, transfer)[:, 1]
    if model.flux_memory:
        return flux_memory.carry(axial, K, moved)
    # Implicit donor fractions also cover transport through a cell of
    # smaller inventory than the flux. The two end faces are insulated.
    left, right = jnp.maximum(moved[:-1], 0.), jnp.maximum(-moved[1:], 0.)
    weight = jnp.where(K > 0., K+left+right, 1.)
    lo, hi = jnp.pad(-left/weight, 1), jnp.pad(-right/weight, 1)
    rhs = jnp.pad(jnp.where(K > 0., axial*K/weight, 1./3.), 1)
    f = jax.lax.linalg.tridiagonal_solve(lo, jnp.ones_like(lo), hi, rhs[:, None])
    return jnp.clip(f[1:-1, 0], 0., 1.)


def _area(g):
    """Representative area including the central cell and tube throats."""
    return g.volume/jnp.diff(g.edge)


def _parts(KL, axial):
    return jnp.column_stack((KL[:, 0], KL[:, 2]*axial, KL[:, 2]*(1.-axial)))


def _fraction(wake, x):
    return jnp.where(wake > 0., x/jnp.where(wake > 0., wake, 1.), 1./3.)


def _inventory(g, mass, KL, axial, reference):
    """Pressure invariants, size labels and energies for stars, axis, sides."""
    V, A = g.volume, _area(g)
    K = _parts(KL, axial)
    # x/(ρ A)² and y A are material invariants for the axial and
    # transverse specific energies x and y under mean strain alone.
    Q = jnp.column_stack((V*(K[:, 0]/V)**.6, V*jnp.cbrt(K[:, 1]/(V*A*A)), K[:, 2]*A))
    L = KL[:, 1::2]/jnp.where(KL[:, ::2] > 0., KL[:, ::2], 1.)
    L = jnp.column_stack((L, L[:, 1]))
    size = jnp.cbrt(mass/V)[:, None]*L
    # Start each step with the axial pressure for a common reference.
    # At a pressure-balanced contact this pair transports Kx linearly.
    ref = V*jnp.cbrt(reference/(A*A))
    mix = jnp.column_stack((ref, ref*K[:, 1]/(V*reference), jnp.zeros_like(ref)))
    return jnp.stack((Q, Q*size, K, mix), axis=-1)


def _contact_weight(g, mass, KL, axial, pressure):
    """Prefer linear mixing at a contact and fixed x/(ρ A)² at a shock."""
    def contrast(q):
        hi = jax.lax.reduce_window(q, 0., jax.lax.max, (5,), (1,), "SAME")
        lo = jax.lax.reduce_window(q, jnp.inf, jax.lax.min, (5,), (1,), "SAME")
        return (hi-lo)/jnp.where(hi > 0., hi, 1.)

    invariant = axial*KL[:, 2]/mass*(jnp.diff(g.edge)/mass)**2
    change = contrast(invariant)**2+1.e-24
    return change/(change+contrast(pressure)**2)


def advect(g, mass, KL, axial, reference, h, flux, dt, original=None, *, reservoir=False,
           stages=None, initial_stages=None):
    """One RK stage of reversible work. Return the full flux and wake state."""
    current = (g, mass, KL, axial, reference)
    z = _inventory(*current)
    moved = dt*flux[:, 0]
    F = cascade._transfer(g, mass, z.reshape(len(mass), -1), moved)
    if reservoir:
        F = F.at[0].set(jnp.where(moved[0] > 0., 0., F[0]))
        F = F.at[-1].set(jnp.where(moved[-1] < 0., 0., F[-1]))
    F = F.reshape(-1, 3, 4)
    # Transverse energy supplies no axial pressure. Add this exact
    # passive transfer to the active energy flux of the Riemann solver.
    flux = flux.at[:, 2].add(F[:, 2, 2]/dt)
    exported = (F[-1, :, 2]-F[0, :, 2]).sum()
    z -= jnp.diff(F, axis=0)
    mass = mass-jnp.diff(moved)
    if original is not None:
        z = .5*(z+_inventory(*original))
        mass = .5*(mass+original[1])
    Q = z[..., 0]
    V, A = h.volume, _area(h)
    ref = z[:, 0, 3]/V
    # Both reconstructions are exact for a material cell. The direct
    # cube preserves the shock adiabat. The pair mixes pressure shares.
    weight = _contact_weight(*(current if original is None else original))
    x = (1.-weight)*(Q[:, 1]/V)**3*V + weight*z[:, 1, 3]*ref**2
    K = jnp.column_stack((V*(Q[:, 0]/V)**(5./3.), x*A*A, Q[:, 2]/A))
    L = jnp.cbrt(V/mass)[:, None]*z[..., 1]/jnp.where(Q > 0., Q, 1.)
    B = K*L
    wake = K[:, 1]+K[:, 2]
    next_KL = jnp.column_stack((K[:, 0], B[:, 0], wake, B[:, 1]+B[:, 2]))
    result = next_KL, _fraction(wake, K[:, 1]), exported, ref**3*A*A
    if stages is not None:
        # Follow the energy of both wake components before reversible work.
        moved = jnp.column_stack((F[:, 0, 2], F[:, 1, 2]+F[:, 2, 2]))
        first = None if original is None else original[2][:, ::2, None]*initial_stages
        result += (bands.carry(stages, KL[:, ::2], moved, first),)
    return flux, result


def pressure_limit(g, U, before, f0, h, new, KL, axial, fraction):
    """Bound active eddies by nearby isentropic eddy-to-heat ratios."""
    def internal(g, U):
        return U[:, 2]-U[:, 0]*g.phi-.5*U[:, 1]**2/U[:, 0]

    def stretch(g, U):
        # Axial energy relative to heat scales as ρ^(4/3) A².
        return (jnp.cbrt(U[:, 0]/g.volume)**2*_area(g))**2

    def upper(x):
        return jax.lax.reduce_window(x, 0., jax.lax.max, (5,), (1,), "SAME")

    old = _parts(before, f0)
    heat = internal(g, U)-old.sum(1)
    star = jnp.maximum(old[:, 0]/heat, fraction/(1.-fraction))
    axis = old[:, 1]/(heat*stretch(g, U))
    bound = upper(star)+upper(axis)*stretch(h, new)
    # Preserve the transverse inventory, even at a moving contact with
    # a large jump in transverse velocity variance and no pressure jump.
    star, x, y = _parts(KL, axial).T
    available = jnp.maximum(0., internal(h, new)-y)
    active = star+x
    factor = available*bound/(1.+bound)/jnp.where(active > 0., active, 1.)
    factor = jnp.minimum(1., factor)
    keep = 1.-axial+axial*factor
    kept = jnp.column_stack((KL[:, :2]*factor[:, None], KL[:, 2:]*keep[:, None]))
    axial = jnp.where(kept[:, 2] > 0., _fraction(keep, axial*factor), 1./3.)
    return kept, axial, cascade.energy(KL)-cascade.energy(kept)
