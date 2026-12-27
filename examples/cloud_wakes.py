"""Does stored turbulence change how much cold mass survives in a closed box?"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from rincewind.cascade import Cascade, decay
from rincewind.cloud_sources import exchange_cells
from rincewind.clouds import Clouds
from rincewind.feedback import Wake


def evolve(model, wake, gas, cold, eddies, volume, tcool, end, steps):
    """Local exchange and decay, with mixed cooling time proportional to 1/rho.

    Each cell is an independent box. Return the state after each step,
    the integrated transfers in that step and the energy dissipated as heat.
    """
    dt = end/steps

    def cooling(s):
        return dict(inv_cool=(s.rho*volume/gas[:, 0])/tcool)

    def step(state, _):
        hot, clouds, KL = state
        KL, left = decay(Cascade(), hot[:, 0], KL, dt/2)
        hot, clouds, ledger, peak = exchange_cells(
            hot, clouds, volume, 0., dt, model, fields=cooling, KL=KL, wake=wake)
        KL, right = decay(Cascade(), hot[:, 0], ledger.KL, dt/2)
        state = hot, clouds, KL
        return state, (*state, ledger, left+right, peak)

    _, (*history, peak) = jax.lax.scan(step, (gas, cold, eddies), None, length=steps)
    if not (jnp.max(peak) <= model.step_fraction):
        raise ValueError("Increase steps to resolve the transfers")
    return history


def encounter(wake=Wake(), steps=512):
    """Measure mass in initial hot masses, speed in initial slips and length in cloud radii."""
    # Mach 1, density contrast 100, and 1000 clouds occupying 0.1% of each box.
    volume = jnp.full(2, 1.e6*4*jnp.pi/3)
    model = Clouds(mdot=0., velocity=0., mass=1.e-4, temperature=.006)
    gas = jnp.tile(jnp.array([1., 1., .9+.5, 1.]), (2, 1))
    cold = jnp.tile(jnp.array([.1, 0., .1*2.5*model.temperature, 0., 1000.]), (2, 1))
    tcc = 10.
    tcool = tcc/jnp.array([.3, 10.])
    return evolve(model, wake, gas, cold, jnp.zeros((2, 2)), volume, tcool, 10*tcc, steps)


def pulse(xi, steps=1024):
    """Test comoving trace clouds in a decaying wake with L/R = 40 and initial rms 1."""
    n = len(xi)
    model = Clouds(0., 0., mass=1.e-8, temperature=6000.)
    gas = jnp.tile(jnp.array([1., 0., 9.e5+.5, 1.]), (n, 1))
    cold = jnp.tile(jnp.array([1.e-7, 0., .0015, 0., 10.]), (n, 1))
    KL = jnp.tile(jnp.array([.5, 20.]), (n, 1))
    volume = jnp.full(n, 1.e10*4*jnp.pi/3)
    tcool = 40.**(1./3.)/(.5*jnp.asarray(xi))
    _, clouds, _, _, _ = evolve(model, Wake(), gas, cold, KL, volume, tcool, 10*40./1.25, steps)
    return np.asarray(clouds[..., 0])/1.e-7


def trace_mass(xi, t):
    """Independent trace limit of pulse(), before destruction. t is in decay times."""
    B = 4*.5*40.**(2./3.)/(3*1.25*10.)

    def rhs(logF, y):
        x = np.asarray(xi)*np.exp(logF)*np.maximum(y, 0.)
        return B*(np.minimum(x**.5, x**.25)-1.)

    s = np.log1p(t)
    sol = solve_ivp(rhs, (0., s[-1]), np.ones(len(xi)), t_eval=s, rtol=1.e-10, atol=1.e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    if np.any(sol.y <= .01**(2./9.)) or np.any(sol.y > 40.**(2./3.)):
        raise ValueError("Trace limit ends at destruction or when the cloud outgrows the eddy")
    return sol.y.T**4.5


def figure(path, mass):
    """Compare wake power sources and the recovery of trace clouds."""
    import dbfplot
    import matplotlib.pyplot as plt

    dbfplot.use()
    fig, (a, b) = dbfplot.subplots(1, 2, layout="constrained")
    prompt, _, drag, full = mass
    t = np.linspace(0., 10., len(full)+1)[1:]
    for state, name, color, fast, slow in ((full, "Full", "C0", "-", "--"),
                                         (drag, "Drag wakes", "C1", "-.", ":")):
        change = 100.*(state/prompt-1.)
        a.plot(t, change[:, 1], color=color, ls=fast, label=name+", fast cooling")
        a.plot(t, change[:, 0], color=color, ls=slow, label=name+", slow cooling")
    a.set(xlabel="Time / initial crushing time", ylabel="Cold mass change vs. prompt heating [%]",
          xlim=(0, 10), ylim=(-16, 26))
    a.legend(loc="upper left")

    xi = (.18, .21958, .40)
    m = pulse(xi)
    t = np.linspace(0., 10., len(m)+1)[1:]
    theory = trace_mass(xi, t)
    for i, marker in enumerate("os^"):
        line, = b.semilogy(t, theory[:, i])
        b.plot(t, m[:, i], ls="", color=line.get_color(), marker=marker, markevery=(36, 86),
               label=fr"$\xi_0={xi[i]:.2f}$")
    b.axhline(.1, color="0.4", ls=":")
    b.set(xlabel="Time / initial decay time", ylabel="Comoving cloud mass / initial mass",
          xlim=(0, 10), ylim=(.021, 1.5))
    b.legend(loc="lower left")
    dbfplot.savefig(fig, path, profile="paper", strict=True)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", help="Save PDF and PNG to this stem (requires dbfplot)")
    args = parser.parse_args()
    print("Cold mass / initial cold mass after ten initial crushing times")
    print("                      Slow cooling   Fast cooling")
    mass = []
    for name, model in [("Prompt heating", None), ("Storage only", Wake(entrainment=0.)),
                        ("Drag wakes only", Wake(shed_fraction=0.)), ("Full feedback", Wake())]:
        _, cold, _, _, _ = encounter(model)
        mass.append(np.asarray(cold[..., 0])/.1)
        slow, fast = mass[-1][-1]
        print(f"{name:21} {slow:12.4f}   {fast:12.4f}")
    if args.figure:
        figure(args.figure, mass)
