"""One binary row per accepted step, with a single ASCII column header."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .physics import GAMMA
from .radial import centers, primitives

COLUMNS = "t dt level dE_rad dE_cd dE_fs E_th E_kin p_r R_cd R_fs M_cold lo hi"
BATCH = 4096


def history_file(path):
    """Start one history at wind launch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("wb")
    stream.write((COLUMNS+"\n").encode())
    stream.flush()
    return stream


def read_history(path):
    """Map complete records only, even while the solver is writing a batch."""
    with open(path, "rb") as stream:
        names = stream.readline().decode().split()
        dtype = np.dtype([(key, "<f8") for key in names])
        offset = stream.tell()
        count = (stream.seek(0, 2)-offset)//dtype.itemsize
        return np.memmap(stream, mode="r", offset=offset, dtype=dtype, shape=(count,))


def tracer_contact(x, fraction, xp=np):
    """Outermost downward crossing of half wind by mass."""
    crossing = (fraction[:-1] >= .5) & (fraction[1:] < .5)
    i = xp.where(crossing, xp.arange(len(crossing)), -1).max()
    r = centers(x)
    jump = xp.where(i >= 0, fraction[i]-fraction[i+1], 1.)
    return xp.where(i >= 0, r[i]+(r[i+1]-r[i])*(fraction[i]-.5)/jump, xp.nan)


def record(rows, i, t, dt, level, U, x, loss, cooling, gravity, ambient, lo=0):
    q = primitives(U, x, gravity)
    rho, v, pressure, wind = q.T
    mass = U[:, 0]
    thermal = (mass*pressure/rho).sum()/(GAMMA-1)
    kinetic = .5*(U[:, 1]*v).sum()
    contact = tracer_contact(x, wind, jnp)
    rho0 = ambient(centers(x)) if callable(ambient) else ambient
    index = jnp.arange(len(rho))
    s = jnp.where((rho > 1.1*rho0) & (wind < .5), index+1, 0).max()
    shock = jnp.where((s > 0) & (s < len(rho)), x[s], jnp.nan)
    cd = fs = cold = jnp.nan
    if cooling is not None:
        cutoff = cooling.t[0]
        temp = pressure/rho
        compressed = (rho > 4.1*rho0) & (temp < 1.2*cutoff)
        cold = jnp.where(compressed, mass-U[:, 3], 0.).sum()
        # Bisect the contiguous cold layer, excluding undisturbed inflow beyond the shock.
        warm = temp > 1.5*cutoff
        peak = jnp.where(compressed & (index < s), rho, 0.).argmax()
        a = jnp.where(warm & (index < peak), index+1, 0).max()
        b = jnp.where(warm & (index > peak), index, s).min()
        r = .5*(x[:-1]+x[1:])
        outer = r > .5*(x[a]+x[b])
        inner = r >= x[a]-.5*(shock-x[a])
        split = (a > 0) & (b > a) & (peak < s) & jnp.isfinite(shock)
        cd = jnp.where(split, jnp.where(inner & ~outer, loss, 0.).sum(), jnp.nan)
        fs = jnp.where(split, jnp.where(outer & (index < s), loss, 0.).sum(), jnp.nan)
    row = jnp.array([t, dt, level, loss.sum(), cd, fs, thermal, kinetic, U[:, 1].sum(),
                     contact, shock, cold, lo, lo+len(U)])
    return rows.at[i].set(row, mode="drop")
