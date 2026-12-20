"""One binary row per accepted step, with a single ASCII column header."""

from contextlib import nullcontext
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .physics import GAMMA
from .radial import centers, primitives

COLUMNS = "t dt level dE_rad dE_cd dE_fs E_th E_kin p_r R_cd R_fs M_cold"
BATCH = 4096


def history_file(path):
    """Reusing an open stream keeps the same history across mesh changes."""
    if path is None or hasattr(path, "write"):
        return nullcontext(path)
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


def shell_faces(q, cutoff, rho0, xp):
    """Contiguous cold layer around the densest cold cell and outer shock face."""
    rho = q[..., 0]
    warm = q[..., 2]/rho > 1.5*cutoff
    index = xp.arange(q.shape[-2])
    shock = xp.where(rho > 1.1*rho0, index+1, 0).max(-1)
    peak = xp.where(warm, 0., rho).argmax(-1, keepdims=True)
    start = xp.where(warm & (index < peak), index+1, 0).max(-1)
    end = xp.where(warm & (index > peak), index, shock[..., None]).min(-1)
    resolved = (start > 0) & (end > start) & (peak[..., 0] < shock)
    return start, end, shock, resolved


def tracer_contact(x, fraction, xp=np):
    """Outermost downward crossing of half wind by mass."""
    crossing = (fraction[:-1] >= .5) & (fraction[1:] < .5)
    i = xp.where(crossing, xp.arange(len(crossing)), -1).max()
    r = centers(x)
    jump = xp.where(i >= 0, fraction[i]-fraction[i+1], 1.)
    return xp.where(i >= 0, r[i]+(r[i+1]-r[i])*(fraction[i]-.5)/jump, xp.nan)


def record(rows, i, t, dt, level, U, x, loss, cooling, vc=0., rho0=1.):
    q = primitives(U, x, vc)
    rho, v, pressure, wind = q.T
    mass = U[:, 0]
    thermal = (mass*pressure/rho).sum()/(GAMMA-1)
    kinetic = .5*(U[:, 1]*v).sum()
    contact = tracer_contact(x, wind, jnp)
    cd = fs = shock = cold = jnp.nan
    if not vc:
        cutoff = cooling.t[0] if cooling is not None else 0.
        a, b, s, resolved = shell_faces(q, cutoff, rho0, jnp)
        shock = jnp.where((s > 0) & (s < len(rho)), x[s], jnp.nan)
        if cooling is not None:
            compressed = (rho > 4.1*rho0) & (pressure/rho < 1.2*cutoff)
            cold = jnp.where(compressed, mass-U[:, 3], 0.).sum()
            # The divider must stay inside the cold gas even for a thick cooling zone.
            r = .5*(x[:-1]+x[1:])
            outer = r > .5*(x[a]+x[b])
            inner = r >= x[a]-.5*(shock-x[a])
            split = resolved & (cold > 0.) & jnp.isfinite(shock)
            cd = jnp.where(split, jnp.where(inner & ~outer, loss, 0.).sum(), jnp.nan)
            fs = jnp.where(split, jnp.where(outer, loss, 0.).sum(), jnp.nan)
    row = jnp.array([t, dt, level, loss.sum(), cd, fs, thermal, kinetic, U[:, 1].sum(), contact, shock, cold])
    return rows.at[i].set(row, mode="drop")
