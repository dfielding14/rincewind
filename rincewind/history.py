"""One binary row per accepted step, with a single ASCII column header."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .mesh import shell_bounds, tracer_contact
from .physics import GAMMA
from .radial import centers, primitives

COLUMNS = "t dt level dE_rad dE_cd dE_fs E_th E_kin p_r R_cd R_fs M_cold lo hi"
BATCH = 4096


def history_file(path):
    """Start one history at a Python-supplied path or in a stream opened by the CLI."""
    if hasattr(path, "write"):
        stream = path
    else:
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


def record(rows, i, t, dt, level, U, x, loss, cooling, gravity, ambient, lo=0, source_end=0,
           *, geometry=None):
    q = primitives(U, x, gravity, geometry=geometry)
    rho, v, pressure, wind = q.T
    mass = U[:, 0]
    thermal = (mass*pressure/rho).sum()/(GAMMA-1)
    kinetic = .5*(U[:, 1]*v).sum()
    contact = tracer_contact(x, wind, jnp, geometry=geometry)
    rho0 = ambient(centers(x, geometry=geometry)) if callable(ambient) else ambient
    index = jnp.arange(len(rho))
    cutoff = cooling.cutoff if cooling is not None else 0.
    swept, a, b, s = shell_bounds(q, rho0, cutoff, source_end)
    shock = jnp.where((s > 0) & (s < len(rho)), x[s], jnp.nan)
    cd = fs = cold = jnp.nan
    if cooling is not None:
        compressed = swept & (rho > 4.1*rho0) & (pressure/rho < 1.2*cutoff)
        cold = jnp.where(compressed, mass-U[:, 3], 0.).sum()
        r = .5*(x[:-1]+x[1:])
        outer = r > .5*(x[a]+x[b])
        inner = r >= x[a]-.5*(shock-x[a])
        split = (a > 0) & (b > a) & jnp.isfinite(shock)
        cd = jnp.where(split, jnp.where(inner & ~outer, loss, 0.).sum(), jnp.nan)
        fs = jnp.where(split, jnp.where(outer & (index < s), loss, 0.).sum(), jnp.nan)
    row = jnp.array([t, dt, level, loss.sum(), cd, fs, thermal, kinetic, U[:, 1].sum(),
                     contact, shock, cold, lo, lo+len(U)])
    return rows.at[i].set(row, mode="drop")
