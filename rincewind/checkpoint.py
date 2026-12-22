"""Save the full solver state at every output, so the same command continues a stopped run."""

from hashlib import sha256
import json
import os
from pathlib import Path

import jax
import numpy as np


def claim(folder, *, end=None, frames=None, progress=None, history=None, **setup):
    """Keep one run per folder. It may get longer, but its other options and its code may not change."""
    if history is not None:
        raise ValueError("A checkpointed run cannot write a step history")
    folder = Path(folder)
    code = b"".join(path.read_bytes() for path in sorted(Path(__file__).parent.glob("*.py")))
    setup.update(code=sha256(code).hexdigest(), jax=jax.__version__)
    lines = {f"{key} = {json.dumps(value, default=lambda array: array.tolist())}" for key, value in setup.items()}
    record = folder/"setup.txt"
    if not record.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with record.open("x") as out:  # Fails if another job claims the folder first.
            out.write("\n".join(sorted(lines)))
    changed = {line.split(" = ")[0] for line in lines ^ set(record.read_text().splitlines())}
    if changed:
        raise ValueError(f"{folder} holds a run with a different {', '.join(sorted(changed))}")
    return folder


def save(path, state, **extra):
    """Rename only once the data are on disk, so a killed job never leaves a broken output."""
    partial = path.with_suffix(".partial")
    with partial.open("wb") as out:
        np.savez(out, *jax.tree.leaves(state), **extra)
        out.flush()
        os.fsync(out.fileno())
    partial.replace(path)


def load(path, like):
    """Read a state back into the same nested structure as the one in memory."""
    leaves, structure = jax.tree.flatten(like)
    with np.load(path) as data:
        state = jax.tree.unflatten(structure, [data[f"arr_{i}"] for i in range(len(leaves))])
        return state, float(data["seconds"]), data["events"]
