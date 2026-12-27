"""Save the full solver state, so the same command continues a stopped run."""

from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import BadZipFile

import jax
import numpy as np

OUTPUTS = "[0-9]"*5 + ".npz"


@contextmanager
def atomic(path, overwrite=True):
    """Rename only once the data are on disk, so a killed job never leaves a broken file."""
    partial = path.with_suffix(".partial")
    with partial.open("wb") as out:
        yield out
        out.flush()
        os.fsync(out.fileno())
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} appeared during the run. The results are in {partial}")
    partial.replace(path)


def code_digest():
    return sha256(b"".join(path.read_bytes() for path in sorted(Path(__file__).parent.glob("*.py")))).hexdigest()


def claim(folder, *, end=None, frames=None, checkpoint_minutes=None, progress=None, history=None, **setup):
    """Keep one run per folder. It may get longer, but its other options and its code may not change."""
    if history is not None:
        raise ValueError("A checkpointed run cannot write a step history")
    if setup.get("cold_profile") is not None:
        raise ValueError("Cannot serialize cold_profile for a checkpoint")
    if setup.get("clouds") is not None:
        setup["clouds"] = setup["clouds"].metadata(checkpoint=True)
    folder = Path(folder)
    setup.update(code=code_digest(), jax=jax.__version__)

    def encode(value):
        return asdict(value) if is_dataclass(value) else value.tolist()

    lines = {f"{key} = {json.dumps(value, default=encode)}" for key, value in setup.items()}
    record = folder/"setup.txt"
    if not record.exists():
        if any(folder.glob(OUTPUTS)):
            raise ValueError(f"{folder} has outputs but no setup.txt, so they may come from another run")
        folder.mkdir(parents=True, exist_ok=True)
        with record.open("x") as out:  # Fails if another job claims the folder first.
            out.write("\n".join(sorted(lines)))
    changed = {line.split(" = ")[0] for line in lines ^ set(record.read_text().splitlines())}
    if changed:
        raise ValueError(f"{folder} holds a run with a different {', '.join(sorted(changed))}")
    return folder


def check_clouds(folder, model):
    """Guard direct calls to simulate, which accept a previously claimed folder."""
    expected = model.metadata(checkpoint=True) if model is not None else None
    record = Path(folder)/"setup.txt"
    setup = dict(line.split(" = ", 1) for line in record.read_text().splitlines()) if record.exists() else {}
    if model is None and setup.get("clouds", "null") == "null":
        return
    if "clouds" not in setup:
        raise ValueError("First claim the checkpoint folder with the clouds model")
    if json.loads(setup["clouds"]) != expected:
        raise ValueError(f"{folder} holds a run with different clouds")
    if setup.get("code") != json.dumps(code_digest()) or setup.get("jax") != json.dumps(jax.__version__):
        raise ValueError(f"{folder} holds a cloud run with different code or JAX")


def lock(folder):
    """Let only one job write here. The system frees the lock however the job ends."""
    held = (folder/"setup.txt").open("a")
    try:
        fcntl.lockf(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        raise ValueError(f"Another job is writing to {folder}") from error
    return held


def save(folder, i, stop, state, seconds, crossings):
    """Write output i, or a state on the way to it. Each save replaces the last."""
    with atomic(folder/f"{i:05d}.npz") as out:
        np.savez(out, *jax.tree.leaves(state), stop=stop, seconds=seconds,
                 events=np.concatenate([np.empty((0, 3)), *crossings]))


def load(folder, i, stop, like):
    """Read output i as (state, seconds, events, finished). Return None if the run stopped before it."""
    path = folder/f"{i:05d}.npz"
    leaves, structure = jax.tree.flatten(like)
    try:
        with np.load(path) as data:
            state = jax.tree.unflatten(structure, [data[f"arr_{k}"] for k in range(len(leaves))])
            target, seconds, events = float(data["stop"]), float(data["seconds"]), data["events"]
    except (FileNotFoundError, BadZipFile, EOFError, ValueError):
        if any(other.name > path.name for other in folder.glob(OUTPUTS)):
            raise ValueError(f"{path} is missing or damaged. Delete every later output to continue from there") from None
        return None
    if not np.isclose(target, stop, rtol=1.e-11, atol=0.):
        raise ValueError(f"{path} is for t={target:.9g}, not {stop:.9g}. Keep the original output interval")
    return state, seconds, events, state.t == target
