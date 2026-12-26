"""Advance a family of winds and shared controls to matched decision times."""

import fcntl
import json
from pathlib import Path

import numpy as np

from rincewind.advance import THERMAL_LIMIT
from rincewind.bubble import R_t, bubble
from rincewind.checkpoint import atomic, claim
from .pilot import check
from .stopping import CADENCE, DIFFUSIVITIES, FIRST, assess, decide, schedule


def _cases(winds):
    """Check the family before investing in any solves."""
    cases = {}
    physics, levels = set(), {}
    labels = None
    for name, (control, kwargs) in winds.items():
        for key in (name, control):
            if not key or Path(key).name != key or key == '..' or key in cases:
                raise ValueError(f"Invalid or duplicate case name {key!r}")
        if control == name:
            raise ValueError("Wind and control names must differ")
        opts = dict(fp=0., alpha=-2/3, face_budgets=True, checkpoint_minutes=15.)
        opts.update(kwargs)
        if {'checkpoint', 'end', 'frames', 'history'} & opts.keys():
            raise ValueError("The adaptive driver owns the checkpoint and output grid")
        if not opts['face_budgets'] or opts.get('parcel_edges') is None:
            raise ValueError("Adaptive winds require face budgets and parcel edges")
        edges = np.asarray(opts['parcel_edges'])
        if (edges.ndim != 1 or edges.size < 2 or edges[0] != 0
                or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0)):
            raise ValueError("Need increasing parcel mass edges starting at zero")
        if labels is not None and not np.array_equal(labels, edges):
            raise ValueError("Inconsistent parcel edges")
        labels = edges
        if opts['energy'] <= 0:
            raise ValueError("Supply powered winds only")
        physics.add((opts['sonic'], opts['energy'], opts['speed'], opts['alpha'], opts['fp'],
                     opts.get('conductivity', 0.), opts.get('spitzer', 0.), opts.get('saturation', 0.),
                     opts.get('cfl', .35), opts.get('thermal_limit', THERMAL_LIMIT),
                     opts.get('subcycle_enabled', True)))
        levels.setdefault(opts['n'], []).append(opts['diffusivity'])
        cases[control] = dict(opts, energy=0., speed=8., field_cells=0, precursor_cells=0)
        cases[control].pop("moving_budgets", None)
        cases[name] = opts
    if len(physics) != 1:
        raise ValueError("Provide one powered wind family")
    if any(tuple(sorted(pair)) != DIFFUSIVITIES for pair in levels.values()):
        raise ValueError(f"Supply both diffusivities {DIFFUSIVITIES} at each resolution")
    return cases


def _advance(task):
    """Publish one complete prefix. Another family may be using this control."""
    root, name, opts, end = task
    folder = root/'checkpoints'/name
    folder.mkdir(parents=True, exist_ok=True)
    path = root/f't{end:g}'/f'{name}.npz'
    with (folder/'archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if not (folder/'setup.txt').is_file():
                raise ValueError(f"Missing checkpoint setup for {path}")
            claim(folder, **opts)  # Verify input, solver and JAX identity even on reuse.
            return
        frames = round(end/CADENCE)
        run = bubble(**opts, checkpoint=folder, end=end, frames=frames)
        check(run)
        if len(run['t']) != frames+1 or run['t'][-1] != end:
            raise ValueError(f"Incomplete stage for {name}")
        with atomic(path, overwrite=False) as archive:
            np.savez_compressed(archive, **run)


def run_family(folder, winds, *, map_cases=map):
    """Advance a mapping of wind names to (control name, bubble kwargs).

    Return the last decision, including any hold. Supply the same family on
    restart. map_cases may be a pool's map with one worker per device. Only
    small case specifications cross process boundaries. Reuse a root and
    control names across families so controls can share their checkpoints.
    """
    cases = _cases(winds)
    root = Path(folder)
    key = min(winds)
    end = FIRST
    stages = schedule(cases[key]['speed'], R_t)
    while True:
        stage = root/f't{end:g}'
        stage.mkdir(parents=True, exist_ok=True)
        tasks = [(root, name, opts, end) for name, opts in cases.items()]
        list(map_cases(_advance, tasks))  # Wait for every matched archive.
        reviews = []
        for name, (control, _) in winds.items():
            with np.load(stage/f'{name}.npz') as wind, np.load(stage/f'{control}.npz') as ref:
                if float(wind['t'][-1]) != end:
                    raise ValueError(f"Wrong review age for {name}")
                reviews.append(assess(wind, ref))
        decision = decide(reviews)
        decision['cases'] = list(winds)
        with atomic(stage/f'{key}.decision.json') as out:
            out.write((json.dumps(decision, indent=2, allow_nan=False)+'\n').encode())
        if decision['action'] != 'continue':
            return decision
        following = decision['next_end']
        if following not in stages or following <= end:
            raise ValueError(f"Invalid extension from {end} to {following}")
        end = following
