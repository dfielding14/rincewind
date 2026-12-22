"""Repeat the 65,536-cell CPU timing windows on one GPU in FP64."""
import argparse
import json
import os
from pathlib import Path
import platform
from threading import Barrier
from time import perf_counter

from .cpu_scale import aggregate, launch, matches, patch

N = 65536


def ms_per_step(data, kind):
    return aggregate([{kind: data}], kind)["ms_step"]


def cpu_reference(stream):
    refs = {}
    for row in map(json.loads, stream):
        if row["n"] != N or row["workers"] != 1 or "error" in row:
            continue
        record, = row["records"]
        if "launch" in record and "patch" in record:
            refs[row["cores"]] = record
    if not refs:
        raise ValueError(f"Expected a completed {N}-cell CPU launch and patch benchmark")
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.cpu.open() as stream:
        cpu = cpu_reference(stream)
    import jax
    import jaxlib
    import rincewind  # Enables FP64.

    devices = jax.devices()
    if len(devices) != 1 or jax.default_backend() != "gpu" or not jax.config.jax_enable_x64:
        raise RuntimeError(f"Expected one FP64 GPU, saw {devices}")
    device, = devices
    meta = dict(n=N, host=platform.node(), device=device.device_kind, jax=jax.__version__,
                jaxlib=jaxlib.__version__, job=os.getenv("SLURM_JOB_ID"), reference=args.cpu.name)
    print(meta, flush=True)
    barrier = Barrier(1)
    with args.output.open("x") as out:
        for repeat in range(3):
            for kind in ("launch", "patch"):
                start = perf_counter()
                data = launch(N, barrier) if kind == "launch" else patch(N, args.archive, barrier)
                elapsed = perf_counter()-start
                gpu_ms = ms_per_step(data, kind)
                comparison = {}
                for cores, ref in cpu.items():
                    valid = matches(ref[kind], data)
                    cpu_ms = ms_per_step(ref[kind], kind)
                    comparison[cores] = dict(matched=valid, cpu_ms=cpu_ms,
                                             speedup=cpu_ms/gpu_ms if valid else None)
                row = dict(**meta, repeat=repeat+1, kind=kind, wall_s=elapsed, data=data,
                           gpu_ms=gpu_ms, cpu=comparison)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(kind, repeat+1, gpu_ms, "ms/step", comparison, flush=True)


if __name__ == "__main__":
    main()
