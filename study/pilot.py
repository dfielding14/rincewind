"""One bounded, sequential convergence pilot on an allocated CPU or GPU."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter, time
import traceback
from zipfile import ZipFile

import jax
import jaxlib
import numpy as np
import scipy

from examples import validate
from rincewind.bubble import bubble


def cases(backend):
    """Time a common pair, then prioritize complementary regimes."""
    flat = (10, 0., "flat")
    steep = (10, -2/3, "m23")
    source = (1, -2/3, "m23")
    rising = (10, .5, "p12")
    # Front-load difficult source and cooling cases ahead of fine resolutions.
    order = [flat, source, steep] if backend == "cpu" else [flat, rising]
    for n in (256, 512, 1024, 2048):
        for sonic, alpha, tag in order:
            for power in (30., 0.):
                kind = "wind" if power else "control"
                name = f"s{sonic}-{tag}-n{n}-{kind}"
                m = 16 if sonic == 10 else 40
                yield name, dict(sonic=float(sonic), energy=power, speed=8., alpha=alpha, fp=0.,
                                 n=n, end=3., frames=240, cfl=.35, diffusivity=1.e-3,
                                 inflow_cells=n//256, field_cells=n//256 if power else 0,
                                 cooling_cells=n//32, face_budgets=True,
                                 parcel_edges=np.linspace(0., m, m*100+1))


def check(run):
    """Check snapshot integrity including an independent source volume budget."""
    q = run["q"]
    if (q.dtype != np.float64 or run["U"].dtype != np.float64
            or not np.isfinite(q).all() or not np.all(q[:, :, ::2] > 0)
            or not np.all(np.diff(run["edges"], axis=1) > 0)
            or run["thermal_peak"].max() > run["thermal_limit"]
            or not np.all(np.isfinite(run["residual"]))):
        raise RuntimeError("Failed precision, mesh or thermodynamic checks")
    if "launch_flux" in run:
        inside = run["edges"][0, 1:] <= run["rsrc"]
        u = run["U"][:, inside].sum(axis=1)
        defect = u-u[0]-run["t"][:, None]*run["source"]+run["launch_flux"]-run["inner_flux"]
        defect[:, 2] += run["shell_radiated"][:, inside].sum(axis=1)
        # Radial momentum also has pressure-geometry and gravity source terms.
        scale = run["t"][-1]*run["injection"][[0, 2, 0]]
        if not np.all(abs(defect[:, [0, 2, 3]]) <= 1.e-8*scale):
            raise RuntimeError(f"Source budget mismatch {abs(defect).max(axis=0)}")


def record(folder, **values):
    row = json.dumps(dict(epoch=time(), **values), allow_nan=False)
    print(row, flush=True)
    with (folder/"events.jsonl").open("a") as log:
        print(row, file=log)


def run_case(folder, name, options):
    start = perf_counter()
    record(folder, case=name, event="start")
    last = start
    initial = None

    def progress(t, steps, seconds):
        nonlocal last, initial
        now = perf_counter()
        if t == 0:
            initial = now-start
        if t == 0 or now-last > 45:
            record(folder, event="progress", case=name, t=t, steps=steps,
                   elapsed_s=now-start, advance_s=seconds)
            last = now

    run = bubble(**options, progress=progress)
    done = perf_counter()
    check(run)
    if run["t"][-1] != options["end"]:
        raise RuntimeError("Incomplete integration")
    write_start = perf_counter()
    if name != "smoke":
        path = folder/(name+".npz")
        tmp = path.with_suffix(".partial")
        with tmp.open("xb") as out:
            np.savez_compressed(out, **run)
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise IOError("Failed archive checksum")
        tmp.rename(path)
    device_stats = jax.devices()[0].memory_stats() or {}
    record(folder, event="complete", case=name, advance_s=run["seconds"], setup_and_jit_s=initial,
           simulate_s=done-start, save_and_check_s=perf_counter()-write_start,
           wall_s=perf_counter()-start, steps=int(run["steps"][-1]), substeps=int(run["substeps"][-1]),
           retries=int(run["retries"][-1]), radiated=float(run["radiated"][-1]),
           max_residual=abs(run["residual"]).max(axis=0).tolist(),
           last_label_shocked=bool(np.isfinite(run["parcel_t_shock"][-1])),
           process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           device_peak_bytes=device_stats.get("peak_bytes_in_use"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "gpu"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"events.jsonl").exists():
        raise FileExistsError("Use a new pilot folder")
    if jax.default_backend() != args.backend or not jax.config.jax_enable_x64 or len(jax.devices()) != 1:
        raise RuntimeError(f"Expected one FP64 {args.backend} device, saw {jax.devices()}")
    record(folder, event="environment", host=platform.node(), device=jax.devices()[0].device_kind,
           python=platform.python_version(), jax=jax.__version__, jaxlib=jaxlib.__version__,
           scipy=scipy.__version__, numpy=np.__version__, job=os.getenv("SLURM_JOB_ID"))
    run_case(folder, "smoke", dict(sonic=10., energy=30., speed=8., alpha=0., n=2048, end=.01,
                                   frames=4, diffusivity=5.e-5, inflow_cells=8, field_cells=8,
                                   cooling_cells=64, parcel_edges=np.linspace(0., 12., 1201)))
    for test in (validate.check_transport, validate.check_shock, validate.check_uniform, validate.check_fallback):
        start = perf_counter()
        record(folder, event="start", case=test.__name__)
        test()
        record(folder, event="passed", case=test.__name__, wall_s=perf_counter()-start)
    failures = []
    deadline = int(os.environ.get("SLURM_JOB_END_TIME", 0))
    for name, options in cases(args.backend):
        if deadline and deadline-time() < 150:
            record(folder, event="time_limit_near", next_case=name)
            break
        try:
            run_case(folder, name, options)
        except (FloatingPointError, RuntimeError) as exc:
            traceback.print_exc()
            failures.append(name)
            record(folder, event="failed", case=name, error=str(exc))
            if len(failures) >= 3:
                raise
    record(folder, event="finished", failures=failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
