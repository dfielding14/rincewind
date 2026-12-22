"""Measure single-wind scaling and simultaneous winds on a fixed set of CPU cores.

Only the standard library may be imported before a worker sets its affinity.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
from statistics import median
from time import perf_counter, process_time, time
import traceback

SIZES = (16384, 65536, 4096)
CORES = (1, 2, 4, 8, 16)


def cpu_groups(allowed, cores, workers):
    cpus = sorted(allowed)
    if cores < 1 or workers < 1 or cores*workers > len(cpus):
        raise ValueError("Not enough CPUs in the selected affinity mask")
    return [cpus[i*cores:(i+1)*cores] for i in range(workers)]


def layouts():
    # Measure single-wind latency without other benchmark workers first.
    for n in SIZES:
        for cores in CORES:
            yield n, cores, 1
    for n in (4096, 16384):
        for cores in CORES[:-1]:
            yield n, cores, 16//cores


def launch(n, barrier):
    """Run the unmodified pilot physics, warming through the first output interval."""
    import numpy as np
    from rincewind.bubble import bubble
    from study.pilot import check

    # Keep launch cost bounded as both cell count and steps per unit time grow.
    end = .004*min(1., 4096/n)**2
    clocks = []

    def progress(t, steps, seconds):
        if t == 0:
            return
        if not clocks:
            barrier.wait()
        clocks.append((perf_counter(), process_time(), seconds))

    run = bubble(sonic=10., energy=30., speed=8., fp=0., alpha=0., diffusivity=.001,
                 n=n, inflow_cells=n//256, field_cells=n//256, cooling_cells=n//32,
                 face_budgets=True, parcel_edges=np.linspace(0., 16., 1601),
                 end=end, frames=4, cfl=.35, progress=progress)
    check(run)
    if run["t"][-1] != end or len(clocks) != 4:
        raise RuntimeError("Incomplete launch window")
    samples = []
    for i, (a, b) in enumerate(zip(clocks, clocks[1:]), start=1):
        sample = dict(start=a[0], finish=b[0], cpu_s=b[1]-a[1], advance_s=b[2]-a[2])
        for key in ("steps", "substeps", "retries"):
            sample[key] = int(run[key][i+1]-run[key][i])
        samples.append(sample)
    U = run["U"][-1]
    return dict(samples=samples, start_t=end/4, end_t=end, mass=float(U[:, 0].sum()),
                energy=float(U[:, 2].sum()), radiated=float(run["radiated"][-1]),
                wind_mass=float(U[:, 3].sum()), min_density=float(run["q"][-1, :, 0].min()))


def patch(n, archive, barrier):
    """Repeat an identical, synthetic shell kernel three times on each worker."""
    from study.cpu_patch import make_patch
    run = make_patch(n, archive)
    run(1)
    samples = []
    for _ in range(3):
        barrier.wait()
        start, cpu = perf_counter(), process_time()
        result = run(min(256, 2097152//n))
        finish = perf_counter()
        samples.append(dict(start=start, finish=finish, cpu_s=process_time()-cpu,
                            advance_s=finish-start, steps=result.pop("steps")))
    return dict(samples=samples, **result)


def setup(barrier):
    global ready
    ready = barrier


def worker(cpus, n, archive):
    try:
        os.sched_setaffinity(0, cpus)
        os.environ["OMP_NUM_THREADS"] = str(len(cpus))
        import jax
        import jaxlib
        import rincewind  # Enables FP64.
        if (jax.default_backend() != "cpu" or len(jax.devices()) != 1 or not jax.config.jax_enable_x64 or
                set(cpus) != os.sched_getaffinity(0)):
            raise RuntimeError("Expected an affined, FP64 CPU process")
        data = dict(cpus=cpus, jax=jax.__version__, jaxlib=jaxlib.__version__)
        data["launch"] = launch(n, ready)
        # Do not let another worker's compilation overlap the timed launch.
        ready.wait()
        if archive:
            try:
                data["patch"] = patch(n, archive, ready)
            except Exception:
                # A failed optional microbenchmark must not discard the real wind.
                ready.abort()
                data["patch_error"] = traceback.format_exc()
        data["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return data
    except BaseException:
        ready.abort()
        raise


def aggregate(records, kind):
    """Synchronous throughput uses the elapsed span across all workers."""
    lanes = [row[kind]["samples"] for row in records]
    if not lanes or any(len(lane) != 3 for lane in lanes):
        raise ValueError("Expected three measured samples per worker")
    spans = [max(s["finish"] for s in group)-min(s["start"] for s in group)
             for group in zip(*lanes)]
    if any(s <= 0 for s in spans):
        raise ValueError("Invalid interval")
    # The launch samples form one continuous interval. Patch repeats are independent.
    if kind == "launch":
        elapsed = max(lane[-1]["finish"] for lane in lanes)-min(lane[0]["start"] for lane in lanes)
        windows_s = len(lanes)/elapsed
    else:
        windows_s = len(lanes)/median(spans)
    wall = [sum(s["finish"]-s["start"] for s in lane) for lane in lanes]
    cpu = [sum(s["cpu_s"] for s in lane) for lane in lanes]
    combine = sum if kind == "launch" else median
    advances = [combine(s["advance_s"] for s in lane) for lane in lanes]
    steps = [combine(s["steps"] for s in lane) for lane in lanes]
    return dict(advance_s=median(advances), cores_used=sum(cpu)/sum(wall), windows_s=windows_s,
                ms_step=median(1000*t/count for t, count in zip(advances, steps)))


def matches(a, b):
    """Require identical integration work and close end-state scalars for speedups."""
    counts = ("steps", "substeps", "retries")
    return (len(a["samples"]) == len(b["samples"]) and
            all(x.get(k) == y.get(k) for x, y in zip(a["samples"], b["samples"]) for k in counts)
            and a.keys() == b.keys() and
            all(math.isclose(a[k], b[k], rel_tol=1e-9, abs_tol=1e-12) for k in a if k != "samples"))


def report(rows):
    refs = {}
    for row in rows:
        n, cores, workers = row["n"], row["cores"], row["workers"]
        if "error" in row:
            continue
        for kind in ("launch", "patch"):
            if not all(kind in item for item in row["records"]):
                continue
            stat = aggregate(row["records"], kind)
            key = (n, kind)
            if cores == workers == 1:
                refs[key] = row["records"][0][kind], stat
            reference, base = refs.get(key, (None, None))
            valid = reference is not None and all(matches(reference, item[kind]) for item in row["records"])
            yield dict(n=n, kind=kind, cores=cores, workers=workers, matched=valid, **stat,
                       speedup=base["advance_s"]/stat["advance_s"] if valid else None,
                       throughput_ratio=stat["windows_s"]/base["windows_s"] if valid else None)


def benchmark(path, archive):
    allowed = os.sched_getaffinity(0)
    if len(allowed) != 16 or os.environ.get("SLURM_CPUS_PER_TASK") != "16":
        raise RuntimeError(f"Expected one 16-CPU Slurm task, affinity = {sorted(allowed)}")
    if archive and not archive.is_file():
        raise FileNotFoundError(archive)
    ctx = mp.get_context("spawn")
    with path.open("x") as out:
        for n, cores, workers in layouts():
            print(f"N={n}  {workers} workers x {cores} cores", flush=True)
            groups = cpu_groups(allowed, cores, workers)
            barrier = ctx.Barrier(workers, timeout=300)
            started = time()
            row = dict(n=n, cores=cores, workers=workers, host=platform.node(),
                       job=os.environ.get("SLURM_JOB_ID"), epoch=started)
            try:
                with ProcessPoolExecutor(workers, mp_context=ctx, initializer=setup,
                                         initargs=(barrier,)) as pool:
                    jobs = [pool.submit(worker, cpus, n, archive) for cpus in groups]
                    row["records"] = [job.result() for job in jobs]
                print(aggregate(row["records"], "launch"), flush=True)
                for record in row["records"]:
                    if "patch_error" in record:
                        print(record["patch_error"], flush=True)
            except Exception:
                row["error"] = traceback.format_exc()
                print(row["error"], flush=True)
            row["wall_s"] = time()-started
            print(json.dumps(row, allow_nan=False), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--patch-archive", type=Path)
    args = parser.parse_args()
    if args.run:
        benchmark(args.log, args.patch_archive)
    with args.log.open() as stream:
        rows = [json.loads(line) for line in stream if line.endswith("\n")]
    print("     N   test cores workers  used  adv_ms/step  speedup  windows/s  throughput_ratio")
    for row in report(rows):
        speed, rate = (f"{row[k]:.2f}" if row["matched"] else "CHECK"
                       for k in ("speedup", "throughput_ratio"))
        print(f'{row["n"]:6} {row["kind"]:>6} {row["cores"]:5} {row["workers"]:7} '
              f'{row["cores_used"]:5.2f} {row["ms_step"]:12.3f} {speed:>7} '
              f'{row["windows_s"]:10.3f} {rate:>8}')
    errors = [(r["n"], r["cores"], r["workers"]) for r in rows
              if "error" in r or any("patch_error" in item for item in r["records"])]
    if errors:
        raise SystemExit(f"Missing timings for (cells, cores, workers) {errors}. See the log for details.")


if __name__ == "__main__":
    main()
