"""Compare the matching part of the CPU and GPU pilots, even during a run."""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import clean, difference, read_case


def completed(folder):
    events = (folder/"events.jsonl").read_text().splitlines(keepends=True)
    rows = (json.loads(line) for line in events if line.endswith("\n"))
    return {r["case"]: r for r in rows if r["event"] in ("passed", "complete")}


def same_case(u, v):
    """Allow roundoff only in the derived accretion rate and scaled parcel edges."""
    inputs, m, edges = u["base"]
    other, n, labels = v["base"]
    tol = 64*np.finfo(float).eps
    if (inputs != other or u["model"] != v["model"] or u["stats"]["n"] != v["stats"]["n"]
            or not np.isclose(m, n, rtol=tol, atol=0)):
        return False
    if edges is None or labels is None:
        return edges is labels
    return len(edges) == len(labels) and np.allclose(
        np.frombuffer(edges, dtype=np.float64)/m, np.frombuffer(labels, dtype=np.float64)/n,
        rtol=tol, atol=0)


def compare(cpu, gpu):
    if (cpu/"sources.sha256").read_bytes() != (gpu/"sources.sha256").read_bytes():
        raise ValueError("The source manifests differ")
    left, right = completed(cpu), completed(gpu)
    for key, a in left.items():
        if key not in right:
            continue
        b = right[key]
        out = dict(case=key, cpu_wall_s=a["wall_s"], gpu_wall_s=b["wall_s"],
                   wall_speedup=a["wall_s"]/b["wall_s"])
        if "advance_s" in a:
            out.update(cpu_advance_s=a["advance_s"], gpu_advance_s=b["advance_s"],
                       advance_speedup=a["advance_s"]/b["advance_s"],
                       step_delta=a["steps"]-b["steps"], substep_delta=a["substeps"]-b["substeps"])
        if key != "smoke" and a["event"] == "complete":
            u, v = (read_case(folder/f"{key}.npz") for folder in (cpu, gpu))
            if not same_case(u, v):
                raise ValueError(f"Parameters or labels differ for {key}")
            delta = difference(u, v)
            for name in ("coarse", "fine", "refinement"):
                del delta[name]
            out.update(cpu_minus_gpu=delta, flags_cpu=u["stats"]["flags"], flags_gpu=v["stats"]["flags"])
        yield clean(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(compare(args.cpu, args.gpu)), indent=2, allow_nan=False))
