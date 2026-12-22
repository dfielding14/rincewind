"""Measure local resolution on saved meshes. Run python -m study.resolution FILE.npz."""

import argparse
from functools import lru_cache
import json

import numpy as np

from rincewind.inflow import sonic_flow
from rincewind.mesh import shell_bounds
from rincewind.physics import Cooling, GAMMA
from rincewind.radial import centers


@lru_cache(maxsize=16)
def _background(rin, rout, vc, sonic, knots):
    """Rebuild wind.density_reference and the exact unperturbed profile once per flow."""
    profile, _, _ = sonic_flow(rin, rout, vc, sonic, Cooling(*np.reshape(knots, (-1, 2)).T))
    radii = np.geomspace(rin, rout, 1025)
    return profile, np.log(radii), profile(radii)[:, 0]


def measure(run):
    """Summarize the achieved mesh in a bubble archive, using None for missing data.

    The initial inflow length is evaluated at Tcut. Later inflow samples use
    |v| tcool at the unique rising 1.5 Tcut crossing in unshocked accreting
    gas. Both it and the inner Field length use the wider adjacent cell.
    Cooling percentiles pool warm cells between the shell and a persistent
    shock, using the mesh's upstream sample two cells beyond its density
    proxy. Flag disagreements over two cells between proxy and measured jump.
    Other percentiles pool snapshots. Losses are assigned to the cells
    at the end of each snapshot interval, so the radiation fraction is an
    estimate. Final shell masses are in M0 for bubble runs.
    """
    times, edges, states = run["t"], run["edges"], run["q"]
    curve = Cooling(*run["cooling"].T)
    cut, rate = curve.t[0], curve.rate[0]
    cold = 1.5*cut
    rsrc, sonic, rc = map(float, (run["rsrc"], run["sonic"], run["inflow_cut"]))
    nf, nc = float(run["field_cells"]), float(run["cooling_cells"])
    k0, D, sp, sat = (float(run[k]) for k in ("conductivity", "diffusivity", "spitzer", "saturation"))
    n = states.shape[1]
    budget = n//4 - n//10 - n//32
    front = run.get("shock_radius", np.full_like(times, np.nan, dtype=float))
    losses = run.get("shell_radiated")
    initial = None
    if np.isfinite(sonic):
        profile, log_r, density = _background(edges[0, 0], edges[0, -1], float(run["vc"]),
                                              sonic, tuple(run["cooling"].ravel()))
        if np.isfinite(rc):
            rho0, v0, _ = profile(rc)
            j = np.searchsorted(edges[0], rc) - 1
            initial = float(abs(v0)*cut/((GAMMA-1)*rho0*rate*np.diff(edges[0])[j]))
    else:
        uniform = float(run["rho0"])

    shell = np.zeros(len(times), dtype=bool)
    samples = {name: [] for name in ("inflow_edge", "field", "shell", "warm", "cooling")}
    ambiguous = detached = missing = mismatch = floor = over = monitored = 0
    below = total = 0.
    for i, (x, q, jump) in enumerate(zip(edges, states, front)):
        dx, r = np.diff(x), centers(x)
        rho, v, p, wind = q.T
        T = p/rho
        ref = np.interp(np.log(r), log_r, density) if np.isfinite(sonic) else uniform
        start = np.searchsorted(x, rsrc)
        _, a, b, s = shell_bounds(q, ref, cut, start, xp=np)
        a, b = int(a), int(b)
        # A displaced inflow front can be inside the source. Reject swept gas.
        if i and np.isfinite(sonic):
            upstream = (wind < .5) & (v < 0) & (x[:-1] >= x[s])
            if np.isfinite(jump):
                upstream &= x[:-1] >= jump
            loc = np.flatnonzero(upstream[:-1] & upstream[1:] & (T[:-1] < cold) & (T[1:] >= cold))
            if len(loc) == 1:
                j = loc[0]
                f = (cold-T[j])/(T[j+1]-T[j])
                d, speed = (1-f)*q[j, :2] + f*q[j+1, :2]
                length = abs(speed)*cold/((GAMMA-1)*d*curve.rate_at(cold, np))
                samples["inflow_edge"].append(length/max(dx[j], dx[j+1]))
            elif len(loc) > 1:
                ambiguous += 1

        if b <= a:
            continue
        shell[i] = True
        samples["shell"].append(b-a)
        # A compressed band need not have hot gas on both sides.
        if not (0 < a < b < n and T[a-1] >= cold and T[b] >= cold):
            detached += 1
            continue
        edge_p = p[a-1]
        kappa = k0 + D*edge_p/cut
        electron = sp*cut**2.5
        if sat:
            grad = abs(T[a]-T[a-1])/(r[a]-r[a-1])
            electron /= 1 + electron*grad/(5*sat*edge_p*np.sqrt(cut))
        field = np.sqrt((kappa+electron)*cut**3/rate)/edge_p
        if field > 0:
            samples["field"].append(field/max(dx[a-1], dx[a]))

        # Mirror mesh.redistribute's local length and budget using its density
        # proxy s. Only a measured jump can delimit the physical warm layer.
        u = min(s+2, n-1)
        relative = abs(v-v[u])*rho[u]/np.maximum(rho-rho[u], .1*rho[u])
        length = relative*T/((GAMMA-1)*rho*curve.rate_at(T, np))
        if nf and s > b and budget > 0:
            c = x[n//2]
            coarse = min(min(.1*c, .8*(c-rsrc))/(n//2-start), .04*(x[-1]-c)/(n-n//2))
            h = min(coarse, field/nf)
            local = length[b:s]/nc
            width = 2*(x[s]-x[b])/budget
            target = np.minimum(np.minimum(local, width), h+2.5*(r[b:s]-x[b])/nc)
            monitored += 1
            floor += int(np.any(local < h))
            over += int(np.sum(dx[b:s]/np.maximum(h, target)) > budget)
        j = np.searchsorted(x, jump)
        if np.isfinite(jump) and abs(j-s) > 2:
            mismatch += 1
        if j >= n or j < b or x[j] != jump or np.any(T[b:j] < cold):
            missing += 1
            continue
        samples["warm"].append(j-b)
        cells = length[b:j]/dx[b:j]
        samples["cooling"].extend(cells)
        if i and losses is not None and nf:
            dE = losses[i, b:j]-losses[i-1, b:j]
            below += dE[cells < nc].sum()
            total += dE.sum()

    onset = np.flatnonzero(shell[:-1] & shell[1:])
    mass, _, _, ejecta = run["U"][-1, a:b].sum(axis=0)/(float(run["inflow"]) or 1.)
    out = dict(initial_inflow_cells=initial, t_shell=float(times[onset[0]]) if onset.size else None,
               shell_mass=float(mass), shell_ambient=float(mass-ejecta), shell_ejecta=float(ejecta),
               ambiguous_inflow_frames=ambiguous, shell_without_hot_edges_frames=detached,
               missing_warm_layer_frames=missing, shock_proxy_mismatch_frames=mismatch,
               monitored_layer_frames=monitored,
               cooling_floor_frames=floor, layer_budget_exceeded_frames=over,
               warm_loss_fraction_below_target=float(below/total) if total > 0 else None)
    if b > a and "parcel_t_shock" in run and "parcel_r" in run and float(run["inflow"]) > 0:
        # A time series can lose the front altogether without internal gaps
        # in the recorded labels. Compare to the actual cold band at the end.
        r = run["parcel_r"][-1]
        inside = (r >= x[a]) & (r < x[b])
        dm = np.diff(run["parcel_edges"])/float(run["inflow"])
        out["shell_labeled_ambient"] = float(dm[inside].sum())
        out["shell_untagged_ambient"] = float(dm[inside & ~np.isfinite(run["parcel_t_shock"])].sum())
    for name, values in samples.items():
        out[name+"_samples"] = len(values)
        for percentile in (10, 50):
            key = f"{name}_cells_p{percentile}"
            out[key] = float(np.percentile(values, percentile)) if values else None
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    with np.load(parser.parse_args().archive) as archive:
        print(json.dumps(measure(archive), indent=2, allow_nan=False))
