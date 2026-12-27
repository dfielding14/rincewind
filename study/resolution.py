"""Measure local resolution on saved meshes. Run python -m study.resolution FILE.npz."""

import argparse
from functools import lru_cache
import json

import numpy as np

from rincewind.geometry import from_run
from rincewind.inflow import sonic_flow
from rincewind.mesh import (cooling_scales, field_length, field_spacing, has_inner_edge, layer_spacing,
                            precursor_grid, precursor_scale, shell_bounds, shell_cells, spacing_at_contact)
from rincewind.physics import COLD, GAMMA, Cooling, Transport
from rincewind.radial import centers


@lru_cache(maxsize=16)
def _background(rin, rout, vc, sonic, knots, geometry=None):
    """Rebuild wind.density_reference and the exact unperturbed profile once per flow."""
    tube = {} if geometry is None else dict(geometry=geometry)
    profile, _ = sonic_flow(rin, rout, vc, sonic, Cooling(*np.reshape(knots, (-1, 2)).T), **tube)
    radii = np.geomspace(rin, rout, 1025)
    return profile, np.log(radii), profile(radii)[:, 0]


def measure(run):
    """Summarize the achieved mesh in a bubble archive, using None for missing data.

    The initial inflow length is evaluated at Tcut. Later inflow samples use
    |v| tcool at the unique rising 1.5 Tcut crossing in unshocked accreting
    gas. Both it and the inner Field length use the wider adjacent cell.
    The inner crossing remains measurable when the outer gas is cold.
    Cooling percentiles pool warm cells between the shell and a persistent
    shock, using the mesh's upstream sample two cells beyond its density
    proxy. Flag disagreements over two cells between proxy and measured jump.
    Other percentiles pool snapshots. Losses are assigned to the cells
    at the end of each snapshot interval, so the radiation fraction is an
    estimate. Final shell masses are in M0 for bubble runs.
    """
    times, edges, states = run["t"], run["edges"], run["q"]
    geometry = from_run(run)
    curve = Cooling(*run["cooling"].T)
    cut, rate = curve.cutoff, curve.rate[0]
    cold = COLD*cut
    rsrc, sonic, rc = map(float, (run["rsrc"], run["sonic"], run["inflow_cut"]))
    nf, nc = float(run["field_cells"]), float(run["cooling_cells"])
    transport = Transport(*(float(run[k]) for k in Transport._fields))
    n = states.shape[1]
    gap, _, budget = shell_cells(n)
    precursor = int(run.get("precursor_cells", 0))
    front = run.get("shock_radius", np.full_like(times, np.nan, dtype=float))
    losses = run.get("shell_radiated")
    initial = None
    if np.isfinite(sonic):
        profile, log_r, density = _background(edges[0, 0], edges[0, -1], float(run["vc"]),
                                              sonic, tuple(run["cooling"].ravel()), geometry)
        if np.isfinite(rc):
            rho0, v0, _ = profile(rc)
            j = np.searchsorted(edges[0], rc) - 1
            initial = float(abs(v0)*cut/((GAMMA-1)*rho0*rate*np.diff(edges[0])[j]))
    else:
        uniform = float(run["rho0"])

    shell = np.zeros(len(times), dtype=bool)
    samples = {name: [] for name in ("inflow_edge", "field", "shell", "warm", "cooling",
                                     "precursor_upstream", "precursor_downstream")}
    thermal = None
    if (transport.diffusivity and not transport.conductivity and not transport.spitzer
            and "shock_speed" in run and "shock_v_pre" in run):
        relative = run["shock_speed"]-run["shock_v_pre"]
        thermal = (GAMMA-1)*transport.diffusivity/np.where(relative > 0, relative, np.nan)
    ambiguous = detached = missing = mismatch = floor = over = monitored = 0
    active = no_jump = no_room = off_front = 0
    below = total = 0.
    for i, (x, q, jump) in enumerate(zip(edges, states, front)):
        dx, r = np.diff(x), centers(x, geometry)
        rho, v, p, wind = q.T
        T = p/rho
        ref = np.interp(np.log(r), log_r, density) if np.isfinite(sonic) else uniform
        start = np.searchsorted(x, rsrc)
        swept, a, b, s = shell_bounds(q, ref, cut, start, xp=np)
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
        if not has_inner_edge(T, cold, a, b):
            detached += 1
            continue
        field = field_length(a, True, r[a], r, p, v, T, curve, transport, xp=np)
        if field > 0:
            samples["field"].append(field/max(dx[a-1], dx[a]))

        # Request the mesh's own spacing using its density proxy s. Only a
        # measured jump can delimit the physical warm layer.
        _, length = cooling_scales(rho, v, T, s, curve, xp=np)
        j = np.searchsorted(x, jump)
        if nf and s > b and budget > 0:
            c = x[n//2]
            coarse = spacing_at_contact(c, rsrc, x[-1], n//2-start, n-n//2, xp=np)
            h = field_spacing(coarse, field, nf, xp=np)
            local = length/nc
            target = layer_spacing(x, r, b, s, h, local, budget, nc, xp=np)
            monitored += 1
            floor += int(np.any(local[b:s] < h))
            exceeded = np.sum(dx[b:s]/target[b:s]) > budget
            if precursor:
                face, target_length, _, found = precursor_scale(x, q, swept, b, transport.diffusivity, xp=np, geometry=geometry)
                _, fits, stretched = precursor_grid(x, r, b, face, h, local, nc, target_length, precursor,
                                                    x[n//2+gap], xp=np)
                if not found:
                    no_jump += 1
                elif not fits:
                    no_room += 1
                else:
                    active += 1
                    off_front += int(np.isfinite(jump) and abs(face-j) > 2)
                    exceeded = stretched
            over += int(exceeded)
        if np.isfinite(jump) and abs(j-s) > 2:
            mismatch += 1
        # A distinct shock can be resolved even without a continuous warm
        # layer. Check its widths independently of the outer temperature.
        at_front = b <= j < n and x[j] == jump
        # A single small cell at the front can conceal a coarsening just
        # upstream. Include every cell intersecting the estimated length.
        if at_front and thermal is not None and thermal[i] > 0:
            lo, hi = jump-thermal[i], jump+thermal[i]
            if jump < hi <= x[-1]:
                stop = np.searchsorted(x, hi)
                samples["precursor_upstream"].append(thermal[i]/dx[j:stop].max())
            if x[b] <= lo < jump:
                start_face = np.searchsorted(x, lo, side="right")-1
                if np.all(T[start_face:j] >= cold):
                    samples["precursor_downstream"].append(thermal[i]/dx[start_face:j].max())
        if T[b] < cold:
            detached += 1
            continue
        if not at_front or np.any(T[b:j] < cold):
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
    if precursor:
        # Replay the mesh request on saved states. The widths below measure
        # the actual grid, including the time it takes to approach a target.
        out.update(precursor_active_frames=active, precursor_no_jump_frames=no_jump,
                   precursor_no_room_frames=no_room, precursor_mismatch_frames=off_front)
    if b > a and "parcel_t_shock" in run and "parcel_r" in run and float(run["inflow"]) > 0:
        # A time series can lose the front altogether without internal gaps
        # in the recorded labels. Compare to the actual cold band at the end.
        r = run["parcel_r"][-1]
        inside = (r >= x[a]) & (r < x[b])
        dm = np.diff(run["parcel_edges"])/float(run["inflow"])
        out["shell_labeled_ambient"] = float(dm[inside].sum())
        # Gas blown out of the source never met the shock outside it.
        missed = ~np.isfinite(run["parcel_t_shock"]) & ~np.isfinite(run["parcel_t_source"])
        out["shell_untagged_ambient"] = float(dm[inside & missed].sum())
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
