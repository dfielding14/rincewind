"""Start a finer bubble run from a completed, numbered checkpoint."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint as files, stirred
from .bubble import R_in, R_star, R_t, bubble
from .cascade import Cascade
from .cli import run_and_save
from .clouds import Clouds, split_moments
from .geometry import from_run
from .physics import GAMMA, potential
from .radial import centers, primitives, volumes

TARGETS = dict(inflow_cells=0., field_cells=0., cooling_cells=16., precursor_cells=0, shell_cells=0.)


def subdivide(x, factor):
    """Split each radial interval without moving a single old face."""
    edges = np.empty((len(x)-1)*factor+1)
    edges[::factor] = x
    for i in range(1, factor):
        edges[i::factor] = x[:-1]+np.diff(x)*(i/factor)
    if not np.all(np.isfinite(edges)) or not np.all(np.diff(edges) > 0):
        raise ValueError("Refinement needs finite, strictly ordered faces")
    return edges


def split_cells(edges, U, rad, gravity, geometry=None):
    """Piecewise constant gas in tube cells with conservative total energy."""
    shape = (len(U), -1)
    volume = np.asarray(volumes(edges, geometry)).reshape(shape)
    weights = volume/volume.sum(axis=1, keepdims=True)
    child = U[:, None, :]*weights[..., None]
    # Splitting E by volume alone converts changes in M Phi into a spurious
    # temperature gradient. Use a common specific gas energy in each family.
    phi = np.asarray(potential(jnp.asarray(centers(edges, geometry)), *gravity)).reshape(shape)
    child[..., 2] += child[..., 0]*(phi-(weights*phi).sum(axis=1, keepdims=True))
    return child.reshape(-1, U.shape[1]), (weights*rad[:, None]).ravel()


def split_clouds(edges, C, mix, gravity, geometry=None):
    """Split each stream at fixed cloud enthalpy, velocity and mass per cloud."""
    vc, rt = gravity
    factor = (len(edges)-1)//len(mix)
    volume = np.asarray(volumes(edges, geometry)).reshape(-1, factor)
    weights = volume/volume.sum(axis=1, keepdims=True)
    loss = (weights*mix[:, None]).ravel()
    if vc:
        r = centers(edges, geometry).reshape(volume.shape)
        if r[-1, -1] > rt:
            raise ValueError("Cloud refinement requires centroids inside the logarithmic halo")
        # Cloud enthalpy cannot absorb a change in potential energy. Since
        # sum V (r - r0) = 0 about the parent centroid r0, choose positive
        # masses so sum M log(r/r0) = 0 as well.
        r0 = centers(edges[::factor], geometry)[:, None]
        dr = (r-r0)/r0
        log_ratio = np.log1p(dr)
        weights *= np.divide(dr, log_ratio, out=np.ones_like(dr), where=dr != 0)
        weights /= weights.sum(axis=1, keepdims=True)
    child = np.asarray(C)[..., None, :]*weights[..., None]
    if vc:
        child[..., 2] += child[..., 0]*vc**2*log_ratio
    return child.reshape(*C.shape[:-2], -1, C.shape[-1]), loss


def check_gas(state, gravity, geometry=None, clouds=None, turbulence=None):
    U = jnp.asarray(state.U)
    if isinstance(turbulence, Cascade):
        KL = np.asarray(stirred.eddies(U, turbulence))
        if (not np.all(np.isfinite(U[:, 4:])) or np.any(KL < 0.)
                or np.any((KL[:, ::2] == 0.) != (KL[:, 1::2] == 0.))):
            raise ValueError("Invalid turbulent energy or length in checkpoint refinement")
        U = stirred.thermal(U, turbulence)
    q = np.asarray(primitives(U, state.x, gravity, geometry))
    if (not np.isfinite(q).all() or not np.all(q[:, ::2] > 0)
            or q[:, 3].min() < -1.e-10 or q[:, 3].max() > 1+1.e-10
            or not np.isfinite(state.rad).all() or not np.all(state.caps > 0)
            or not 2.**-24 < state.fraction <= 1.):
        raise ValueError("Invalid gas state or time limits in checkpoint refinement")
    if clouds is not None:
        C, moments = split_moments(np.asarray(state.C), clouds)
        mass, mom, energy, wind, count = np.moveaxis(C, -1, 0)
        v = mom/np.where(mass > 0, mass, 1.)
        gas = mass*(GAMMA/(GAMMA-1)*clouds.temperature + .5*v**2)
        binding = mass*np.asarray(potential(centers(state.x, geometry), *gravity))
        tolerance = 1.e-10*(gas+abs(binding)) + np.finfo(float).tiny
        if (not np.isfinite(state.C).all() or not np.isfinite(gas).all()
                or not np.isfinite(state.mix_shell_radiated).all() or np.any(state.mix_shell_radiated < 0)
                or np.any(mass < 0) or np.any(count < 0) or np.any((mass > 0) != (count > 0))
                or np.any((mass == 0) & (mom != 0)) or np.any(state.C[..., 5:] < 0)
                or (clouds.retained_mass and np.any(moments["retained_mass"] > (1.+1.e-12)*mass))
                or np.any(wind < -1.e-10*mass) or np.any(wind > (1+1.e-10)*mass)
                or not np.all(abs(energy-gas-binding) <= tolerance)):
            raise ValueError("Invalid cloud state in checkpoint refinement")


def read_setup(folder):
    text = (folder/"setup.txt").read_bytes()
    setup = {k: json.loads(v) for k, v in
             (line.split(" = ", 1) for line in text.decode().splitlines())}
    # Hydro-only branches record their parent settings separately. They
    # cannot recreate passive tracers or optional budgets that were omitted.
    if "branch" in setup:
        branch = setup["branch"]
        if any(branch[k] for k in ("parcels", "face_budgets", "moving_budgets")):
            raise ValueError("Unknown branch checkpoint layout")
        setup = dict(branch["parent_setup"], parcel_edges=None, face_budgets=False,
                     moving_budgets=False, code=setup["code"], jax=setup["jax"])
    setup.pop("refined_from", None)
    geometry = from_run(setup)
    if geometry is not None:
        setup = {k: v for k, v in setup.items() if not k.startswith("geometry_")}
        setup["geometry"] = geometry
    return setup, sha256(text).hexdigest()


class Refinement:
    """Immutable parent data and provenance for the new checkpoint claim."""

    def __init__(self, path, n, allow_code_change):
        self.path = path
        if not path.match(files.OUTPUTS):
            raise ValueError("Choose a numbered bubble checkpoint such as 00180.npz")
        setup, signature = read_setup(path.parent)
        code, version = setup.pop("code"), setup.pop("jax")
        if not allow_code_change and (code != files.code_digest() or version != jax.__version__):
            raise ValueError("Parent code or JAX differs. Check compatibility before using --allow-code-change")
        if setup.get("clouds") is not None:
            setup["clouds"] = Clouds.from_run({"cloud_"+k: v for k, v in setup["clouds"].items()})
        if isinstance(setup.get("turbulence"), dict):
            setup["turbulence"] = Cascade(**setup["turbulence"])
        old = setup.get("n", 256)
        if not isinstance(n, (int, np.integer)) or n <= old or n % old:
            raise ValueError(f"Choose an integer multiple of {old} larger than the parent grid")
        self.factor = int(n)//old
        data = path.read_bytes()
        with np.load(BytesIO(data), allow_pickle=False) as z:
            self.t = float(z["arr_0"])
            if not 0 <= self.t < np.inf or self.t != float(z["stop"]):
                raise ValueError("Refine a completed output, not a timed partial checkpoint")
            self.leaves = [z[f"arr_{i}"] for i in range(sum(k.startswith("arr_") for k in z.files))]
            self.events = z["events"]
        x = self.leaves[1]
        if (x.shape != (old+1,) or not np.isclose(x[0], R_in) or not np.isclose(x[-1], R_t)
                or (setup["energy"] and not np.any(x == R_star))):
            raise ValueError("Checkpoint grid does not match the bubble setup")
        self.edges = subdivide(x, self.factor)
        self.origin = dict(n=old, t=self.t, sha256=sha256(data).hexdigest(),
                           setup_sha256=signature, code=code, jax=version)
        self.setup = setup

    def crossings(self):
        """Only the interval's crossings are stored in each numbered file."""
        for i in range(int(self.path.stem)):
            with np.load(self.path.with_name(f"{i:05d}.npz"), allow_pickle=False) as z:
                if float(z["arr_0"]) != float(z["stop"]) or float(z["stop"]) >= self.t:
                    raise ValueError("Incomplete parcel crossing history")
                yield z["events"]
        yield self.events

    def restore(self, like, gravity, observe, *, geometry=None):
        # The checkpoint is a flattened JAX tree. Check its layout against
        # the expected parent sizes before interpreting optional fields.
        old = self.origin["n"]
        shapes = dict(x=(old+1,), U=(old, like.U.shape[1]), rad=(old,), caps=(old,))
        clouds = self.setup.get("clouds")
        if clouds is not None:
            shapes.update(C=like.C.shape[:-2]+(old, like.C.shape[-1]), mix_shell_radiated=(old,))
        template = like._replace(**{k: np.empty(s) for k, s in shapes.items()})
        leaves, tree = jax.tree.flatten(template)
        if len(leaves) != len(self.leaves) or any(
                np.shape(a) != b.shape or np.asarray(a).dtype != b.dtype
                for a, b in zip(leaves, self.leaves)):
            raise ValueError("Checkpoint state layout does not match the recorded options")
        state = jax.tree.unflatten(tree, self.leaves)
        check_gas(state, gravity, geometry, clouds, self.setup.get("turbulence"))
        U, rad = split_cells(self.edges, state.U, state.rad, gravity, geometry)
        if clouds is not None:
            C, mix = split_clouds(self.edges, state.C, state.mix_shell_radiated, gravity, geometry)
            state = state._replace(C=C, mix_shell_radiated=mix)
        caps = np.repeat(state.caps, self.factor)/self.factor**2
        state = jax.device_put(state._replace(x=self.edges, U=U, rad=rad, caps=caps))
        check_gas(state, gravity, geometry, clouds, self.setup.get("turbulence"))
        if state.moving is not None:
            # The old cuts are still exact faces, including the launch cut.
            state = state._replace(moving=state.moving._replace(faces=state.moving.faces*self.factor))
        if observe is not None:
            # Refresh the host-cell samples without registering a crossing,
            # shock passage or parcel source increment at the split itself.
            track = state.track
            sample = jax.jit(observe)(track, state.t, 0., state.x, state.U, 0., jnp.zeros((len(U), 3)))
            track = dict(track, **{k: sample[k] for k in ("r", "T", "rho", "r_max", "T_max", "front")},
                         crossing=jnp.zeros_like(track["crossing"]), persistent=jnp.array(False))
            state = state._replace(track=track)
        return state


def refine(parent, *, n, checkpoint, end, frames, checkpoint_minutes=np.inf, progress=None,
           allow_code_change=False, history=None, **targets):
    """Continue a completed bubble checkpoint at a higher resolution.

    end is absolute. frames counts intervals after the split. By default
    multiply mesh targets by the cell count ratio. Repeat the same
    command to resume a partial child or extend at the same output spacing.
    """
    if history is not None or checkpoint is None:
        raise ValueError("Refinement needs a child checkpoint directory and no step history")
    if set(targets)-TARGETS.keys():
        raise ValueError("Only mesh targets can be overridden on refinement")
    parent = Path(parent).resolve()
    if parent.parent == Path(checkpoint).resolve():
        raise ValueError("Choose a separate child checkpoint directory")
    branch = Refinement(parent, n, allow_code_change)
    if end <= branch.t:
        raise ValueError("end must be later than the parent output")
    opts = branch.setup.copy()
    for key, default in TARGETS.items():
        if key == "shell_cells" and key not in opts and key not in targets:
            continue
        opts[key] = targets.get(key, opts.get(key, default)*branch.factor)
    opts["n"] = int(n)
    return bubble(**opts, checkpoint=checkpoint, end=end, frames=frames, progress=progress,
                  checkpoint_minutes=checkpoint_minutes, _refinement=branch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("parent", type=Path, help="Numbered checkpoint file with setup.txt alongside")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Separate fine checkpoint directory")
    parser.add_argument("--n", type=int, required=True, help="Integer multiple of the parent cell count")
    parser.add_argument("--end", type=float, required=True, help="Absolute end time")
    parser.add_argument("--frames", type=int, required=True, help="Intervals after refinement")
    parser.add_argument("--checkpoint-minutes", type=float)
    parser.add_argument("--allow-code-change", action="store_true", help="Import a compatible older solver state")
    for key, default in TARGETS.items():
        parser.add_argument("--"+key.replace("_", "-"), type=type(default))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true", help="Replace the output archive")
    args = vars(parser.parse_args())
    output = args["out"]
    if output.suffix != ".npz":
        output = Path(str(output)+".npz")
    if output.resolve().parent in (args["parent"].resolve().parent, args["checkpoint"].resolve()):
        parser.error("Keep the final archive outside both checkpoint directories")
    path, run = run_and_save(parser, refine, args)
    print(path, "refined", run["parent_n"], "to", len(run["q"][0]), "cells at", run["t"][0], "through", run["t"][-1])
