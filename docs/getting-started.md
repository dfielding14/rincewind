[Rincewind](../README.md) · [Manual](README.md)

# How does a shock compress gas by a factor of 400?

A strong adiabatic shock in a monatomic gas raises the density by a factor of four. In our first calculation a wind drives just such a shock into gas at rest. We will follow the gas as it radiates behind the shock, then measure the width of the shell it forms.

## Install Rincewind

Use a terminal with [uv](https://docs.astral.sh/uv/). If you already have a checkout, start in its root directory and skip the first two commands.

```sh
git clone --branch physics/integrated https://github.com/dfielding14/rincewind.git
cd rincewind
uv venv --python 3.12
uv pip install --python .venv/bin/python -e . git+https://github.com/dfielding14/dbfplot.git
```

Rincewind requires Python 3.11 or newer. The editable install lets you change the code and rerun it from the same directory. The examples work on a CPU. Where the manual uses `python`, run `.venv/bin/python` or activate this environment with `source .venv/bin/activate`. See [running on a GPU](running.md#before-a-long-gpu-run) for a separate installation.

## Drive a wind into uniform gas

```sh
.venv/bin/python -m rincewind.wind --n 128 --conductivity 1e-5 --cfl .175 \
    --field-cells 1 --cooling-cells 4 --end .7 --frames 700 --out output/fast.npz
.venv/bin/python examples/overview.py
```

If you ran the [README example](../README.md#run-this-example), you already have these files. To record the losses on **every step**, add `--history` to the wind command on the first run. A repeat run with the same output name requires [explicit permission to overwrite](running.md#shared-options).

The gas starts at $\rho_0=1$ and $P_0=0.0025$ in code units. Inside $R_\star=0.04$ the wind supplies mass, radial momentum and energy at rates of $0.01$, $0.14$ and $1$. Cooling removes energy at a rate $3\rho^2$ per unit volume above $T_{\mathrm{cut}}=0.0025$. Heat flows down the temperature gradient with constant conductivity $\kappa=10^{-5}$.

JAX compiles the calculation before advancing it. The run saves the initial state and 700 equally spaced outputs in `output/fast.npz`. The solver chooses the shorter timesteps needed between outputs. The [plotting script](../examples/overview.py) uses six of the saved times to make `output/shell.png`.

![Density and temperature during expansion. The right column shows the cell averages at the final time, with the cold band shaded and the outer edge of compressed gas marked by a dashed line.](figures/shell.png)

## Read the profiles from right to left

Start in the undisturbed gas, ahead of the forward shock. As the shock overtakes a parcel, the gas heats up and its density jumps. For $\gamma=5/3$, the [Rankine–Hugoniot conditions](physics.md#did-the-wind-hasten-cooling) give a simple result in the limit of large upstream Mach number $\mathcal M_{\mathrm{fs}}$.

$$
\lim_{\mathcal M_{\mathrm{fs}}\to\infty}\frac{\rho_{\mathrm{post}}}{\rho_0}
=\frac{\gamma+1}{\gamma-1}=4.
$$

At $t=0.05$ the peak density outside the source is $3.95$. Farther downstream, the gas radiates while the hot bubble presses on it. At nearly constant pressure, $P=\rho T$ implies $\rho\propto T^{-1}$. Cooling by a factor of 100 can therefore raise the density from $4\rho_0$ to $400\rho_0$. By $t=0.20$ the peak is about $420\rho_0$.

The narrow peak is easiest to see in the right column. Zero on the horizontal axis marks the **contact**, where half the mass is wind material. The dashed line marks the outer edge of compressed ambient gas. We use that edge as an estimate of the shock radius here. With parcel tracking enabled, the [shock diagnostic](outputs.md#identify-the-forward-shock) also checks the velocity and pressure jumps.

## Measure the width from the cell faces

Each row of `q` gives density, radial velocity, pressure and wind mass fraction in one cell. Cell $i$ spans the interval from `edges[i]` to `edges[i+1]`. The faces move, so take the state and the face positions from the same output.

```sh
.venv/bin/python - <<'PY'
import numpy as np
from rincewind.mesh import shell_bounds

with np.load("output/fast.npz") as run:
    x = run["edges"][-1]
    q = run["q"][-1]
    start = np.searchsorted(x, run["rsrc"])
    cutoff = run["cooling"][0, 0]
    _, a, b, shock = shell_bounds(q, run["rho0"], cutoff, start, xp=np)

width = x[b] - x[a]
print("Cells across the shell", b - a)
print("Inner and outer faces", x[a], x[b])
print("Width / shock radius", width / x[shock])
PY
```

The [shell finder](../rincewind/mesh.py) starts at the densest cold swept gas and follows neighboring cells with $\rho>4.1\rho_0$ and $T<1.5T_{\mathrm{cut}}$. It finds 12 cells between $r=0.61403$ and $0.61589$. The outer edge of the compressed gas is at $r=0.61631$. The resulting ratio is about $0.0030$. A uniform grid of 128 cells over the same domain would have $\Delta r=(3-0.01)/128=0.0234$, more than ten times the width of this shell.

> **The density jump and the shell width measure different stages of the flow.** The shock compresses the gas by a factor of four. Radiation allows it to compress much further downstream. Even with 12 cells across the cold gas, we still need to [check the resolution](validation.md) of the much thinner regions where it loses energy.

Continue with the [pressure and velocity profiles](examples.md) or see [how the mesh follows the shell](numerics.md).
