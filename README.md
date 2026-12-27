# Rincewind

**A one-dimensional moving-mesh code for radiative wind-blown bubbles.**

A galactic wind sweeps up gas as it expands. Does that gas cool into a thin shell? If it was already falling into the galaxy, would it have cooled sooner without the wind?

Rincewind solves the equations of hydrodynamics along a radial flow tube. By default the tube is a full sphere. The wind can expand into uniform gas or into a cooling inflow under gravity. In the first example we enable heat conduction and concentrate cells at both edges of the cold shell. The JAX solver uses double precision.

Start with the example below. To vary the wind's opening angle, drive turbulent heat transport, inject cold clouds or calculate spectra from saved winds, see [Choose a model for a wind](docs/models.md). Try one of three short investigations.

- [Can a spherical wind explain the temperature profile of M82?](docs/m82.md)
- [Can clouds of different sizes give identical dynamics but different spectra?](docs/cloud-scale.md)
- [How much of a wind can we see in Hβ?](docs/balmer.md)

For an observational project, [fit cloud winds to CLASSY spectra](study/classy/README.md). Start with an analytical wind, then run an MCMC fit to one galaxy.

[Manual](docs/README.md) · [Worked examples](docs/examples.md) · [Numerical method](docs/numerics.md) · [Validation](docs/validation.md) · [Paper and regime diagrams](paper/README.md)

For a starburst with a known spectrum, try [coupled radiation hydrodynamics](docs/radhydro.md). It evolves the wind, its ion populations and ionizing light on spherical shells. You can also follow a material surface as the bubble expands. The [hydrogen example](examples/ionizing_cluster.py) needs no external tables.

## How thin is the shell?

![Density and temperature at six times in uniform gas. The enlargement at the final time shows the mesh faces across the cold shell and the narrow cooling layer behind the shock.](docs/figures/shell.png)

At $t=0.05$ the shock compresses the gas by a factor of four. By $t=0.20$ the peak density exceeds 400 times the ambient density. At $t=0.70$ the shaded shell spans just 0.30% of the shock radius. The moving mesh puts 12 of its 128 cells there.

## Run this example

With Python 3.11 or newer and [uv](https://docs.astral.sh/uv/), run the following from a terminal. In an existing checkout, start in its root directory and skip the first two commands.

```sh
git clone https://github.com/dfielding14/rincewind.git
cd rincewind
uv venv --python 3.12
uv pip install --python .venv/bin/python -e . git+https://github.com/dfielding14/dbfplot.git

.venv/bin/python -m rincewind.wind --n 128 --conductivity 1e-5 --cfl .175 \
    --field-cells 1 --cooling-cells 4 --end .7 --frames 700 --out output/fast.npz
.venv/bin/python examples/overview.py
```

Open `output/shell.png` to see the figure. The [first calculation](docs/getting-started.md) shows how to measure the shell thickness yourself from `output/fast.npz`.

## What would the gas have done without the wind?

![At left, temperature versus radius in a cooling flow with and without a wind. At right, temperature histories of the same ambient mass label. The dots mark its final location and temperature in each run.](docs/figures/inflow.png)

The dots follow the same parcel of halo gas in two calculations. Without the wind it falls inward and cools. With the wind the forward shock reaches it just before it would have cooled. It ends up hot, well outside the cold shell.

[Reproduce the pair](docs/examples.md#a-wind-in-a-cooling-flow) or [follow the parcel through the code](docs/outputs.md).

Rincewind grew out of the [spherical wind solver in MMMHD](https://github.com/dfielding14/mmmhd/tree/wind-1d).
