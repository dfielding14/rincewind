# The Rincewind manual

[Return to Rincewind](../README.md)

A narrow peak in density can contain both wind material and gas swept out of the halo. We can learn how it formed by following the two shocks, measuring where the gas radiates and repeating the calculation with the wind turned off.

| To answer this question | Start here |
| --- | --- |
| Can I reproduce the shell in the README? | [First calculation](getting-started.md) |
| How do I specify a wind, restart it or run on a GPU? | [Running a wind](running.md) |
| How does the sonic radius set the inflow? When does a shock shorten the cooling time? | [Physical model](physics.md) |
| How can neighboring cells move and take different timesteps without losing mass? | [One timestep](numerics.md) |
| What can I infer from an archive or a step history? | [Outputs and diagnostics](outputs.md) |
| How does light from stars and cooling gas change a spherical wind? | [Coupled radiation hydrodynamics](radhydro.md) |
| What reaches the starburst when a wind encounters a cooling inflow? | [Halo accretion with radiation](halo-accretion.md) |
| Can I trust a bright Hα pulse from a thin shell? | [Heating and cooling of the same swept gas](first-shock.md) |
| How closely do we recover the self-ionizing winds of Sarkar et al.? | [Wind temperatures and oxygen columns](sarkar.md) |
| Which ions form in an existing simulation? | [Radiation and ionization in saved winds](radiation.md) |
| What changes if I vary conduction, the cooling law or the wind power? | [Worked examples](examples.md) |
| How do I know which measurements to trust? | [Validation and resolution](validation.md) |

## Three ways to read the code

**Follow the energy.** Start with a power and a wind speed in [`bubble.py`](../rincewind/bubble.py). Find the volume integral of the source in [`wind.py`](../rincewind/wind.py). Compare its energy with the flux through the source edge and the losses inside it in [`diagnostics.py`](../rincewind/diagnostics.py).

**Follow a face.** [`mesh.py`](../rincewind/mesh.py) sets its speed. [`radial.py`](../rincewind/radial.py) supplies the states on either side to [`riemann.py`](../rincewind/riemann.py). [`advance.py`](../rincewind/advance.py) uses the same time-integrated flux for both neighbors.

**Follow the gas.** [`inflow.py`](../rincewind/inflow.py) sets up the unperturbed atmosphere. [`parcels.py`](../rincewind/parcels.py) locates a mass label on the moving grid, [`shock.py`](../rincewind/shock.py) finds its shock passage and [`physics.py`](../rincewind/physics.py) determines how the gas exchanges heat and radiates.

The [paper draft](../paper/README.md) develops the physical predictions. The [convergence study](../study/convergence.md) tests how sensitively the answers depend on resolution. The [pilot instructions](../study/README.md) and [timings](../study/CPU_SCALING.md) describe the calculations on Rusty.
