# The Rincewind manual

[Return to Rincewind](../README.md)

A narrow peak in density can contain both wind material and gas swept out of the halo. We can learn how it formed by following the two shocks, measuring where the gas radiates and repeating the calculation with the wind turned off.

| To answer this question | Start here |
| --- | --- |
| Can I reproduce the shell in the README? | [First calculation](getting-started.md) |
| Which models can I use together? | [Choose a model](models.md) |
| How do I specify a wind, restart it or run on a GPU? | [Running a wind](running.md) |
| How does the sonic radius set the inflow? When does a shock shorten the cooling time? | [Physical model](physics.md) |
| What if the wind fills a changing solid angle? | [Flow tube geometry](geometry.md) |
| Can a flow tube reproduce the temperature of M82? | [X-ray comparison](m82.md) |
| How much power goes into turbulent pressure and broad lines? | [Turbulent energy and wakes](cascade.md) and [wind tests](cascade-tests.md) |
| What controls heat mixing at the wind contact? | [Turbulent transport](turbulence.md) and [alternative closures](turbulence-models.md) |
| How do I track the inner edge of a cold shell as it forms? | [Follow a cooling layer](material-shell.md) or [follow two sharp interfaces](inner-contact.md) |
| Can stripped clouds accelerate and cool the surrounding wind? | [Cold clouds and mixing layers](multiphase.md) |
| How do I vary cloud growth and shredding? | [Exchange laws](cloud-laws.md) and [custom models](cloud-api.md) |
| What happens when clouds break up or merge? | [Population dynamics](population.md) |
| Can two winds with identical dynamics have different spectra? | [Launch classes](cloud-sizes.md) and [cloud size](cloud-scale.md) |
| How much light falls inside an aperture? | [Hβ from ionized clouds](balmer.md) |
| How do I predict spectra and infer outflow rates? | [Absorption](absorption.md), [emission](emission.md) and [rate estimates](inference.md) |
| How can neighboring cells move and take different timesteps without losing mass? | [One timestep](numerics.md) |
| What can I infer from an archive or a step history? | [Outputs and diagnostics](outputs.md) |
| How does light from stars and cooling gas change a spherical wind? | [Coupled radiation hydrodynamics](radhydro.md) |
| What reaches the starburst when a wind encounters a cooling inflow? | [Halo accretion with radiation](halo-accretion.md) |
| How much light escapes through the sides of a confined wind? | [Gas and light in a circular lobe](radhydro-tube.md) |
| What if the lobe carries clouds, dust and turbulence? | [Evolve a cloudy, radiating wind](radiating-clouds.md) |
| Can a bright mixing layer be destroying its cloud? | [Follow a reacting parcel](parcel-cooling.md) and [test how much cool material returns](partial-cooling.md) |
| How much mass has an accelerating cloud retained since launch? | [Follow its surviving head and growing tail](cloud-growth.md) |
| Can a growing cloud support itself? | [Cooling, pressure and gravity](cloud-survival.md) |
| Can drag or inherited motions support a cloud? | [Internal cloud turbulence](cloud-internal.md) |
| How much energy can a cloud merger supply? | [Collisions and internal motions](cloud-collisions.md) |
| Can the gas a cloud captures show up at a different velocity? | [Composition and velocity after capture](selective-capture.md) |
| Can a cloud adjust to the wind pressure before it cools? | [Finite cloud pressure response](cloud-response.md) |
| Where does gas stripped from a cloud go? | [Follow the detached gas](stripped-gas.md) |
| When does a cooling line heat grains or the gas? | [Line trapping in a cloud](line-trapping.md) |
| What if clouds occupy a substantial part of the wind? | [Cloud volume and pressure](displacement.md) |
| Can dust change the gas temperature and hide cold material? | [Dust](dust.md), [cold atomic lines](cold-lines.md) and [bounds on H₂](h2-bounds.md) |
| Can I trust a bright Hα pulse from a thin shell? | [Heating and cooling of the same swept gas](first-shock.md) |
| How closely do we recover the self-ionizing winds of Sarkar et al.? | [Wind temperatures and oxygen columns](sarkar.md) |
| Which ions form in an existing simulation? | [Radiation and ionization in saved winds](radiation.md) |
| How much absorbed light returns to the aperture? | [Resonant scattering and fluorescence](radiation-lines.md) |
| What changes if I vary conduction, the cooling law or the wind power? | [Worked examples](examples.md) |
| How do I know which measurements to trust? | [Validation and resolution](validation.md) |

## Three ways to read the code

**Follow the energy.** Start with a power and a wind speed in [`bubble.py`](../rincewind/bubble.py). Find the volume integral of the source in [`wind.py`](../rincewind/wind.py). Compare its energy with the flux through the source edge and the losses inside it in [`diagnostics.py`](../rincewind/diagnostics.py).

**Follow a face.** [`mesh.py`](../rincewind/mesh.py) sets its speed. [`radial.py`](../rincewind/radial.py) supplies the states on either side to [`riemann.py`](../rincewind/riemann.py). [`advance.py`](../rincewind/advance.py) uses the same time-integrated flux for both neighbors.

**Follow the gas.** [`inflow.py`](../rincewind/inflow.py) sets up the unperturbed atmosphere. [`parcels.py`](../rincewind/parcels.py) locates a mass label on the moving grid, [`shock.py`](../rincewind/shock.py) finds its shock passage and [`physics.py`](../rincewind/physics.py) determines how the gas exchanges heat and radiates.

The [paper draft](../paper/README.md) develops the physical predictions. The [convergence study](../study/convergence.md) tests how sensitively the answers depend on resolution. The [pilot instructions](../study/README.md) and [timings](../study/CPU_SCALING.md) describe the calculations on Rusty.
