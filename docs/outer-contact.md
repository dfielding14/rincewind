[Turbulence models](turbulence-models.md) · [Entropy check](entropy.md) · [Mesh motion](../rincewind/outer_contact.py) · [Tests](../tests/test_outer_contact.py)

# Follow the outer contact of a detached cold shell

A wind can have a cold shell surrounded by **hot shocked ambient gas**. Its outer surface may be a contact, far inside the forward shock. When a mesh face crosses this surface, even a small volume of hot gas can deliver appreciable thermal energy to a dense cell. The solver cools the averaged state. This can cause a deep pressure trough, rapid radiation and spurious accretion into the shell. The shock guard can then close inside the dense band, changing the estimated turbulent growth and heat flux.

[Parkin & Pittard (2010)](https://arxiv.org/abs/1004.3753) describe the sensitivity of colliding flows to numerical heat transfer across a contact. Physical heat transport can also supply rapid radiation at a shell interface, as in the [superbubble models of El-Badry et al. (2019)](https://arxiv.org/abs/1902.09547). It is worth isolating the numerical contribution before interpreting the radiative losses.

An experimental mesh option reduces this effect by following the outer interface when the two sides are close to pressure and velocity balance. Keep the option off for the original mesh. Compare both runs and vary the cell count, shell target and timestep. The fit alone cannot establish that the shell mass or the turbulent heat has converged.

The [fit to both shell faces](inner-contact.md) additionally checks the inner interface and updates fitted velocities at each hydro stage. This page describes `outer_contact=True` on its own.

## Enable the fit

```python
from rincewind.bubble import bubble
from rincewind.turbulence import Turbulence

run = bubble(10., 30., 8., n=256, end=2., frames=40, moving_budgets=True,
             turbulence=Turbulence(), shell_cells=12, outer_contact=True)
print(run["outer_contact_face"])
```

The Python option also works in `wind.simulate`. Both wind commands accept `--turbulence --shell-cells 12 --outer-contact`. Use a separate checkpoint directory. The fit requires a powered wind on the moving cooling shell mesh, with at least four target cells. Leave separate conduction, inflow refinement and Field-length refinement off.

To try the fit in a [stationary flow tube](geometry.md), add `--flared .5` to the scaled wind command or pass `geometry=Flared(1., .5)` from `rincewind.geometry`. The fit samples the ambient density and reconstructs the interface states at the same volume centroids used by the hydrodynamics. Changing the tube can change the steady inflow and injected power at fixed dimensionless power. Compare meshes at fixed geometry.

When enabled, `outer_contact` is true in the archive. At each snapshot, `outer_contact_face` is the face that would be fitted on the next step, or −1 if the state fails the selection. This output samples the selection and cannot measure brief switches between snapshots. Use `moving_budgets=True` to separate hydrodynamic mass flow through the current edge from mass gained when neighboring cells join the cold band. Inspect cumulative heat at the tracer and both cold edges.

## Which face moves?

The [existing shell finder](../rincewind/mesh.py) identifies the cold interval $[a,b)$ around peak compression. Face $k=n/2$ (rounded down) must bracket the half-wind tracer. Require at least four cold cells, $b\ge k+4$ and at least six cells between $b$ and the outermost swept face. The latter is a proxy for the shock location. Cells on the two sides must belong to the ambient gas.

The first warm cell must reach the shell temperature threshold. Compare the **second** cold and warm cells, $b-2$ and $b+1$. Their pressures must agree within a factor of two and their relative speed must fall below a quarter of the hot sound speed. The hot temperature must exceed ten times the cooling cutoff and the cold density must exceed ten times the hot density. Looking one cell farther away allows a cooling cell to cross the band threshold without repeatedly switching the fit off as it crosses the selection temperature. These criteria are numerical choices.

The dense side of the contact can extend into the first warm cell. Follow the larger logarithmic density drop across faces $b$ and $b+1$. Thus the selected face is $b+1$ when $\rho_b^2>\rho_{b-1}\rho_{b+1}$, otherwise $b$.

Compute the HLLC contact velocity from the usual reconstruction on the four cells around the selected face. Reject an invalid star state. Bring the target for this face to its present position before limiting mesh relaxation speeds. Then adjust its velocity to the predicted contact speed. Both corrections grow linearly in face index from zero at $k$ to full strength at the selected face and taper smoothly to zero before the outermost swept face.

If the wind tracer catches up with the selected contact, cells between them can become arbitrarily thin even while the grid stays ordered. Release the fit if an affected cell's current or requested width is at most one tenth of the width requested by the ordinary shell mesh. This lets the ordinary mesh reopen the interval. The fraction is a numerical safeguard. It can change how much gas crosses the interface. The hydrodynamic timestep still accounts for mesh motion.

## What remains free to change?

The fit only changes the mesh. The two hydrodynamic stages still evaluate the normal Riemann flux and the thermal model still applies its own shock guard. Gas can cross the fitted face because the predictor precedes cooling and the two hydro stages. There is no imposed zero flux. A neighbor that cools can join the band and move the fit to a new face. No lower temperature is imposed during adiabatic expansion.

Enabling the option changes the compiled arithmetic. Small differences from the original run can appear even before any face qualifies, and shell collapse can amplify them. For a controlled test of late evolution, start both comparisons from the same state after collapse.

To measure residual numerical cooling, repeat the launch with `Turbulence(mixing=0.)` and use the [parcel entropy check](entropy.md). Include times before and after detachment. The active turbulent heat flux invalidates this bound. Also compare the pressure on the two sides and the radiation from the band. Global energy conservation by itself cannot distinguish mixing across an unresolved contact from radiative cooling of individual parcels.

## Example of the size of the effect

Start the example wind above from launch with `Turbulence(mixing=0.)` so the entropy bound applies. Use the default limits on the timestep and fractional temperature change. Measure final cold mass at time 2 and sum the entropy audit's `mass_deficit` over that band from time 1 to 2, with one buffer cell. Results in code mass units are

| Cells | Mesh | Final cold mass | Minimum inconsistent mass |
|---:|---|---:|---:|
| 256 | Original | 106.82 | 42.47 |
| 256 | Contact fit | 42.52 | 1.06 |
| 512 | Original | 104.59 | 39.54 |
| 512 | Contact fit | 40.15 | 0.00 |
| 1,024 | Original | 126.79 | 62.44 |
| 1,024 | Contact fit | 40.46 | 0.00 |
| 2,048 | Original | 132.66 | 65.09 |
| 2,048 | Contact fit | 40.14 | 1.19 |

A control with the fit enabled and the selection thresholds set too high to activate gave 94.02, 101.56, 126.93 and 132.49 units of cold mass. This indicates the scale of launch sensitivity in these runs. A zero deficit over one interval is a weak test. At 512, 1,024 and 2,048 cells some earlier starting times give deficits of 1.92, 3.88 and 4.44 in the same final bands. The fit also changes the heat flux through the shell when turbulence is active, especially by restoring pressure balance and opening the shock guard on the outer side. It does not calibrate the turbulence model.

**Try an intermediate grid.** With `Turbulence()` and the fit, outward heat through the tracer from time 0 to 2 was 2.26, 3.67 and 2.22 at 1,024, 1,536 and 2,048 cells. Read it with `region_budget(run, "contact")["outer"]["heat"].sum()`. Checking only the first and last runs would have concealed a large sensitivity to the mesh.

## If you also inject clouds

The [cloud streams](cloud-sizes.md) travel across the moving faces at their own speeds. The fit uses only the **diffuse** fluid. It can follow the cold band even if the clouds occupy a different part of the wind. Try the [two-stream tube test](../tests/test_cloud_contact.py).

In a spherical test with 1,024 cells, $S=10$, power 30 and speed 8, following the outer edge changed the cold band mass from 62.6 to 35.8 at $t=1.6$. The tracer radius changed by only 0.33%. Cloud mass stayed near 0.39. To repeat it, switch the fit on and off, set `n=1024, end=1.6, frames=64` and add `clouds=Clouds(mdot=.02, velocity=.3, mass=1.e-4, temperature=.5*10**-1.5)` from `rincewind.clouds` to the example above.

Cloud exchange was small at the tracked edge in this test. **Check its magnitude in your wind.** The fitted speed uses the gas state before exchange and cooling. Large sources in adjacent cells can move the interface relative to the selected face. Check the cloud volume fraction and `region_budget(run, "shell")["hot_exchange"]` from `rincewind.budgets`. The single-fluid entropy bound does not apply while clouds exchange gas with the wind.
