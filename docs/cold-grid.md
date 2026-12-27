[Cloud dynamics](multiphase.md) · [Launch classes](cloud-sizes.md) · [Transport tests](../tests/test_cold_tube.py)

# Cold streams on a moving grid

The [cloud transport solver](../rincewind/cold_flow.py) moves each launch class independently through a prescribed flow tube. A cell holds one velocity per class. All quantities carried by a class, including cloud count and any dust or ion inventories, move with the same donor mass fractions.

## Grid and launch

`transport_grid` accepts the gas grid at the beginning and end of a step. Use face positions `edge` in cm, face areas `area` in cm², cell volumes `volume` in cm³, and the gravitational potential at cell centers and faces (`phi` and `face_phi`) in erg/g. The tube area and potential are stationary functions of position. Gravity uses $-\Delta\Phi/\Delta r$ in each cell. The original `transport_step` retains its analytical halo acceleration.

The cloud array `C` has axes for class, cell and quantity. The first five columns hold mass (g), momentum (g cm/s), energy (erg), mass originating in the wind (g) and count. Append other extensive quantities as needed. The energy includes bulk kinetic energy, potential energy and cloud enthalpy.

`injection(model, grid, radius, geometry=tube)` returns the first five columns as rates per second, including a class axis for a single launch mass. The wind tracer starts at zero. Use `Clouds.temperature` in units of $P/\rho$ (erg/g). Each class distributes its mass rate over the modeled overlap with its launch annulus. Each active class needs positive overlap. The tube provides the volume of each partially covered cell through `tube.moments`. Omitting the tube selects spherical volumes.

For a moving grid, evaluate injection on a midpoint grid and pass its potential explicitly. This example uses the five base columns.

```python
import jax.numpy as jnp
from rincewind.cold_flow import injection, transport_grid, wave_limit_grid

launch = injection(model, old, radius, geometry=tube)
limit = jnp.minimum(wave_limit_grid(C, old, motion, cfl),
                    wave_limit_grid(launch, old, motion, cfl))
# Choose dt <= limit and compute the new and midpoint grids.
src = injection(model, mid, radius, geometry=tube)
step = transport_grid(C, old, new, dt, src, hc=None, source_phi=mid.phi,
                      area=tube.mean_area(old.edge, new.edge, jnp))
```

`motion` contains face speeds in cm/s. Reject a trial with `step.ok == False` and retry with a smaller step if a donor cell was overdrawn. A narrow, initially empty cell can become the limiting donor in the second stage. For transport, `src` must have the same columns as `C`. The default launch potential is the average of the two endpoint cell potentials.

For a fixed inner face the solver can infer the mean face area from the cumulative change in cell volume. Supplying the exact swept area avoids cancellation when cell volumes span many orders of magnitude. An inner wall reflects incoming clouds. A moving inner face requires `sink=True` and explicit mean areas. Open boundaries remove incident clouds and supply none.

## Energy balance

Two gravity half-steps bracket two upwind transport stages. With `hc=None`, the solver recovers $H=E-M(\Phi+v^2/2)$ in each donor and advects $H$. Escape carries donor enthalpy and kinetic energy plus potential energy at the boundary face. Use a scalar `hc` for fixed specific enthalpy when both inventories and sources satisfy $H=M h_c$. The variable mode can lose precision when $H$ is very small compared with the other energy terms. Expansion work, phase exchange and radiative heating or cooling require separate updates.

Summed over classes and cells, the energy balance is

$$
E_{\rm new}-E_{\rm old}=\Delta t\,\dot E_{\rm src}
-E_{\rm outward}-\sum_i(E_{{\rm merged},i}+E_{{\rm gravity\ error},i}).
$$

`outward` contains all quantities lost through both boundaries. `force` is the total impulse from the wall and gravity. `merged` measures kinetic energy lost when streams within one class are averaged. `gravity_error` is the signed difference between available gravitational work and the work done by the kicks. Both are per-cell diagnostics summed over classes. Neither is deposited as heat by the transport solver.

## Spatial accuracy

A Gaussian packet of mass per unit length travels outward through a contracting cone under uniform inward acceleration. Its speed falls from $V$ to $0.9V$. The [test](../tests/test_cold_tube.py) compares cell masses to the translated profile and sums the absolute gravity error over cells and steps. The upwind method broadens the packet. Both errors approach first-order convergence.

| Cells | Mass profile error $\sum\lvert\Delta M\rvert/M_{\rm packet}$ | Absolute gravity error / $(M_{\rm packet} V^2)$ |
|---:|---:|---:|
| 64 | 0.289 | 0.00836 |
| 128 | 0.166 | 0.00450 |
| 256 | 0.0905 | 0.00235 |
| 512 | 0.0474 | 0.00120 |
| 1024 | 0.0243 | 0.000609 |

Run `python -m unittest discover -s tests -p test_cold_tube.py` for the two coarsest grids and the conservation checks. `ColdTube().packet_error(n)` in that test file returns the two tabulated errors for any chosen resolution.
