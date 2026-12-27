[Formation mesh](material-shell.md) · [Outer contact](outer-contact.md) · [Moving budgets](outputs.md) · [Turbulent transport](turbulence.md) · [Tests](../tests/test_inner_contact.py)

# Follow both faces of a detached cold shell

The wind tracer and the inner thermal edge of a cold shell can be just one cell apart and still see very different heat fluxes. Gas that crosses the inner edge toward the shell is usually very hot. Gas crossing back can be hundreds of times colder. Even if the mass transfers nearly cancel, the shell can receive enthalpy that it promptly radiates. Returning cold gas can also draw turbulent heat from the wind. Resolving this distinction matters when using radiation to infer the strength of mixing.

The experimental `inner_contact` option checks **each side independently** and moves eligible contact faces with the gas during the two hydro stages. It also adjusts the way the grid is spaced between these faces. The gas flux comes from the usual Riemann solver. Turbulent heat and variance can still cross. The temperature threshold still determines which cells count as cold.

## Try it and measure the difference

```python
import numpy as np
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets

options = dict(n=256, end=2., frames=40, turbulence=True,
               shell_cells=12, outer_contact=True, moving_budgets=True)
for both in (False, True):
    run = bubble(10., 30., 8., inner_contact=both, **options)
    start = np.flatnonzero(run["t"] == 1.)[0]
    flow = run["moving_ale"][-1] - run["moving_ale"][start]
    tracer, inside, outside = flow[[4, 2, 3], 7]
    mass = flow[2, 0]
    enthalpy = flow[2, 2] - flow[2, 3:6].sum()
    print(both, tracer, inside, -outside, mass, enthalpy)
    print(max(check_budgets(run).values()))
```

The printed heat integrals are positive outward at the tracer and positive into the cold band at its two edges. The last two numbers on the first line are **net** hydro mass and enthalpy entering through the inner thermal edge. The enthalpy calculation subtracts pressure work, bulk kinetic energy and potential energy. Keep the separate index changes in `moving_sweep` for the inventory balance. Use `region_budget(run, "shell")["persistent"]` to exclude intervals during which the band appears or is replaced.

Pass `--turbulence --shell-cells 12 --outer-contact --inner-contact` to either wind command. Use a separate checkpoint directory for each comparison. The new option requires the [outer fit](outer-contact.md) with a spherical, single-phase powered wind. The default mesh and the outer fit alone retain their original time integration.

When enabled, the archive includes `inner_contact=True`. At each snapshot `inner_contact_face` and `outer_contact_face` are the face indices proposed for the next step, or −1 for a missing fit. They can differ from the thermal cuts `moving_faces[:, 2:4]`. The selection depends on the current gas and grid, so it can change between outputs. No face index has to be stored in a restart.

## Find the wind side of the band

First locate the cold interval $[a,b)$ with at least four cells and at least six cells between $b$ and the outermost swept face. The latter approximates the forward shock. Test the [outer contact](outer-contact.md) and the inner contact separately. Cooling gas just outside the shell can lose its temperature contrast while the wind side remains very hot.

On the wind side, compare the second warm and second cold cells, $a-2$ and $a+1$. Require a density contrast above ten, a hot temperature above ten times the cooling cutoff, pressures within a factor of two and a relative velocity below one quarter of the hot sound speed. The first warm cell must be at or above the cold threshold. The second cold cell must be mostly ambient gas.

If $\rho_{a-1}^2>\rho_{a-2}\rho_a$, the larger logarithmic density rise is at $a-1$. Otherwise follow $a$. Across that face require a positive density rise and repeat the pressure and velocity checks. A cold, dense cell just above the temperature threshold can then cool into the band while the fitted face stays at the same index.

Face $k=\lfloor n/2\rfloor$ must bracket the half-wind tracer. Require the inner fit to lie strictly outside $k$. If the proposed contact coincides with the tracer or lies inside it, release the inner fit. Ramp the correction from zero at $k$ to full strength at the inner fit and back to zero at the outer candidate face.

In this mode both ramps inside the shell use **requested radius**. This scales the widths between each pair of anchors by a common factor. A ramp linear in face index can subtract the same width from every cell, squeezing the narrowest ones. Release a fit if an affected current or proposed width would be at most one tenth of the ordinary shell grid width. Either edge can be released on its own. If neither qualifies, use the ordinary shell mesh.

## Why two speed estimates matter

A mesh velocity estimated before cooling and heat exchange can miss the gas velocity during hydro. A single velocity used at both stages can even let the dense gas flow back across a face that followed the contact exactly at the start of the step.

[The solver](../rincewind/advance.py) recomputes the HLLC contact speed from the four cells around each selected face at each Runge–Kutta stage. At a valid contact moving with this speed, the Riemann mass flux vanishes to roundoff. Pressure still supplies momentum and does work. If the reconstructed star state is invalid or the stage speed differs from the prediction by at least a quarter of the smaller adjacent sound speed, use the predicted motion and ordinary flux there for that stage. A selected face can then exchange gas.

Changing a face speed changes the volume of both neighbors. Let $w$ be the predicted speed, $x$ the starting radius and $y=x+w\Delta t$ the trial radius. Both stages use the area

$$
A=\frac{4\pi}{3}(x^2+xy+y^2).
$$

For a corrected speed $w_j$, the extra swept volume is $V_j=\Delta t\,A(w_j-w)$. Compute the intermediate radius with $4\pi(r^3-y^3)/3=V_1$. Use $(V_1+V_2)/2$ in the same equation for the final radius. Thus the geometry uses the same weights as the gas update. The [implementation](../rincewind/outer_contact.py) factors the difference of cubes to keep small corrections accurate. A step that reverses cell order is retried with a shorter duration.

## What changed in a developed shell?

![Heat and gas crossing a cold shell after the same wind is restarted on three grids](figures/shell-heat.png)

Start with a 512-cell `bubble(10, 30, 8)` with cooling slope $-2/3$ and the local turbulence model. At $t=1$, keep the cells or [split each into two or three](running.md#refining-a-checkpoint). Increase `shell_cells` from 12 to 24 or 36 accordingly. Measure the transfers through $t=2$. During this interval the source supplies 2,710 energy units.

In the upper left, subtract heat reaching the inner edge from heat crossing the tracer. At 1,536 cells this difference is **1.07** with the outer fit alone, **0.24** with both speeds estimated once per step, and **0.004** with both updated at each stage. The middle choice is a research control. The upper right counts the enthalpy of gas flowing into the cold band even if that gas flows out during the next stage.

The three restarts inherit the same shell. With the [material mesh](material-shell.md) on from launch, more warm gas can survive between the tracer and the inner edge. When it does work and radiates, a difference between the two heat integrals is expected.

## Checks before interpreting a wind

Repeat the calculation with `Turbulence(mixing=0.)` and apply the [entropy test](entropy.md) from several starting times. Check shell formation as well as late evolution. A small late deficit can hide earlier numerical losses. Compare both heat integrals and the tracer heat over the same time interval. Opposing mass transfers require measurements at each hydro stage, since even a single step can contain both signs.

A well-balanced global budget tests conservation. A contact fit tests how much the result depends on moving gas across a sharp interface. Neither establishes the physical mixing rate. Repeat from launch at several resolutions, vary the shell cell target and halve both `cfl` and `thermal_limit`. A matched restart isolates changes in the later evolution but retains errors inherited from the parent.

Switching on `inner_contact` also changes the outer fit and the compiled arithmetic. To isolate the contribution of the inner fit, use a research control that makes the density contrast requirement in `propose_inner` too large to qualify. Compare the two integrations up to the first selected inner face.
