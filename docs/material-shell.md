[Two contact fits](inner-contact.md) · [Moving budgets](outputs.md) · [Entropy test](entropy.md) · [Tests](../tests/test_material_shell.py)

# Follow swept gas as it cools into a shell

A wind can compress a broad layer of surrounding gas long before a cold shell appears. As the layer collapses, a grid centered on the wind tracer can sweep through many of its cells. Mixing two gases in one cell can make both cool too quickly. Fitting sharp contacts *after* collapse keeps this earlier mixing in the solution.

The experimental `material_shell` mesh starts following the gas while the density peak is still warm. A moving face can transmit pressure, work and turbulent heat even when almost no gas crosses it. Cells can join or leave the cold band as they change temperature.

## Compare the two meshes

Pass `--material-shell --turbulence --shell-cells 12` to the wind command. For a comparison with two detached contacts, replace `--material-shell` with `--outer-contact --inner-contact`. Use separate checkpoint directories.

This example checks cooling in a passive wind. Setting the mixing coefficient to zero turns off turbulent heat transport while retaining the shell grid.

```python
from rincewind.bubble import bubble
from rincewind.budgets import check_budgets
from rincewind.entropy import entropy_audit
from rincewind.turbulence import Turbulence

for mesh in (dict(outer_contact=True, inner_contact=True), dict(material_shell=True)):
    run = bubble(10., 30., 8., n=256, end=2., frames=40, shell_cells=12,
                 turbulence=Turbulence(mixing=0.), moving_budgets=True, **mesh)
    print(mesh, max(check_budgets(run).values()))
    for stop in (16, 20, 40):                 # Times 0.8, 1 and 2
        a, b = run["moving_faces"][stop, 2:4]
        if a == b:                           # No cold band yet
            continue
        mass = run["U"][stop, a:b, 0].sum()
        result = entropy_audit(run, start=stop-4, stop=stop, buffer=1)
        print(run["t"][stop], mass, result["mass_deficit"][a:b].sum())
```

Try several earlier starting profiles and more frequent outputs near collapse. The entropy test gives a lower bound on the mass inconsistent with the earlier resolved state and the cooling law. A small amount of low-entropy gas in an earlier cell can weaken the bound for an entire later cell. A zero lower bound cannot establish accuracy.

Repeat with `Turbulence()` to turn on heat transport. Use the [heat and enthalpy calculation](inner-contact.md#try-it-and-measure-the-difference) in place of the passive entropy test. Check **how much gas remains between the tracer and the inner cold edge**. If this gas does work, stores energy or radiates, significantly more heat can cross the tracer than enters the shell. These heat integrals measure different surfaces. Check the thermal cut indices and include `moving_sweep` in an inventory balance.

## Which faces move with the gas?

The [selection and velocity calculation](../rincewind/material_shell.py) uses the following steps.

1. Require face $k=\lfloor n/2\rfloor$ to separate cells above and below half wind by mass. On its ambient side, find the largest density relative to the undisturbed gas. This compression must exceed 4.1. The peak must lie more than six cells inside the outermost swept face, our estimate of the forward shock.
2. Start if the peak is already cold or its cooling time $T/[(\gamma-1)\rho\Lambda(T)]$ is shorter than the wind age. Follow gas from $k$ through the contiguous compressed region around the peak and three cells farther. Stop at least five cells short of the swept face.
3. Move those faces with the reconstructed HLLC contact speeds. Stretch the grid between the source and $k$, and between the far side of the material layer and the outer boundary. This avoids dragging the collapsing gas back across the tracer grid. The shell cell target sets the ordinary spacing before activation. The number of cells that cool can differ substantially from the target.
4. Reevaluate the contact speeds at both hydro stages. Update the spherical volumes with the [same weights as the gas fluxes](inner-contact.md#why-two-speed-estimates-matter). The usual Riemann solver always computes the flux.

## When can gas cross?

A pressure jump of a factor of two or a converging velocity jump of a quarter of the upstream sound speed releases that face. The upstream side is estimated from the lower density. An invalid reconstructed star state also releases the fit. The initial velocity there is the average of the two gas velocities. Hydro skips a stage correction if a new jump appears or the correction reaches a quarter of the smaller sound speed.

If a cell is squeezed below 2% of the width near the tracer, both faces lose their corrections. The mesh pushes them apart at a rate that increases as the width shrinks, limited to eight local sound speeds per face. This protection stays on when the cooling peak disappears. If the tracer loses its anchor, the peak approaches the shock or the anchor nears a launch limit, the mesh returns to its ordinary motion.

The archive contains `material_shell=True` and a Boolean array `material_shell_faces` with the same shape as `edges`. A true entry means that face is eligible for the full contact correction at the saved time. A false entry can mean either no correction or a partial correction during spacing recovery. A release can occur between outputs or at either stage. Restarting reconstructs the selection from the gas and grid.

The option requires a spherical, single-phase powered wind with cooling, turbulence and a shell target of at least four cells. It excludes separate heat conduction, inflow refinement and the detached contact fits. Compare full launches over several grid spacings and halve both `cfl` and `thermal_limit`. Even excellent conservation and a passing passive test leave the turbulent mixing rate to be calibrated.

## What if several cells collapse together?

The local width estimate can shrink along with the cells. Elsewhere, neighboring cells can push on a shared face in opposite directions. Once two radii differ by only a few representable numbers, both faces can round to the same displacement on each step. The cell stays narrow and the timestep becomes vanishingly short.

In double precision $\sqrt{\epsilon}\simeq1.49\times10^{-8}$, where $\epsilon$ is machine precision. Once the width $\Delta r$ falls to $\sqrt{\epsilon}\,r$, rounding the two radii can cost half the significant digits in their difference. Here $r$ is the right radius of the cell.

Sound crosses a hot cell quickly, even at a larger width. Use the same relative threshold to compare the crossing time of the cell with the time to travel one radius at the sound speed of gas at the cooling cutoff. Together the two checks set a reference width

$$
d = \sqrt{\epsilon}\,r\,\max\left(1,\sqrt{T/T_{\rm cutoff}}\right).
$$

Assign each exterior cell a release fraction $b$. It is zero above $2d$, one below $d$ and $2-\Delta r/d$ in between. Consider two examples.

- **A single narrow cell touching neither the tracer nor a boundary.** Change just its two face speeds. If they are separating too slowly, increase their separation rate toward the reference rate below. Apply equal and opposite changes so the speed of their midpoint stays the same.
- **Two neighboring cells.** Pushing on their shared face from opposite sides can keep both cells narrow. Use the smaller of their release fractions to stretch the whole grid toward the reference motion. The cell with the larger fraction can then push its own faces apart a little more.

Across the whole grid, let $s$ be the largest fraction shared by any two neighbors. Include the full $b$ of any cell touching the source, tracer or outer boundary in this maximum. Blend the predicted grid velocity with the reference velocity in the proportion $s$. All remaining cells with $b>s$ have two free endpoints and cannot share a face with each other. Apply their extra opening locally. The source and outer boundary stay fixed.

At both hydro stages, multiply each valid speed correction by $1-\max(b_{\rm left},b_{\rm right})$. At full release neither end of the squeezed cell can undo the opening. At the tracer itself, use $1-s$. The ordinary tracer speed can take it right up to either launch limit. Blending leaves at least a fraction $1-s$ of the original predicted margin for a correction.

During a shared release the predicted motion can change everywhere. If it differs too much from the gas velocity, hydro can still decline a distant correction. The Riemann solver computes the transfers and pressure work even when a fit is lost. Check whether recovery changes the mass of the layer between the tracer and shell and the heat that reaches each edge.

To see why neighboring cells can open together, look at one side of the tracer. Let $k$ be the tracer index, $B$ its ordinary speed, $L$ the length of this part of the grid and $m$ its number of cells. The opening velocity at face $i$ is

$$
w_i=B(1-|z_i|)+(|B|+c_{\max})\left(\frac{i-k}{m}-z_i\right),
\qquad z_i=\frac{r_i-r_k}{L}.
$$

Here $c_{\max}$ is the largest sound speed. The first term stretches the grid with the tracer. The second moves each face toward its evenly spaced position. Subtracting the reference velocities gives a positive opening rate $g=w_{i+1}-w_i$ whenever $\Delta r<L/(2m)$.

Suppose the original face velocities give an opening rate $u$. Blending the whole grid gives $(1-s)u+sg$. At a cell with $b>s$, add $(b-s)\max(0,g-u)$ to this rate. For $b=1$, the final rate is at least $g$.

**A partial release may last a long time.** For example, consider an isolated cell with two fitted faces that originally move with the gas. If $u<g$, its predicted opening rate increases by $b(g-u)$. If the gas speeds stay the same and both fits pass the safety checks, each hydro stage restores a fraction $1-b$ of the change toward the gas speed. Only $b^2(g-u)$ of the extra opening remains. A narrower neighbor can also compress the cell. Very hot gas, a low cooling cutoff or a fine grid can trigger recovery well before the radii lose precision. A short step can still result when gas flows rapidly across a narrow cell.

Find saved profiles near the release threshold.

~~~python
import numpy as np

edges = run["edges"]
first = np.searchsorted(edges[0], run["rsrc"])
r = edges[:, first:]
gas = run["q"][:, first:]
T = gas[:, :, 2] / gas[:, :, 0]
cutoff = run["cooling"][0, 0]
d = np.sqrt(np.finfo(r.dtype).eps) * r[:, 1:] * np.sqrt(np.maximum(1, T/cutoff))
ratio = (np.diff(r, axis=1) / d).min(axis=1)
print(run["t"][ratio < 2], ratio.min())
~~~

Brief releases can be missed between saved profiles. Inspect the step count and transfers through the tracer and both thermal cuts. If a cell is at most 1,024 floating-point spacings wide at its right radius, the solver reports its index, radius and time and stops. It checks for this condition after each batch of steps and when loading a checkpoint. Return to an earlier resolved state or start a fresh comparison on the ordinary tracer mesh. A checkpoint from an earlier version of the code requires its matching solver.

## How much can the release change a wind?

Use the material mesh in the example above with 1,024 cells, time 10, 200 output intervals and `Turbulence()`. Mass and heat below are in simulation units. In a comparison starting from the same gas and grid at time 9.40, one cell near the **outer** edge reached $1.99d$. An earlier rule switched off all fits whenever a width fell below $2d$. Gas crossed the **inner** edge and the mass between the tracer and cold band briefly rose from 6.72 to 24.41. With the local opening, only the two face speeds of that outer cell changed. The intervening mass stayed at 6.72 throughout the episode.

Subtract the heat entering the inner edge from the heat crossing the tracer. From 9.40 to 10, the net heat supplied to the intervening gas was **1.237** with local recovery, **4.091** when every fit was released (`4a09dad`) and **1.237** with spacing recovery off (`ae1fd96`). The three grids needed 371,581, 421,467 and 371,581 steps, respectively. The mesh without recovery is useful for this particular comparison. It lost radial precision in other winds with rapid cooling.

The cost depends on the wind. In two launches with tabulated solar cooling and no turbulent heat, changing from global to local release reduced steps by 14% at 144 cells and increased them by 6% at 288 cells. A 576-cell continuation from 1.625 to 4 Myr needed 13% more steps. At a tracer radius of 1.4 kpc the median shocked-wind pressure, weighted by radial cell width, changed by less than 0.25% in all three comparisons. The 576-cell wind's net outward enthalpy transfer through the tracer rose from 0.011% to 0.020% of injection over 2–4 Myr. **Halving both timestep limits** with the new rule brought this small transfer down to roundoff and reduced the wind mass below $10^5$ K by 25%.

For a more sensitive case, repeat the first example with `Turbulence()`, 128 cells and a cooling coefficient independent of temperature (`alpha=0.`). Several neighboring cells narrowed together. Changing from the global to the new rule raised cold mass at time 2 from 64.2 to 69.7 and cumulative heat crossing the tracer from 19.7 to 26.8. At the inner cold edge the heat changed from 4.39 to 4.34. The number of steps more than doubled. With the new rule, halving both timestep limits reduced tracer heat to 21.9. Reducing $d$ by just 1% in a separate trial brought it to 19.0.

**A stable pressure or heat integral does not establish convergence of the cold mass.** Repeat the launch at different resolutions and inspect which gas joins the cold band.
