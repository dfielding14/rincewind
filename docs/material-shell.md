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

If a cell is squeezed below 2% of the width near the tracer, both faces lose their corrections. The mesh pushes them apart at a rate that increases as the width shrinks, limited to eight local sound speeds per face. This protection stays on when the cooling peak disappears. Its reference width is local. If several cells around the tracer shrink together, the reference can shrink with them and the timestep can become very short. Check the cell widths and step count. If the tracer loses its anchor, the peak approaches the shock or the anchor nears a launch limit, the mesh returns to its ordinary motion.

The archive contains `material_shell=True` and a Boolean array `material_shell_faces` with the same shape as `edges`. Each entry describes eligibility at the saved time. A release can occur between outputs or at either stage. Restarting reconstructs the selection from the gas and grid.

The option requires a spherical, single-phase powered wind with cooling, turbulence and a shell target of at least four cells. It excludes separate heat conduction, inflow refinement and the detached contact fits. Compare full launches over several grid spacings and halve both `cfl` and `thermal_limit`. Even excellent conservation and a passing passive test leave the turbulent mixing rate to be calibrated.
