[Rincewind](../README.md) · [Manual](README.md)

# What happens to the gas a wind sweeps up?

Start with gas at rest, where we know how fast an adiabatic bubble should expand. Then let the gas fall inward and cool before the wind reaches it. In that case we need a second calculation to tell us what the gas would have done on its own.

[Uniform gas](#a-radiating-shell) · [Adiabatic expansion and conduction](#two-controlled-experiments) · [Cooling flow](#a-wind-in-a-cooling-flow) · [Three cooling laws](#which-parcels-cooled) · [Stalled winds](validation.md#can-the-contact-turn-around)

Run the commands from the repository root after [installation](getting-started.md). The plots here use dbfplot. With Matplotlib alone the scripts use the same data and calculations with different styling. Plotting replaces the corresponding images under `output/`.

## A radiating shell

Use `output/fast.npz` from the [first calculation](getting-started.md). Add pressure and velocity to the density and temperature profiles.

```sh
.venv/bin/python examples/profiles.py
```

![Six snapshots in a uniform medium. The enlargement shows a large density rise and temperature drop across a shell with comparatively little pressure variation.](../examples/profiles.png)

Look at the third row on the right. Pressure changes little across most of the cold shell even as density and temperature change sharply at its edges. This is why the estimate $\rho\propto T^{-1}$ worked. The velocity drop at larger radius locates the shock. The hot, rarefied gas to the left supplies the pressure that pushes the shell out.

The [profile script](../examples/profiles.py) writes `output/profiles.png`. The [mesh schematic](numerics.md#where-the-mesh-puts-the-cells) shows where the code concentrates cells.

## Two controlled experiments

```sh
.venv/bin/python examples/limits.py
```

![The contact follows a three-fifths power of time once it has cleared the source. In a separate pair of radiative runs, conduction lowers the peak temperature.](figures/limits.png)

**Left.** Turn off cooling and conduction. While the ambient pressure is negligible, the wind has supplied energy $Lt$ to a bubble of radius $R$. The swept mass scales as $\rho_0R^3$ and the expansion speed as $R/t$. Equating the two energy scales gives

$$
Lt\sim \rho_0 R^3\left(\frac{R}{t}\right)^2
\quad\Longrightarrow\quad
R\propto \left(\frac{L}{\rho_0}\right)^{1/5}t^{3/5}.
$$

In a self-similar flow the shock and contact have the same exponent. The finite source introduces a second length, $R_\star$. We begin the fit when the contact first clears $5R_\star$, at $t=0.11$. The 96-cell run gives a logarithmic slope of **0.5987** through $t=1$. The dashed curve uses the measured radius at the first fitted time, so this tests the slope alone.

**Right.** Restore cooling. Run two winds on the same 128 stationary cells with $r_{\mathrm{out}}=0.45$. Changing only the constant conductivity from zero to $0.01$ lowers the maximum temperature at $t=0.1$ from $35.20$ to $17.44$. Heat has spread into cooler gas. To measure how much energy the bubble lost, compare the [integrated radiation](outputs.md#close-the-budgets). The peak temperature alone cannot give that answer.

[The script](../examples/limits.py) runs all three calculations and saves `output/limits.png`. These deliberately small runs show the response at one resolution.

## A wind in a cooling flow

Choose a halo whose inflow becomes sonic at $10R_\star$. Give the wind a nominal speed of $8v_{\mathrm{circ}}$ and power $30\dot M_{\mathrm{cf}}v_{\mathrm{circ}}^2$. Now set the power to zero and repeat. Both calculations start from the same steady inflow and turn on the same mixing and flux-limited electron conduction at $t=0$.

```sh
run_inflow() {
    .venv/bin/python -m rincewind.bubble 10 "$1" 8 --n 256 --end 2.1 --frames 80 \
        --diffusivity 5e-5 --spitzer 2e-4 --saturation .3 --inflow-cells 1 \
        --field-cells 2 --cooling-cells 8 --parcels 1200 12 --out "output/$2.npz"
}
run_inflow 30 inflow
run_inflow 0 control
.venv/bin/python examples/overview.py --inflow
.venv/bin/python examples/profiles.py --inflow
```

If you already made `output/inflow.npz` with the [same command](running.md#set-the-wind-relative-to-the-inflow), skip `run_inflow 30 inflow`. The plots read `inflow.npz` and `control.npz` under `output/`.

![Temperature versus radius at the final time and temperature versus time for an ambient parcel near mass coordinate three. The parcel stays hot in the wind calculation while the control cools.](figures/inflow.png)

The two dots on the left mark the same mass of ambient gas in the two runs. To locate it, count outward from the inner boundary in units of $M_0=\dot M_{\mathrm{cf}}R_\star/v_{\mathrm{circ}}$. The selected parcel initially has $2.995M_0$ interior to it. A fixed cell index would follow different gas as the grids move.

Read the right panel in units of $R_\star/v_{\mathrm{circ}}$. The shock reaches this parcel at $t=1.117$. In the control the parcel first cools below $1.5T_{\mathrm{cut}}$ at $t=1.189$. By $t=2.1$ it is near $2.12R_\star$ in the control and $5.53R_\star$ in the wind. In the wind it is still hot, at about $135T_{\mathrm{cut}}$. Following it longer could change that conclusion.

![The inflow initially moves toward the center. The wind reverses the velocity of the swept gas, leaving a hot region between a cold density peak and the forward shock.](../examples/inflow_profiles.png)

Find the parcel at $5.53R_\star$ in the enlarged profiles. The contact lies near $5.02R_\star$ and the forward shock near $6.80R_\star$. The parcel has passed through the shock and lies outside the cold density peak. The [parcel view](../examples/overview.py) is saved as `output/inflow.png` and the [full profiles](../examples/profiles.py) as `output/inflow_profiles.png`. See the [resolution report](validation.md#where-does-the-gas-radiate) for the fraction of radiative losses in poorly resolved gas.

## Which parcels cooled?

Change the slope of the cooling function, $\Lambda\propto T^\alpha$. At fixed sonic radius this changes the [initial inflow and its accretion rate](physics.md#how-does-a-sonic-radius-fix-the-accretion-rate) as well as the postshock cooling rate. We compare each wind with its own control. For this experiment we keep $D=5\times10^{-5}$ and turn off electron conduction.

```sh
parcel_pair() {
    for kind in wind control; do
        power=30
        if [ "$kind" = control ]; then power=0; fi
        .venv/bin/python -m rincewind.bubble 10 "$power" 8 --alpha="$2" \
            --n 256 --end 3 --frames 240 --diffusivity 5e-5 --inflow-cells 1 \
            --field-cells 1 --cooling-cells 8 --parcels 1200 12 \
            --out "output/parcels/$1-$kind.npz"
    done
}
parcel_pair m23 -0.6666666666666666
parcel_pair flat 0
parcel_pair p12 0.5
.venv/bin/python examples/parcel_plots.py
.venv/bin/python -m study.parcel_peaks output/parcels/*.npz
```

[The plotting script](../examples/parcel_plots.py) writes three figures in `output/parcels/`. [The last command](../study/parcel_peaks.py) measures how far the wind lifted initially cold gas and how hot it became.

### Follow individual parcels

![Temperature histories at three initial ambient mass ranks for three cooling slopes. Dots mark shock passage in the wind and crosses mark accretion in the control.](../examples/parcel_histories.png)

Each row follows the same initial mass rank in units of that inflow's $M_0$. A parcel below the dotted line before shock passage was already cold. If it heats and then cools, counting it as newly cooled halo gas would overestimate the effect of the wind.

### Compare parcels at the same time after shock passage

![The fraction of hot arrivals that cool within 0.75 time units, and the mass contributing to each bin of postshock cooling time divided by expansion time.](../examples/parcel_efficiency.png)

The horizontal coordinate is $\chi_{\mathrm{fs}}=t_{\mathrm{cool,post}}V_{\mathrm{fs}}/R_{\mathrm{fs}}$ at shock passage. We wait $0.75R_\star/v_{\mathrm{circ}}$ after each crossing and ask whether the parcel has cooled by then. The lower panel gives the mass behind each fraction. An empty bin has no measured fraction.

| $\alpha$ | Eligible hot mass in $M_0$ | Mass cooled by that age in $M_0$ |
| ---: | ---: | ---: |
| $-2/3$ | 3.94 | 0.00 |
| $0$ | 3.16 | 1.25 |
| $+1/2$ | 4.02 | 2.36 |

The [selection rules](outputs.md#which-hot-parcels-cooled) exclude late arrivals and allow a small uncertainty in the order of shock passage and cooling. These numbers describe the 256-cell runs. The slopes sample different inflows and different ranges of $\chi_{\mathrm{fs}}$.

### Compare cooling and accretion

![Mass that first cooled, cooled again or came from the wind above, and mass with differing cooling or accretion histories across the matched runs below.](../examples/parcel_fates.png)

For $\alpha=0$ the wind keeps about $2.5M_0$ outside the source through $t=3$ that the control has already accreted. Some of that gas has also cooled. The curves overlap in mass and cannot be added.

> **Cooling and accretion are separate events.** A wind can compress gas into a cold shell and keep it away from the galaxy at the same time. [Match the parcels](outputs.md#compare-with-a-wind-off-control) to measure each effect, then [vary the resolution](validation.md) before interpreting the difference.
