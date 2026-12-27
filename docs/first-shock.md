[Spherical radiation solver](radhydro.md) · [Galactic winds](sarkar.md) · [Manual](README.md)

# Did the right gas cool?

A shell can have the right pressure and acceleration even when the wrong gas has cooled. Here we take a bubble inspired by [J1416+1223](https://github.com/dfielding14/rincewind/blob/study/classy/study/classy/SHELL.md), label the swept gas by mass and vary the resolution.

## Follow half a million solar masses

![The early entropy of the same gas on several grids and its later temperature compared with an independent prediction](figures/shock-entropy.png)

Start with warm photoionized gas at $n_{\rm H}=0.5$ cm⁻³ and 0.49 times solar abundances for metals. Supply $11.12\,M_\odot$ per year and $9.62\times10^{42}$ erg/s of heat inside 200 pc. These rates are for a full sphere. In the model of the galaxy this flow occupies 44.4% of the sky. We scale the injected power, mass and emerging light by that fraction when combining it with a second flow.

In one wind the second swept cell produces almost all the Hα at blueshifts of 450–540 km/s. Its speed is easy to explain, since integrating the pressure force, radiation force and gravity recovers its acceleration to within 0.4 km/s. How do we know that this gas should be cold?

Keep the wind grid, photon spectrum and physical inputs fixed. Before turning on the wind, divide each of the first four ambient cells into $N$ equal masses. Follow the mass originally in the second cell. At 0.375 Myr all of it is still hot. The bars span the values of $K=(P/k_{\rm B})/n_{\rm H}^{5/3}$ in its $N$ pieces. The squares on the left keep eight of the coarser pieces nearest the source. Both symbols near 32 refer to the same number of pieces in the second mass interval. We moved them apart for visibility.

For a separate prediction, evolve parcels with the pressure and light computed on another grid. Vary the starting entropy while keeping the pressure and initial ion fractions fixed. The dashed line at $K=7.46\times10^6$ K cm² separates parcels that cool below 30,000 K by 1.545 Myr from those that stay hot. It depends on the chosen gas history. The downward triangle is an upper limit. At that age the gas in one cell is 8,840 K. With 2, 4, 8 or 16 pieces its mean temperature is **1.23, 1.47, 1.63 or 1.75 million K**. The independent calculation gets every hot or cold outcome right. The mean still rises by 7.5% from eight to sixteen pieces.

## Resolve the first passage of the shock

![Time spent in the rapid cooling regime and cumulative losses of K below each temperature](figures/shock-loss.png)

As the shock crosses this material, the coarse grid leaves it between $10^5$ and $10^6$ K for **53,000 years**. With sixteen pieces the mean drops to **2,900 years**. Gas motion adds almost the same amount of $K$ in both cases. The excess energy loss is radiative. Reducing both time step limits by four on the coarse grid changes $K$ by only 0.006%.

To see why the heating time matters, take a smooth parcel of fixed mass and elemental composition. Write $\mathcal L$ for the net thermal energy lost per unit volume per second, including exchange with ionization energy. Adiabatic compression raises $P$ in proportion to $n_{\rm H}^{5/3}$ and leaves $K$ unchanged. Between shocks,

$$
\frac{D K}{Dt}=-\frac{2\,\mathcal L}{3\,k_{\rm B}n_{\rm H}^{5/3}} .
$$

A numerically broadened shock can put the gas at intermediate temperatures for too long. In this wind, 91% of the **additional** loss on the coarse grid comes from below one million K. Compare the integral of the loss with the distance from the cooling threshold.

Using the crossing time of nearby mass labels gives a shock speed of 692 km/s relative to the inflow. The adiabatic shock jump at that speed predicts a mean increase in $K$ within 1% of the increase measured from gas motion.

For the second interval, starting at 289–343 pc, doubling $N$ from 16 to 32 changes $K$ by at most **0.84%** on matching mass labels. On the graded grid doubling from 64 to 128 changes $K$ by at most **0.52%**. Changing the spacing nearest the source can move individual values by a few percent. A very thin layer near the source cools at a different time on each grid. The optical light from the whole shell still needs its own convergence test.

## Which cell sets the time step?

![Cell widths and the time step when a swept layer next to the wind rapidly cools](figures/shock-step.png)

On the uniform grids the earliest cooling occurs in gas from the **first** mass interval, closer to the source than the gas in the first figure. It occurs at a different age and mass coordinate on each grid. The curves show the width and allowed gas time step of the most restrictive cell when it belongs to the swept gas.

A thin cell of fixed mass $\delta m$ and radius $r$ moving with the gas has width $\delta m/(4\pi r^2\rho)$. With sound speed $c_s$ and pressure $P$ its estimated time step is

$$
\Delta t \simeq 0.4\,\frac{\delta m\,c_s}{4\pi r^2\gamma P}.
$$

Here 0.4 is the Courant number. The estimate neglects the small flow speed relative to the faces. It agrees with the gas step within 0.06% at the three cold endpoints. On the finest uniform grid, a shell at 219 pc compresses to 0.00038 pc and the allowed step drops to 11 years. Making this region coarser reduces the cost but changes how soon it cools.

## Try the experiment

Choose the spacing of the initial faces to resolve the rapid heating of the newly shocked gas. Compare $K$ on common **mass** intervals and test whether the change can affect their cooling times. Dividing this cell *after* it cools preserves the bright pulse. Try **jwind/first_shock.py** in the student archive to change the spacing nearest the source separately.

The [hydrogen wind](../examples/ionizing_cluster.py) is a smaller example that needs no tables. For the metal cooling and light in this example, unpack **spherical-winds.tar.gz**, enter **student** and run

~~~sh
python jwind/material_bubble.py sweepEqual128 128 --spacing 3 --end .02
python jwind/birth.py 1
python jwind/birth.py 4
python jwind/shock_budget.py 1
~~~

Look in **START.md** for a short script that compares the same gas in both winds. Extend each run separately with **--grow**. The slower, uniformly fine runs can take hours. To inspect the onset of compression without evolving the entire bubble, try **python jwind/first_diagnostic.py 128 0**.
