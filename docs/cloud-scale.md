[Manual](README.md) · [Example code](../examples/cloud_scale.py)

# Can two identical winds absorb different amounts of light?

Yes. Small clouds put more surface in front of the stars. In the [Fielding & Bryan model](https://doi.org/10.3847/1538-4357/ac2f41), changing the mixing and drag coefficients along with the cloud size can leave the entire gas flow unchanged. A line that saturates inside one cloud still responds to its projected area.

## Try the experiment

From the repository root, with the [environment active](getting-started.md), run

```sh
python examples/cloud_scale.py
python examples/cloud_scale.py --tube
```

The first command evolves two spherical winds on 64 cells, then sends light through each final profile. The second uses a flared tube. Both measure a central ray and bound the fraction of ionizing photons it transmits. There is no need to download data. Increase `--n` to check resolution. The angular radiation calculation costs more as the grid grows.

Here are the spherical results at $t=1$. Each column represents **one wind** with a single cloud launch mass. The launch masses are 100 and 0.195 solar masses per cloud.

| At 64 cells | Reference | One eighth the radius |
| --- | ---: | ---: |
| Total cloud mass in solar masses | $3.98\times10^6$ | $3.98\times10^6$ |
| Central cold H column in cm$^{-2}$ | $3.26\times10^{19}$ | $3.26\times10^{19}$ |
| Central geometric covering | 5.6% | 36.9% |
| Si II 1260 equivalent width | 12.4 mÅ | 76.2 mÅ |
| Axial transmission from a central source | 94.3% | 70.9% |
| Escaping fraction from distributed stars | 93.8% | 69.8% |

At 512 cells, the stellar escape fractions are about 94% and 69%. Turn up the ionizing source by a factor of ten and the difference falls to about two percentage points. Once both populations are highly ionized, recombinations throughout their volume limit the absorbed luminosity. In this example the winds stay dilute to $t=1$. Check the volume fraction again if you run longer.

The flared wind transmits 90.6% and 47.8% along the axis. The [lower limits](radiation-axis.md) from cloud covering and recombination are 90.1% and 47.1%. These fractions describe a point source viewed down the tube. The distributed source uses a different calculation and requires spherical symmetry. Compare cloud sizes *within* each shape. Changing the shape at fixed `sonic` and `energy` also changes the inflow and the absolute injected power.

## Hold the dynamics fixed

Keep mass injection rates, temperatures and boundary conditions fixed. Multiply individual launch mass by $a^3$ and both the turbulent mixing and drag coefficients by $a$. The rate of injecting clouds by number is divided by $a^3$. Use FB22 without fragmentation or coagulation.

For cloud radius $R_c$, density contrast $\chi$ and velocity difference $w$, the [exchange equations](multiphase.md#when-do-clouds-grow) involve

$$
\frac{f_{\rm turb}|w|}{R_c\sqrt{\chi}},\qquad
\xi=\frac{R_c}{f_{\rm turb}|w|\,t_{\rm cool,m}},\qquad
\frac{C_{\rm drag}\,w|w|}{R_c\chi}.
$$

All three combinations are unchanged. Pressure balance maintains the radius ratio $a$ as the gas evolves. Both winds have the same condensation, stripping and acceleration, including the reaction on the hot gas. Destruction at a fixed fraction of the launch mass respects this scaling. Keep the separate [turbulent transport coefficients](turbulence.md) of the diffuse gas fixed. Turbulence carries very little heat in this early example.

A second symmetry involves the **area of the tube**. Multiply it at every radius by $b$, preserving its shape. Multiply the total hot and cold injection and inflow rates by $b$ at fixed individual cloud mass. Volumes and inventories scale by $b$. Densities, speeds and axial columns stay the same. Intrinsic luminosities and total outflow rates scale by $b$. Changing the *shape* can change the dynamics. At fixed dimensionless power, `bubble` also adjusts the absolute power to the [inflow rate](geometry-inflow.md).

## Use a second observable

On a radial ray, the mean number of cloud interceptions is $\lambda=\int n_{\rm cl}\pi R_c^2\,dr$. It becomes $\lambda/a$ after the cloud rescaling. For Poisson encounters the fraction of covered rays is $C=1-\exp(-\lambda/a)$. Optical depth through each cloud scales as $a$ at fixed ion abundance. In optically thin lines these changes cancel. Saturated lines still depend on the interception probability.

For a point source, a wind absorption trough of depth $0<d<1$ requires $d\le C$, giving $a\le\lambda/[-\ln(1-d)]$. Unrelated absorption can invalidate this bound. For an extended source, average transmission and covering over rays through the source.

The [Si II calculation](absorption.md) here fixes the ion abundance per H nucleus by hand. The separate [continuum calculation](radiation-clouds.md) solves for stationary hydrogen ionization in a spherical wind. It treats starlight as distributed throughout the source and assigns a thermal continuum to diffuse and mixing losses. It omits helium reactions, dust, and heating of the underlying flow. The hydrogen solution does **not** supply a silicon ion fraction.

The [line and continuum tests](../tests/test_cloud_similarity.py) check rate scaling, unit conversion and absorption of light from an extended source. When interpreting a fitted cloud mass, vary the assumed mixing and drag coefficients, test [multiple launch populations](cloud-sizes.md) and check if the model can reach the depth of the strongest clean line.
