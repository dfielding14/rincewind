# A conditional upper bound on cloud mass from a line trough

**For the hydrogen-fitted gross-exchange winds of J1416+1223, ten-solar-mass clouds cover too little of the UV light at the relevant velocities.** We test this on representative posterior trajectories without assuming a Si II ionization fraction, measuring a Si II* column or assigning the unresolved velocity width to a particular process.

Adopt the thermal-pressure-balanced, single-population wind solutions and Poisson encounter statistics from the [hydrogen fits](MODEL.md). The [COS measurements](DATA.md) give a simultaneous lower bound $D_{\rm lo}=0.307$ on the mean fractional deficit at 1193 Å between 200 and 400 km/s blueshift. This bound assumes the stellar continuum and error prescription in that analysis. Allowing contaminating absorption to remove up to 10% of the incident light lowers the required wind deficit to 0.207.

## Run the example

Follow [the study setup](README.md) to prepare the cooling table. From the repository root, run

```sh
python -m study.classy.test_bound
python -m study.classy.mass_bound
python -m study.classy.mass_bound --law fb22-low --full
```

The first example runs a small fit. The last command repeats the larger physical-prior hydrogen fit. Set `--law fb22` to use area 2 or `--law fb22-net` for the net transfer control.

## From mean optical depth to maximum absorption

For one central ray, shell $i$ contributes $dN_i$ hydrogen nuclei per unit area and $\ell_i$ expected cloud encounters in a reference wind. Rescale the cloud radius by $\alpha$, mass by $\alpha^3$ and both drag and mixing coefficients by $\alpha$. This preserves the trajectory and column. At speed $v$, let $\tau_i(v)$ be the total optical depth through **one** randomly encountered cloud, summing all contributing transitions, before any instrumental convolution. It includes the random line-of-sight speed and chord. Then

$$
T(v) = \exp\left[-\sum_i\frac{\ell_i}{\alpha}
       \mathbb E\left(1-e^{-\tau_i(v)}\right)\right].
$$

The key is concavity of $1-e^{-t}$. If $M_i(v)$ bounds the **mean** optical depth of one reference encounter from above, then

$$
T(v)\ge \exp\left[-\sum_i\frac{\ell_i}{\alpha}
                  (1-e^{-\alpha M_i(v)})\right].
$$

For a uniformly dense sphere the mean hydrogen column per intersection is $dN_i/\ell_i$. To overestimate the strength of a blend, we independently assign all the silicon to the ground state and allow an additional excited population. At $10^4$ K and under collisional excitation the local upper fraction in the excited state is

$$
p_* = \frac{1.919\, n_{e,\max}}{1650+2.919\,n_{e,\max}},
\qquad n_{e,\max}=\frac{P_{\rm thermal}}{k_B T_c},
$$

in cm$^{-3}$. This puts the entire pressure budget in electrons. The wind likelihood ordinarily assigns half to electrons. The two-level approximation uses the density calibration of [Xu et al. (2023)](https://doi.org/10.3847/1538-4357/acbf46). We require neither their observed ion columns nor a constant ionization or depletion fraction. A strong source of radiative excitation can violate this population bound.

Use positive blueshift speed in the reference frame of 1193.29 Å. For each transition $j$, write $r_j=\lambda_j/1193.29$ and $u_{ij}=r_j u_i+c(1-r_j)$. For an interval $B$ in the intrinsic spectrum define $d_{ij}$ as the smallest distance from $u_{ij}$ to $B$. One bound valid everywhere in $B$ is

$$
M_i(B) = 1.497364\times10^{-15}
\frac{3.24\times10^{-5} Z_i dN_i}{\ell_i}
\sum_j p_j f_j\lambda_j r_j
\max_s\frac{e^{-d_{ij}^2/(2s^2)}}{\sqrt{2}\,s}.
$$

Here $f_j$ is oscillator strength, $Z_i$ the modeled cold metallicity in solar units and $p_j$ either 1 or $p_*$. Count 1190.42, 1193.29, 1194.50* and 1197.39* together. Wavelengths are in Å and speeds in km/s. The maximum is attained at $s=d_{ij}$ clipped to the allowed interval. Its lower endpoint is $1.7\min(1,r_j)$, the rounded-down thermal dispersion for silicon. Its upper endpoint is $\sigma_H\max(1,r_j)$, the fitted Gaussian broadening of the H profile. This envelope permits many combinations of Gaussian thermal width and random cloud speed. A mixture of Gaussian widths in that range works too. The calculation independently maximizes at every velocity. A real line cannot usually realize all those maxima at once.

The average deficit after any fixed positive instrumental convolution has upper bound

$$
D_W \le 1 - \sum_B w_B\exp\left[-\sum_i\frac{\ell_i}{\alpha}
                         (1-e^{-\alpha M_i(B)})\right].
$$

The nonnegative weights $w_B$ integrate the instrument's probability of moving light from $B$ into the 200–400 km/s window, divided by its width. The calculation uses the full Gaussian kernel with dispersion 19.5 km/s, allowing total absorption in the negligible off-grid tails. Each interval uses its most opaque possible velocity. Refinement tightens this bound on a fixed radial quadrature.

For $M\ge0$, $(1-e^{-\alpha M})/\alpha$ decreases with $\alpha$. Thus at fixed reference trajectory, the deficit bound decreases with launch mass. Bisecting in $\log_{10}m_0$ gives the largest mass permitted by the bound. This is a necessary condition. Even clouds below this limit could absorb too little.

## Sampling the physical prior

At fixed reference log mass $y=\log_{10}(m_{\rm ref}/M_\odot)$ and maximum reference radius fraction $q=\max(R_c/r)$, the allowed interval of $a=\log_{10}\alpha$ is

$$
\max[-3,(1-y)/3]\le a\le\min[0,(6.5-y)/3,\log_{10}(0.1/q)].
$$

The map from $(\log_{10}(m_0/M_\odot),a)$ to $(y,a)$ has unit Jacobian. The H profile is independent of $a$ at fixed $y$. Use the interval length times the hydrogen likelihood to marginalize over scale exactly. Empty intervals give zero probability. In this fit the physical mass is 10 to $10^{6.5}$ solar masses. The reference mass can be much larger.

With 1,024 posterior trajectories per gross law, the largest upper deficits for clouds of at least 10 solar masses were 0.1425 and 0.1287 (area 2 and 1/3). Both fall below 0.307. Continuing the *same trajectories* beyond the mass prior yields median upper limits of 0.184 and 0.0945 solar masses. With 10% other absorption the limits become 0.99 and 0.53 solar masses. **These are medians of necessary upper bounds across sampled states.** The calculation cannot give a credible interval for the mass or rule out unsampled trajectories. The net-transfer control has multiple branches, some of which allow much higher masses.

## Limits of this test

The envelope applies to the *expected* absorption on a central Poisson ray. A structured UV source, ray correlations or small numbers of clouds across a bright source can change the comparison to an observed aperture. Use the appropriate normalized, nonnegative continuum and instrumental weights when applying it elsewhere. Here the absorption is averaged uniformly in velocity. The assumed LSF is approximate.

The mean column per hit, velocity and metallicity come from the wind equations. A distribution of cloud sizes, additional absorbers, non-Gaussian velocity components, natural wings, an elevated Si/O ratio, substructure at very high electron density or noncollisional excitation can change the bound. Limited knowledge of the true hydrogen profile is especially important. The hydrogen and Si measurements rely on overlapping data. We test consistency without assuming independent likelihoods.
