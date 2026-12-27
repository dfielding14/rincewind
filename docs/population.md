[Rincewind](../README.md) · [Manual](README.md) · [Clouds](multiphase.md)

# Fragmentation and coagulation

This page describes the single-mass number model. For an evolving mass distribution with transfers between sizes, use [cloud mass and velocity bins](cloud-bins.md). See the [analytic tests](kinetic-validation.md) for a case where cloud area changes even at constant total mass and number.

At the same cold mass and pressure, eight times as many equal clouds have half the radius and twice the total area. This can change drag, mixing and the probability of intercepting a cloud along a sightline. The default `population="fixed"` changes the count only through injection, transport and destruction. To explore how breakup and mergers affect the wind, choose a [number source](../rincewind/population.py) independently of the hot–cold exchange law.

```python
from rincewind.clouds import Clouds
from rincewind.population import BreakupCoagulation
from rincewind.wind import simulate

number = BreakupCoagulation(fragment_efficiency=.1, collision_speed=.05,
                            min_mass_fraction=.02)
clouds = Clouds(.002, .3, 1.e-7, .0025, population=number)
run = simulate(clouds=clouds, n=32, end=.006, frames=2)
print("Number added by breakup", run["cloud_fragmented"][-1])
print("Number removed by mergers", run["cloud_coagulated"][-1])
print("Number budget error", run["cold_residual"][-1, 4])
```

This short run injects 120 clouds. Breakup adds about 2.85 and mergers remove about 0.019. The count budget closes to within $10^{-11}$ in double precision. These coefficients are illustrative. Both rates default to zero. Set one coefficient at a time to isolate each process. Add the following options to a wind or bubble command with `--clouds`.

```sh
--cloud-population breakup_coagulation \
--population-params '{"fragment_efficiency":0.1,"collision_speed":0.05,"min_mass_fraction":0.02}'
```

## What changes in each shell?

Cold mass $M$ and effective count $N$ are the first and zeroth moments of the population. Every shell uses a single mass $m=M/N$, density $\rho_c=P/T_c$ and radius $R=(3m/4\pi\rho_c)^{1/3}$. The following rates change $N$ while leaving mass, radial momentum, energy and wind tracer unchanged. Unlike shredding into the hot phase, breakup keeps the fragments cold. Changes in $N$ enter the radius used to evaluate hot–cold exchange at the next rate evaluation, including the midpoint of the same step.

Let $V$ be the shell volume, $m_0$ the individual launch mass, $w$ the hot–cold velocity difference and $\chi=\rho_c/\rho_h$. For a populated shell,

$$
\frac{dN}{dt}=B-D,\qquad
B=\frac{\beta N}{t_{\rm cc}}\max\left(0,1-\frac{m_b}{m}\right),\qquad
D=\frac{N^2}{2V}\,\pi(2R)^2 u_{\rm pair},\qquad
t_{\rm cc}=\frac{\sqrt{\chi}R}{|w|}.
$$

- `fragment_efficiency` is $\beta$, the number of binary splits per cloud per crushing time far above the cutoff. Each split adds one cloud. Breakup stops at zero slip or if the surrounding gas is no hotter than the clouds.
- `min_mass_fraction` sets the daughter mass floor $m_d=m_0\max(\texttt{min\_mass\_fraction},\texttt{destroy\_fraction})$. Breakup requires a parent heavier than $m_b=2m_d$, so both equal daughters would survive. The model immediately represents the new population by its mean mass. At fixed mass, pure breakup approaches $m_b$ from above. The solver caps the count added using the updated mass, even during simultaneous shedding. Existing clouds below $m_b$ remain subject to the usual mass exchange and destruction rules.
- `collision_speed` is $u_{\rm pair}=\langle p_{\rm stick}v_{\rm rel}\rangle$ in solver velocity units. The model treats positions as uncorrelated and uses the geometric cross section of two equal spheres. Each merger removes one cloud, and the factor $1/2$ counts each pair once. $N$ is a continuum expectation, so using $N^2/V$ preserves the total rate when a uniform shell is subdivided, even when individual shells contain less than one cloud on average. Mergers can continue at zero slip or equal phase temperatures.

No new clouds form in empty shells. The timestep resolves the gross count rates even when they cancel, and resolves the breakup relaxation rate $\beta/t_{\rm cc}$ just above the cutoff. This keeps $N$ positive in surviving populations. `cold_merged` records kinetic energy lost in **transport** when bulk velocities are averaged. It is independent of the merger count. The model carries one bulk velocity per shell and has no reservoir of random kinetic energy to dissipate in collisions.

To inspect the instantaneous rates in a saved run, supply the shell volumes.

```python
from rincewind.clouds import coupled_rates
from rincewind.physics import Cooling
from rincewind.radial import volumes

table = run["cooling"]
cooling = Cooling(*table.T) if len(table) else None
exchange, counts = coupled_rates(run["q"][-1], run["cold_U"][-1],
                                 Clouds.from_run(run), cooling,
                                 volume=volumes(run["edges"][-1]))
print(counts.fragment.sum(), counts.coagulate.sum())
```

## Which process wins?

Hold mass, volume, pressure, contrast and slip fixed and define $f=M/(\rho_c V)$ (`cloud_filling`) and $R_b=(3m_b/4\pi\rho_c)^{1/3}$. Since $NR^3$ is constant,

$$
\frac{dR}{dt}=\frac{f u_{\rm pair}}{2}-
\frac{\beta |w|}{3\sqrt{\chi}}\max\left(0,1-\frac{R_b^3}{R^3}\right).
$$

When both processes are active, compare their speeds using $\eta=3 f u_{\rm pair}\sqrt{\chi}/(2\beta |w|)$. If $0<\eta<1$, large clouds fragment faster than they merge and the radius approaches $R_b/(1-\eta)^{1/3}$. At $\eta\ge 1$, mergers win at every finite radius. The wind can move between these regimes as it expands or as the clouds accelerate.

With mergers alone $R$ grows linearly. If the two speed coefficients are equal to $a$ and $R>R_b$, then $R^4=R_0^4+4aR_b^3t$. [One-shell tests](../tests/test_population.py) check second-order time convergence to these two solutions and saturation under pure breakup.

## Physical interpretation and limits

[Gronke et al. (2022)](https://arxiv.org/abs/2107.13012) found fragmentation, increased interface area and a broad clump mass spectrum in turbulent gas. [Monaco (2004)](https://academic.oup.com/mnras/article/352/1/181/997502) used a cloud collision kernel with a geometric contribution in a two-phase interstellar medium. [Gronke & Oh (2023)](https://doi.org/10.1093/mnras/stad1874) found that gas inflows induced by cooling can draw droplets together.

The crushing-time split rate, its taper and a constant sticking-weighted speed are **uncalibrated hypotheses** for this wind model. There is no cooling-driven attraction, clustering or size-dependent velocity. Compare each source separately with fixed number, vary the mass floor, and check that the gas stays dilute. Calibrating the two rates requires tracking splits and mergers separately in resolved simulations. A change in total count alone cannot distinguish the two.

A single mean mass cannot predict the survival of a large-cloud tail. At fixed $N$, $M$ and $\rho_c$, the equal-sphere area is an upper bound on the area of a distribution of spherical clouds because $m^{2/3}$ is concave. Deformation or extended wakes can add area outside this approximation. Avoid counting the same increase in area twice when combining breakup with an exchange law calibrated on an entire fragmenting cloud and its wake.
