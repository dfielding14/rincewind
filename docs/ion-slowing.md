[Interface charge exchange](interface-cx.md) · [Trajectory code](../rincewind/radhydro/slowing.py) · [Independent tests](../tests/test_slowing.py)

# Fast ions crossing a cloud surface

A proton can take an electron from a slow H atom and leave as a **fast neutral**. The slow atom becomes a proton. Under forward scattering the projectile keeps its momentum at the exchange. Coulomb collisions transfer momentum while the projectile is charged. Oxygen can capture several electrons in one encounter. Its charge, braking rate and emitted spectrum change along the path.

Use the functions in `rincewind.radhydro.slowing` for a single straight path through a uniform, stationary layer. Average over the **incident flux** of nuclei, including the factor of speed. Use the projectile mass for its thermal velocity dispersion. A sequence of layers with different compositions requires carrying the surviving charges and speeds into the next layer. The two speed moments below do not specify that entire distribution. Count nuclei already entering by condensation separately. Check whether an existing drag law charges the wind for the same collisions.

## Inputs and outputs

```python
import jax
import numpy as np
from rincewind.radhydro import slowing

# The columns count free electrons, protons and He+ plus four times He++.
charged = np.array([5.e14, 4.e14, 2.e14])  # cm^-2
speed, T, HI = 1.e8, 1.e4, 6.e14          # cm/s, K, atoms/cm²

p = jax.jit(slowing.proton)(speed, T, HI, charged)
print(p.returned[:, 0])      # fast H I and H II returning to the wind
print(p.deposited.sum())     # probability of joining the cloud
print(1.-p.energy.sum())     # fraction of incident kinetic energy deposited
```

For oxygen, call `slowing.oxygen(table, speed, T, HI, charged)`. Use the [validated charge exchange table](interface-cx.md) from `interface_cx.setup`. Supply the actual columns encountered. These functions do not apply the table's area and column cap again. Use an atomic H column of zero for an ionized barrier, retaining its charged column. A vacuum and a zero Coulomb logarithm disable slowing.

The two trailing axes of a `Passage` are **outcome, initial charge**. Initial charges are 5, 6, 7, 8 for oxygen and 1 for hydrogen. Fields with terminal charges use 5 through 8 for oxygen and 0, 1 for hydrogen.

| Field | Contribution per incident nucleus |
|---|---|
| `returned` | Probability of rejoining the diffuse gas in each terminal charge |
| `deposited` | Probability of joining the cloud in each terminal charge |
| `momentum`, `energy` | Returned probability weighted by the first and second powers of relative exit speed divided by entry speed |
| `captures` | Net H donors ionized by O at charges 6, 7, 8, or by H at charge 1 |
| `light` | Cascade energy in erg, then photons in each supplied line |
| `light_first`, `light_second` | The same yields weighted by the first and second powers of relative **emission** speed divided by entry speed |

There are no light channels for hydrogen. The sum of `returned + deposited` over terminal charges is one for each initial charge. Its charge deficit is exactly the sum of `captures`. Light includes captures by projectiles that subsequently stop.

The parameter `survival` is between zero and one. The default of one returns every ion that leaves above thermal speed. A smaller value deposits a fraction of the mobile nuclei that exchanged **at least once**. This includes hydrogen that exchanged back. A mobile nucleus that never captured always returns. Use zero as a sensitivity test for trapping after exchange. It transfers the remaining momentum and energy of the trapped projectiles to the cloud. Thermalization and imposed trapping need different physical justifications.

For a projectile of mass `m` in grams and immutable charge `q`, `slowing.ion(m, q, speed, T, charged)` returns just the speed ratio. Zero indicates deposition. This gives the high-drag case for bare helium under capture alone. Switching helium interactions off omits both braking and capture by incident helium. It leaves helium **targets** in the charged column.

Use `slowing.critical_speed(m, q, T, charged)` to locate the jump between deposition and escape for a fixed charge. The result is in cm/s. It is independent of the incident velocity distribution. The function inverts the Coulomb range from the cold-plasma upper bound and refines the threshold on the entering ion's speed grid. Splitting an integral here can help resolve the deposition rate with fewer speeds. Ions that reduce their charge can escape below this threshold.

## Conservation in the gas

Let $d$ be the sum of the deposition probabilities, and $k_1,k_2$ the sums of the returned momentum and energy fields. Let $v$ be the incoming speed relative to the cloud, $v_x$ its signed axial component and $V_c$ the cloud velocity. For one incident nucleus of mass $m$, the mass delivery, relative impulse and kinetic energy made available to the cloud are

$$
D=md,\qquad J=m v_x(1-k_1),\qquad Q=\tfrac12 m v^2(1-k_2).
$$

The changes to cloud momentum and total kinetic plus thermal energy in the lab frame are

$$
\Delta p_c=V_cD+J,\qquad
\Delta E_c=\tfrac12 V_c^2D+V_cJ+Q.
$$

Apply the opposite changes to the hot gas. To first order, its random energy changes by $(V_h-V_c)J-\tfrac12(V_h-V_c)^2D-Q$. This accounts for mixing returning nuclei back into the hot flow, including the heat generated by their velocity difference. An extra cost for restoring their velocities would double count the work. For a finite step compute the new bulk kinetic energy from the updated mass and momentum. If incident speeds include turbulence, allocate the changes to thermal and turbulent reservoirs consistently.

Transfer the stopped nuclei in their **terminal** charges. Each net capture converts one cloud H I into H II. A trapped H I projectile therefore replaces the neutral atom used. Local electrical neutrality requires one free electron per net donor plus one per unit charge carried by deposited projectiles. The kernel imposes no energy flux for this current. A separate model can move electron thermal energy between phases, conserving the sum. Track ionization potentials and emitted cascade energy separately from $Q$.

## Coulomb slowing

Write $s$ for the traversed fraction of the layer and $b$ for a target of mass $m_b$ and charge-squared-weighted column $N_b$. In Gaussian cgs units the drift equation is

$$
\frac{d v^4}{ds}=-q^2 A(v),\qquad
A(v)=\frac{16\pi e^4\ln\Lambda}{m}
\sum_b N_b \left(\frac{1}{m_b}+\frac{1}{m}\right)
P\left(\tfrac32,\frac{m_b v^2}{2k_BT}\right),
$$

where $P$ is the regularized lower incomplete gamma function. Integrating $4v^3/A(v)$ from the current speed up to the entry speed gives $\int q^2 ds$. This shared coordinate lets a projectile change charge without restarting its slowing calculation. The code linearly interpolates the integrand and inverts the resulting quadratic on each interval. The default `grid=12` counts speed intervals.

The absorbing cutoff is $3\sqrt{k_BT/m}$. Below it the model assigns the nucleus and its residual velocity to the cloud and ends the cascade. The cutoff also applies at entry when there is a charged column. The drag approximation loses validity there. In the [NRL Plasma Formulary, pp. 31 and 34](https://homepage.physics.uiowa.edu/~ghowes/teach/phys4731/resources/NRL_Plasma_Formulary_2023.pdf#page=32), velocity diffusion makes the decay of mean kinetic energy slower than twice the decay of mean drift. Here the speed moment comes from a deterministic trajectory for each charge history. The default `log=20.` specifies $\ln\Lambda$ directly. Columns alone do not specify the density needed to calculate screening.

## Charge histories and convergence

For oxygen, truncate each charge's path at the layer exit or the thermal cutoff. Use the incident-speed cross section to estimate the mean capture position for an exponentially attenuated beam. Reevaluate the partial cross sections at that speed. Split the probability into no capture and capture. For the latter, integrate over the conditional capture position by Gaussian quadrature. Repeat for each daughter through charge 6. A daughter at charge 5 keeps slowing at charge 5. A neutral-dominated skin may allow further captures, reducing drag and delaying reionization of returning nuclei. Test this approximation especially at columns well above $10^{15}$ cm⁻².

For hydrogen, freeze the [Janev & Smith total exchange cross section, §2.3.1](https://www-pub.iaea.org/MTCD/Publications/PDF/Pub23vol4_web.pdf#page=90) at the entrance speed. Multiply it by the H I and H II columns to obtain forward and reverse optical depths $a$ and $b$. Without stopping, the probability of exiting neutral is $a(1-e^{-a-b})/(a+b)$. The probability of no exchange is $e^{-a}$. The remaining histories end charged after one or more reversals.

Let $c$ be the fraction of the path spent charged. Summing paths with odd and nonzero even numbers of exchanges gives the continuous densities

$$
f_0(c)=a\,B I_0(2z), \qquad
f_1(c)=ab\,c B I_1(2z)/z, \qquad
B=e^{-ac-b(1-c)},\quad z=\sqrt{ab c(1-c)}.
$$

Here $I_0,I_1$ are modified Bessel functions. Add the no-exchange probability at $c=1$. Normalize the continuous quadrature to the exact neutral and reversed probabilities and split it at the charged range to thermalization. For any path exceeding that range, the projectile must have been charged when it stopped. Its net exchange count is zero. Impact ionization, excitation, angular scattering, magnetic stresses and slowing by collisions with neutral atoms are omitted.

Both routines use `nodes=2` by default. Increasing `nodes` improves the sampling of capture positions or charged lengths. Oxygen branches grow as `nodes**3`. Increasing `grid` improves the speed integral. Set both as static arguments of `jax.jit` when overriding them. Neither refinement removes the approximation to the speed dependence of the cross sections. Check the incident speed distribution separately, particularly when some velocities stop and others escape. For zero slowing, [the matrix exponential](interface-cx.md) gives an independent oxygen reference.
