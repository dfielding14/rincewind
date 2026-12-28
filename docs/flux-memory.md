[Manual](README.md) · [Turbulent pressure](cascade.md) · [Wind tests](cascade-tests.md)

# A finite response time for turbulent transport

An eddy takes time to carry heat. If stars already stir a supersonic wind, instantaneous diffusion lets a small change at a cloud source alter the gas far upstream. Capping the *power* in this flux leaves its small-signal propagation unchanged. **Flux relaxation** gives the signal a finite speed relative to the wind. In the absence of driving and decay, it recovers the original diffusivity for slow, weak variations.

Use this option to test sensitivity to the eddy response time. Both [wind solvers](cascade.md) keep the original diffusion law by default.

```python
from rincewind.cascade import Cascade

eddies = Cascade(fraction=.3, length=.1, mixing=.33, flux_memory=True)
```

Pass `turbulence=eddies` to `simulate` or `bubble`. In a radiating wind, give the driving length in cm and use `Medium(turbulence=eddies)`. Either solver can also use `separate_wakes=True`. The option requires positive `mixing`. The compression veto and the requirement that both sides of a face contain eddies remain in effect.

With [cloud volume displacement](displacement.md#why-must-the-eddies-respond-gradually), a heat wave traveling with a stream can amplify short waves arbitrarily fast. To use flux memory there, set a [positive response time for changes in open volume](porosity.md). The compression and driving of the currents then follow the modified equations on that page.

## What can travel upstream?

For specific energy $y$, write $j=\langle u'_r y'\rangle$ for the signed turbulent flux per density. A weak scalar disturbance at fixed uniform density and velocity obeys

$$ D_t y=-\partial_r j,\qquad D_t j=-\sigma^2\partial_r y-j/\tau,\qquad D_t=\partial_t+v\partial_r. $$

Here $\sigma=\sqrt{2k/3}$ is the radial rms speed, $D=C_{\rm mix}L\sqrt{2k}$ is the original diffusivity and $\tau=D/\sigma^2$. Choosing $C_{\rm mix}=1/3$ gives one eddy turnover time $L/\sqrt{2k}$. Signals travel at $v\pm\sigma$. For a stationary disturbance and $v>0$, the decaying upstream solution has length $D/v-v\tau$ only if $v<\sigma$. Omitting the advection of $j$ would leave the usual upstream length $D/v$ in steady flow.

A pulse starting with zero flux gains variance $2D[t-\tau(1-\exp(-t/\tau))]$. This approaches $\sigma^2t^2$ at early times and $2Dt$ at late times. [Blackman & Field (2003)](https://arxiv.org/abs/astro-ph/0302013) developed a relaxation model for a mean scalar. [Brandenburg, Käpylä & Mohammed (2004)](https://arxiv.org/abs/astro-ph/0306521) and [Snellman et al. (2012)](https://arxiv.org/abs/1112.4777) tested this approach in homogeneous turbulence. Its application to an expanding, cooling wind is a hypothesis.

### Coupling to pressure

Use $y=(e,k,kL)$, $Y=e+k$, $g=\gamma-1=2/3$, $P=g\rho Y$, sound speed $c=\sqrt{\gamma P/\rho}$, cross section $A$ and expansion rate $\theta=A^{-1}\partial_r(Av)$. Away from shocks, driving and decay,

$$
D_t y_i=-a_i y_i\theta-(A\rho)^{-1}\partial_r(A\rho j_i),\qquad
D_t j_i=-(a_i+1/3)j_i\theta-\sigma^2\partial_r y_i-j_i/\tau_{\rm eff},
\qquad a=(2/3,2/3,1/3).
$$

The compression law keeps $j_i/(\sigma y_i)$ fixed in adiabatic motion alone. Quiet gas carries zero flux. For positive energies define the combined imbalance $H=(j_e+j_k)/(\sigma Y)$ and the largest normalized imbalance

$$ h=\max[3|H|,\ |j_e|/(\sigma e),\ |j_k|/(\sigma k)]. $$

Use $\tau_{\rm eff}=\tau(1-h^2)$. Shortening the response time at large imbalance avoids persistent saturation. The functional form is a modeling choice. The factor three has a wave-speed justification.

Set $S=\sigma/c$, $j=j_e+j_k$, and $z=\lambda/c$ for a characteristic speed $\lambda$ relative to the gas. With $q=\delta\ln\rho$, the four principal equations are

$$
\lambda q=\delta v,\quad \lambda\delta v=g(\delta Y+Yq),\quad
\lambda\delta Y=gY\delta v+\delta j+jq,\quad \lambda\delta j=j\delta v+\sigma^2\delta Y.
$$

Eliminating the perturbations gives

$$ F(z)=z^4-(1+S^2)z^2-2 H S z/\gamma+S^2/\gamma=0. $$

For $h<1$ and $S>0$, $F(\pm S)=-S^2(g\pm 2H)/\gamma<0$, while $F(0)>0$. The four roots are real and separated by $-S,0,S$. The additional eddy pairs have speeds $\pm\sigma$. Since $S^2\le3/5$, $F(\pm1.28)>0$ even at the worst allowed $S,H$. Both solvers use **$1.28c$** in the wave timestep. At zero flux the faster speed is

$$ c_+=c\sqrt{[1+S^2+\sqrt{(1+S^2)^2-4S^2/\gamma}]/2}\ <1.16c. $$

A disturbance traveling at speed $v_s$ cannot send small signals against smooth inflow faster than $1.28c$ in its own frame. **Mach 1 alone is insufficient.** For uniform unforced gas with $j=0$ and inflow speed $u=|v-v_s|>c$, constant mass, momentum and energy fluxes give the pressure precursor length

$$\ell_P=\frac{D}{u}\frac{u^2-c^2/\gamma}{u^2-c^2}-u\tau.$$

It is positive only for $c<u<c_+$. These results apply to the smooth equations inside the bounds. A hard projection held continuously at a bound changes the principal equations. Shocks, active bounds, numerical reconstruction, radiation and independent conduction require separate checks. A delayed heat flux can briefly move heat up the temperature gradient. An entropy inequality for this compressible system remains to be established.

## Conservation and diagnostics

The [kernel](../rincewind/flux_memory.py) moves the signed moments $J_{e,k}=M j_{e,k}/\rho$ with the gas. For each eddy population with length $L_j$ and energy fraction $f_j=K_j/K$, store $M f_j (j_{kL_j}-L_j j_k)/\rho^{2/3}$. This difference vanishes at uniform length even when new wakes change the stellar energy fraction. Injection and shedding add uncorrelated material. Condensation removes its share. Eddy decay and numerical pressure limiting transfer the corresponding part of $j_k$ to $j_e$ and reduce $\sigma$. Relaxation of $J$ itself spends no energy.

**Replacing eddies erases part of the flux.** For a single population, decay damps $j_e+j_k$ at the additional rate $C_D\sqrt{2k}/L$. If uncorrelated stirring continually restores the same $k,L$ at fixed density, a weak steady gradient of $Y$ gives an effective diffusivity $D/(1+3C_D C_{\rm mix})$. Even subsonic transport can change substantially. The diagnostic `turbulent_diffusivity` reports the nominal $D$.

Let $R=A\min\rho\,\min\sigma$ be the local mass rate on an eligible face and $G$ the [diffusive conductance](cascade.md#optional-radial-transport). Write $d_i=j_i/\sigma$. Each cell has two nonnegative directional inventories $M(y_i\pm d_i)/2$. Bound $R\Delta t$ by the smaller cell mass and use the surface power

$$
F_i=\frac{W}{2}[(y_i+d_i)_{\rm left}-(y_i-d_i)_{\rm right}],\qquad W=\frac{2RG}{R+2G}.
$$

Each direction sends at most its own inventory. Update gas energy with $F_e+F_k$ and eddy inventories with $F_k,F_{kL}$. Internal transfers telescope exactly. For a steady weak linear gradient on a uniform grid, $W/R=D/(D+\sigma\Delta r/2)$ cancels the leading excess diffusion from upwinding. The flux equation uses $R$ and a local implicit relaxation with $1-h^2$ factored as $(1+h_{\rm old})(1-h_{\rm new})$. A scalar quadratic gives the new imbalance. This discretization is first order for flux transport. A closed face clears the memory in both adjacent cells, adding damping at shocks and boundaries. An active region only two cells wide would retain no memory.

With two eddy populations, a change in composition alone moves at $j_k/k$ relative to the gas. The sign of $F_k$ selects the donor at each face. Let $f_{j,\mathrm D},f_{j,\mathrm R}$ be the donor and receiver energy fractions. Use

$$
a_j=\min(f_{j,\mathrm D},2f_{j,\mathrm R}),\quad
p_j=\frac{a_j}{\sum_i a_i},\quad
b=\min\left(\sum_j a_j,\ \sum_j\min(f_{j,\mathrm R},2f_{j,\mathrm D})\right).
$$

Population $j$ carries $p_j$ times the computed fluxes of $k$ and $kL_j$. Block a face with $b=0$. Otherwise multiply the single-population $R,G$ by $b$ and cap $R$ so that $R\Delta t\,p_j\le \min(M_l,M_r)\min(f_{j,l},f_{j,r})$ in every shared channel. Each outgoing half inventory can then supply its transfer even when the energy and length moment move in opposite directions. Bounding $(kL_j\pm d_{kL_j})/(k\pm d_k)$ locally keeps a length in the range of contributing lengths.

In smooth gas the face fractions equal the donor fractions and $b=1$. Across sharp jumps, the factor two is a numerical choice that limits how much a rare population can carry. No eddy energy enters a cell from a population absent there. The overlap $b$ is independent of the flux direction, though the inventory cap and length flux weights can switch abruptly. Signed transport needs this choice of donor. Near equal stellar and wake shares the symmetric minimum used in [ordinary diffusion](cascade.md#transport-with-separate-wakes) gives a centered composition flux. At constant $C=F_k\Delta t/K$ a mode of grid wavenumber $\theta$ would gain a factor $\sqrt{1+C^2\sin^2\theta}$ per step. The donor update has squared gain $1-2|C|(1-|C|)(1-\cos\theta)\le1$ for $|C|\le1$.

For example, take equal mean populations, uniform $k=e=1.5$, $\sigma=1$, $j_k=-j_e=0.8k$, unit grid spacing and a time step of 0.15. Use zero decay and a very long flux relaxation time. A composition wave of wavelength four cells and amplitude $10^{-7}$ grows by a factor of 38.87 in 512 centered steps. Using the donor, its amplitude falls to 0.0225 of the initial value in 32 steps and reaches roundoff by 512. The total energy and pressure stay uniform.

The fraction speed lies inside the eddy signal speeds. With isotropic pressure, fraction gradients drive the length moments without entering the principal pressure block. [Directional wakes](wake-stress.md) require an additional bound on the pressure carried by the fluxes. The shared nominal response time uses the energy-weighted length. Neither turbulence model carries an independent radial mass or ion flux through this mechanism.

Inspect the following fields in `simulate` output or `Wind.profile(state)`.

| Field | Meaning |
|---|---|
| `turbulent_power`, `turbulent_k_power` | Instantaneous heat and eddy powers through each face, positive outward. In cgs these are in erg/s. |
| `turbulent_heat_cap`, `turbulent_k_cap`, `turbulent_blocked` | Bounds on individual powers and the face veto. |
| `turbulent_flux_ratio` | Cell imbalance $h$ after limiting. Values near one mean strong damping. |
| `turbulent_flux_clipped` | The saved state needs clipping to make its directional inventories and total flux admissible. This snapshot flag misses clips between outputs and excludes the bound on emerging eddy lengths. |

The [energy budgets](cascade.md#read-the-budgets) use the actual transfers. `turbulent_limited` in `simulate` and `eddy_limited` in `Wind.transfers(state)` count eddy energy converted to heat by the hydro pressure bound. Clipping a signed flux is a separate operation. Checkpoints include all three or four signed moments. For cgs winds the array is `state.medium.J` and has zero columns when the option is disabled. The [dimensionless](../tests/test_flux_memory.py) and [cgs](../tests/test_radhydro_relaxation.py) restart tests check bitwise agreement at the same output times. Use the same code version and options to resume.

For an isolated transport step, use the [same grid and inventories](cascade.md#using-the-kernels-in-another-gas-solver) as in `cascade.step`.

```python
import jax.numpy as jnp
from rincewind import flux_memory

J = jnp.zeros((len(U), eddies.flux_width))  # Initialize just once.
U, KL, J, H, lost = flux_memory.step(eddies, grid, U, KL, J, dt)
```

`H[:, 0]` and `H[:, 1]` are the integrated transfers of heat and eddy energy. `lost` is the energy dissipated in each cell. These changes are already included in `U` and `KL`. When coupling to hydro, also [advect and limit](../rincewind/stirred.py) the signed state.

## Signals and shocks

- A weak planar pulse at $v=2\sigma$ gains the predicted variance to within 0.29% at 2,048 cells. Numerical spreading puts 0.031% of its integral outside the exact signal cone. At 128 cells the latter fraction is 4.06%.
- A weak pressure wave at Mach 1.05 with $P_k/P=0.8$ travels upstream at $0.0663c$ in the long-memory limit at 512 cells. The predicted speed is $0.0678c$. At Mach 2 the same mode travels downstream at $0.8844c$, compared with $0.8822c$ predicted.
- For a planar Mach 3 shock with $P_k/P=0.5$ upstream, disable decay and move the shock at $0,\pm c$ relative to the grid. Removing the veto shifts the simulated shock upstream by four to five cells out of 1,024 in 0.08 sound crossing times. With the veto the position error is below one cell. **Keep the shock veto.**

Repeat the [expanding bubble in a cooling inflow](cascade-tests.md#what-happens-at-a-shock) with `flux_memory=True` and 256 cells. Both sides of the reverse shock carry eddies. The absolute turbulent transfers of heat and eddy energy through both detected shock faces sum to zero over all accepted half-steps. Out of two time units, the forward shock was independently identified for 1.93 and the reverse shock for 1.25. Undetected intervals are excluded. Faces adjoining a cell that needed clipping accounted for 0.019% of the absolute heat transfer and 0.036% of the eddy transfer across all faces. Both energy budgets closed within $10^{-14}$ of the stellar input.

## Measure the upstream response

The [example](../examples/stellar_precursor.py) measures the effect of turning on wake power at fixed stellar driving and cloud injection. It prints the changes in the last cell upstream of cloud launch. Plotting requires `dbfplot`.

```sh
python -m examples.stellar_precursor --cells 1024 --figure stellar-relaxation
```

![Response of stellar dispersion and thermal temperature ahead of a cloud source to added power in cloud wakes](figures/stellar-relaxation.png)

The two-scale example has a cold source of $0.20\dot M_\star$ between $2R_\star$ and $2.25R_\star$. In each pair the control uses `Wake(fraction=0)`. The figure shows individual cells at $t=20R_\star/v_\star$ on a 1,024-cell mesh. Both transport laws leave the upstream **wake** inventory exactly zero. The difference arises in the heat and the stellar eddies.

The table gives percentage changes in dispersion and temperature relative to the control in the last upstream cell, which approaches the launch surface as the resolution increases. The escaping cold rates are in units of $\dot M_\star$, averaged over the last two crossing times. The diffusion reference in both tables comes from the [upstream wind study](cascade-tests.md#a-stirred-upstream-wind), repeated here at 1,024 cells.

| Transport | Cells | $\Delta\sigma/\sigma$ | $\Delta T/T$ | Cold rate | Control |
|---|---:|---:|---:|---:|---:|
| Diffusion | 1,024 | +1.73% | −0.240% | 0.17809 | 0.22574 |
| Diffusion | 2,048 | +1.89% | −0.265% | 0.17797 | 0.22550 |
| Relaxation | 256 | +0.281% | +0.0993% | 0.18282 | 0.23118 |
| Relaxation | 512 | +0.0999% | +0.0202% | 0.18447 | 0.23264 |
| Relaxation | 1,024 | +0.0347% | +0.0030% | 0.18517 | 0.23316 |
| Relaxation | 2,048 | +0.0111% | −0.00046% | 0.18548 | 0.23338 |

At 2,048 cells, relaxation suppresses the near-edge dispersion response by a factor of 170 while allowing 0.079% of the stellar power through the launch surface as heat and 0.0080% as eddy energy, both outward. The temperature response in the last upstream cell changes sign as it shrinks. **Some leakage remains.** At $r<1.75R_\star$ the peak dispersion error at 1,024 cells is 0.00011% with relaxation, larger than the 0.000036% from diffusion. Averaging the signed changes with weights $(1/4,1/2,1/4)$ before taking the peak reduces them to $5.4\times10^{-7}$% and $2.7\times10^{-5}$%, respectively. The residual with relaxation largely alternates in sign between cells.

### Strong stellar driving

Next repeat the [strong-stirring test](cascade-tests.md#a-stirred-upstream-wind) with a single length. Here the control omits the clouds entirely. Measure the **maximum absolute change in thermal pressure** at $r\le1.75R_\star$.

| Cells | Diffusion | Flux relaxation |
|---:|---:|---:|
| 256 | 0.072% | 0.0160% |
| 512 | 0.085% | 0.00759% |
| 1,024 | 0.095% | 0.00219% |
| 2,048 | 0.102% | 0.00056% |

This model change also weakens the turbulent transport of energy across the **stellar** source edge at $R_\star$. At 1,024 cells the combined heat and eddy power falls from 22.4% to 4.35% of the stellar input. The escaping cold rate rises from 0.1202 to 0.1399 in stellar mass-rate units. The eddy size approaches the local radius in this example. A smaller upstream precursor alone does not establish which cloud mass prediction is more accurate.

Across both sets of winds with relaxation, the total and turbulent energy residuals are below $5\times10^{-14}$ of the stellar input. No final cell needs flux clipping. At earlier output times the flagged cells contain less than $10^{-11}$ of the instantaneous eddy energy.
