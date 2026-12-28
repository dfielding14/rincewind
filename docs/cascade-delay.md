[Turbulent pressure](cascade.md) · [Finite-speed transport](flux-memory.md) · [Radiating clouds](radiating-clouds.md)

# Delay between stirring and heating

After driving stops, the largest eddies lose energy first. Smaller eddies can continue heating the gas at nearly their previous rate. The integral length can **decrease** even in a freely expanding flow.

Use `Medium(cascade_delay=True)` in the cgs wind to evolve three stages of energy transfer for each source of turbulence. The option changes the history of the turbulent pressure, dissipation and nominal diffusivity. Use `flux_memory=True` separately to give radial mixing a finite response time. **Cascade delay alone does not make diffusion causal.** Both transport options retain the shock and source-overlap checks.

## Try a short wind

```python
import numpy as np
from rincewind.cascade import Cascade
from rincewind.radhydro import Medium, Wind, hydrogen

R = 3.e20                        # stellar source radius [cm]
L = .1*R                         # target integral scale in driven equilibrium
law = Cascade(fraction=.1, length=1.5*L, decay=.0856,
              mixing=.1, flux_memory=True)
wind = Wind(np.linspace(0., 4*R, 33), R, hydrogen(),
            mass=1.e25, power=1.e41, mode="cie",
            medium=Medium(turbulence=law, cascade_delay=True))
state = wind.initial(.1, 1.e6)  # hydrogen density [cm^-3], temperature [K]
for age in (1.e12, 1.e13):      # seconds
    state = wind.advance(state, age)
    p = wind.profile(state)
    heating = p["cascade_rates"][..., 2].sum(axis=1)  # erg/g/s per shell
    rate = np.dot(heating, state.U[:, 0])             # erg/s
    print(age, rate/(law.fraction*1.e41))
```

The heating rate in the domain is initially negligible. It reaches about 12% of the power going into eddies at $10^{13}$ s on this grid. The rest of the eddy budget includes storage, pressure work and losses through the boundary.

A supplied initial `eddies=(v, L)` represents developed turbulence with equal energies in the three stages. Stellar and cloud sources add fresh energy to the first stage. For stars and wakes with different driving lengths, use `separate_wakes=True`. This also permits [directional wake pressure](wake-stress.md).

**Match the length convention when comparing models.** Under constant forcing at size $\ell$, the delayed model has stationary integral length $L=2\ell/3$. The instantaneous model with `growth=0` maintains $L=\ell$. At identical input power, size and decay coefficient the delayed equilibrium energy is $(2/3)^{2/3}=0.763$ times the instantaneous value. To hold the equilibrium energy and $L$ fixed, multiply the delayed model's `Cascade.length` and `Wake.length` by 1.5. The conversion of a cloud radius or a stellar source radius to either input length remains uncertain.

The example sets `decay` explicitly. The legacy default 1.25 gives almost 15 times the equilibrium dissipation rate at the same $k,L$. With `cascade_delay=False` the original solver is unchanged. This option is specific to `radhydro.Wind`.

## Energy transfer within one source

Let $k_j$ be specific energy, $v_j=\sqrt{2k_j}$, $k=\sum_j k_j$ and $f_j=k_j/k$. The model assigns the three stages lengths $S\ell_j$ with $\ell=(1.5,1,0.5)$. Write $B=\sum_j\ell_j f_j$ and $L=SB$. At fixed volume with input power $P$ per mass,

$$
A=3^{3/2}C_D/S,\qquad
F_1=A v_1^2 v_2,\quad F_2=A v_2^2 v_3,\quad F_3=A v_3^3 ,
$$
$$
(\dot k_1,\dot k_2,\dot k_3,\dot e)=(P-F_1,F_1-F_2,F_2-F_3,F_3).
$$

Only $F_3$ heats the gas. The other transfers conserve turbulent energy. The coupling to the receiving speed is motivated by [dyadic models of the energy cascade](https://cims.nyu.edu/~vicol/FGHV1.pdf#page=4). [Rubinstein & Bos (2009)](https://arxiv.org/pdf/1009.0127) studied the unsteady response of other models with several stages. Here the three sizes and equal stationary energies are a coarse representation of the spectrum. The tests below constrain the combined response. They give no direct measurement of the individual stage energies.

Under steady driving $F_j=P=C_D(2k)^{3/2}/L$. For a longitudinal integral length $L=(3\pi/4)\langle q^{-1}\rangle_E$, integrating the Kolmogorov spectrum $E(q)=C_K\epsilon^{2/3}q^{-5/3}$ above a sharp low-wavenumber cutoff gives $C_D=0.3\pi/(3C_K)^{3/2}$. Taking $C_K=1.65$ gives 0.08558. See [Bos & Rubinstein (2017), Eq. 18](https://arxiv.org/pdf/1610.04054#page=2) and the [forced-turbulence calibration](cascade.md#what-length-does-the-coefficient-describe). The sharp cutoff and $C_K$ are assumptions.

Switch off $P$ at equilibrium with `growth=0`. Initially $\dot k_2=\dot k_3=0$ and $d\ln L/d\ln k=1/2$. Both the first and second time derivatives of the heating rate vanish. In a step with new energy $\Delta k$ at length $\ell_{\rm in}$, the solver adds $\Delta k$ to stage 1 and $\ell_{\rm in}\Delta k$ to $kL$. This preserves $S$ only if $\ell_{\rm in}=1.5S$. A different input length can change the heating of pre-existing eddies immediately.

## Tests against homogeneous turbulence

![Energy, integral length and dissipation after switch-off in two numerical experiments](figures/cascade-switch.png)

Use only initial energy and length, with `decay=0.08558` and `growth=0`. Compare with ensemble means for developed, incompressible turbulence in a periodic cube. The table gives mean absolute fractional errors in percent at equally spaced positive times $T=t\sqrt{2k_0/3}/L_0$. The one-stage reference uses the same coefficient and keeps $L=L_0$.

| Ensemble | Time interval | One stage, $k,L,\epsilon$ | Three stages, $k,L,\epsilon$ |
| --- | --- | --- | --- |
| [Yoffe & McComb (2018), Figs. 6–7](https://arxiv.org/pdf/1805.01238v2#page=13) | $0<T\le3$ | 19.7, 13.9, 22.9 | 1.6, 3.0, 4.3 |
| [Yang, Pumir & Xu (2018), Figs. 1 and 5](https://doi.org/10.1088/1367-2630/aae72d) | $0<T\le13.31$ | 143.1, 26.5, 69.0 | 2.0, 5.1, 3.2 |

Yoffe & McComb informed model selection. Yang et al. test the same model over a much longer decay. At $T=0.5$, heating retains 98.4% of its initial value in the three-stage model, 80.7% with one stage and about 99% in both ensembles. **The model misses the timing of scale recovery.** In Yang et al. its minimum occurs at $T=9.76$ versus $3.29$ measured. Changing the coefficient to 0.08114 raises the independent energy error to 10.1%.

These are digitized means with correlated samples. The gray region spans the length inferred from the coefficient in Yang et al.'s Figure 5 and the length inset in Figure 1(d), extrapolated to zero time for normalization. The two differ by up to 4%. Their energy scatter among realizations is about 23% at the end. The points from Yang, Pumir & Xu are rescaled numerical measurements from *New Journal of Physics* **20**, 103035, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

### A test independent of the drag coefficient

Drive at $P=P_0[1+\alpha\cos(\omega t)]$. Use $X=\omega k_0/P_0$ and express the complex first harmonics $H_\epsilon,H_k$ in units of $\alpha P_0,\alpha k_0$. A negative phase means a lag. At fixed $S$ and small $\alpha$, the model gives

$$
H_\epsilon=\frac{40.5}{s^3+7.5s^2+27s+40.5},\qquad s=iX .
$$

![Measured periodic response and the region allowed by instantaneous scalar laws](figures/cascade-constraint.png)

Any instantaneous scalar law $\epsilon=f(k)$ gives $\langle\dot k f(k)\rangle=0$ over a cycle. Since $P=\dot k+\epsilon$, the variance of $P$ equals the sum of the variances of $\dot k$ and $\epsilon$. Retaining the first harmonic gives $X^2|H_k|^2+|H_\epsilon|^2\le1$. With $iX H_k=1-H_\epsilon$, the necessary condition becomes $|H_\epsilon-1/2|\le1/2$. It holds even at full modulation. An independently evolving length can also violate this scalar constraint.

The points are digitized from [Yang et al., preprint Figs. 1–4](https://arxiv.org/pdf/1604.02941). The [published article](https://doi.org/10.1088/1873-7005/ab1e66) omits the phase figure. At Taylor Reynolds number $R_\lambda=105$ the nine lowest frequencies give a mean distance of **0.193** from the allowed disk. This bounds the mean complex prediction error from below for every scalar law relative to these measurements. The actual one-stage error is 0.282. The three-stage error is **0.042** with full modulation. Four higher frequencies with negligible heating response determine the time conversion from energy balance. Varying it by 5% gives three-stage errors of 0.039–0.071.

The linear response at $R_\lambda=105$ informed model selection. At $R_\lambda=32$ the joint amplitudes still fall outside the allowed region, but one stage better predicts dissipation amplitude alone. The model also misses the phase reversal at the highest frequencies. Direct viscous damping of the driven modes is absent. These comparisons support additional dynamics without uniquely selecting three stages.

### Independent test of heating amplitude and phase

![Independent periodic forcing experiments at two Reynolds numbers, with predictions for four transfer models](figures/cascade-periodic.png)

[Bentkamp & Wilczek (2025)](https://doi.org/10.1017/jfm.2024.700) released energy and enstrophy histories for two more ensembles with $\alpha=0.95$. We read the qualitative trends and specified the model, controls and scores before extracting the time series. Use each steady simulation's $k_0/P_0$ to convert frequency and keep all complete cycles after eight initial integral times. The figure compares the first harmonic of dissipation, obtained from twice the viscosity times the enstrophy, with the nonlinear periodic solutions. The table gives the mean absolute error of the **complex** heating response in units of the input amplitude. The two-stage model uses adjacent receiving speeds. The donor control takes $F_j\propto v_j^3$.

| $R_\lambda$ | Frequencies | One stage | Two stages | Three, donor | Three, coupled | Lower bound for $\epsilon=f(k)$ |
| --- | --- | --- | --- | --- | --- | --- |
| 103 | 13 | 0.246 | 0.099 | 0.105 | **0.046** | 0.167 |
| 227 | 6 | 0.413 | 0.178 | 0.159 | **0.044** | 0.321 |

There is no fitted time conversion. Predicting $k_0$ from the measured steady length and $C_D=0.08558$ gives errors of 0.044 and 0.066. Gray segments span results from the two halves of each record and have no assigned confidence level. The higher-Reynolds-number records contain only 4–11 usable cycles, with a mean complex difference of 0.053 between halves.

**Intermediate frequencies distinguish the models.** Slow driving gives the same limiting delay for all four. At the highest frequencies the phase disagreement is large and the response amplitude tiny. Restricting the $R_\lambda=103$ comparison to $X\le8.6$ gives a three-stage error of 0.069 and scalar lower bound of 0.268. The figure shows new calculations from the numerical supplements to *Journal of Fluid Mechanics* **1004**, A12 ([article license](https://creativecommons.org/licenses/by/4.0/)).

## Growth in extended flows

Under unforced decay from a nonzero first stage, the fractions approach $f_*=(r^4,r^3,r)$ with $r=(\sqrt5-1)/2$. The dissipation then approaches $C_{D,*}(2k)^{3/2}/L$, with $C_{D,*}=C_D(3r)^{3/2}(\ell\cdot f_*)\simeq1.93C_D$.

To allow the eddies to grow during decay, set `growth` to $C_L>0$. In addition to the adiabatic response, evolve

$$
\dot S=\frac{C_L\sqrt{2k}}{B}
  \operatorname{clip}\left(\frac{f_3-1/3}{r-1/3},0,1\right)^2 .
$$

The added growth vanishes at steady driving. It gives $\dot L=C_L\sqrt{2k}$ at $f_*$. Choosing $C_L=2C_{D,*}/m$ then holds $kL^m$ constant and gives $k\propto t^{-2m/(m+2)}$ asymptotically. For $C_D=0.08558$, $m=3$ gives $C_L=0.110$. Use $C_L=0$ for a fixed underlying scale in a confined flow. With growth enabled there is no geometric cap.

The squared response was chosen using two Gaussian ensembles from [Yoffe & McComb](https://arxiv.org/pdf/1805.01238v2#page=9) with initial $R_\lambda=359,143$. Starting from pure stage 1, the wind closure with $C_L=0.110$ gives **43–206% late energy errors** across these and four lower Reynolds numbers. A separate experiment added a projected viscous loss and broadening from a mixture of Gaussian spectra. The four withheld cases then gave 14–34% energy errors. The plotted energy and dissipation histories also disagree by 5–21% of the remaining energy at $T=50$. The wind model omits this viscous correction. Growth and the initial partition should be varied in sensitivity studies.

## How does expansion change the delay?

Follow an adiabatic parcel outside the sources with isotropic pressure and no radial mixing. For density ratio $a=\rho/\rho_0$, define

$$
\tilde k_j=k_j a^{-2/3},\qquad
\tilde S=S a^{1/3},\qquad
\tau=\int_0^t a^{2/3}\,dt' .
$$

The tilded variables evolve in $\tau$ by the same equations as homogeneous decay, including growth. The turbulent pressure fraction is proportional to $\sum_j \tilde k_j$. In a steady tube with area growing as $r^p$ and nonzero terminal speed, $\tau$ remains finite out to infinity if and only if $p>3/2$. With a positive loss coefficient, a spherical wind can retain a nonzero asymptotic turbulent pressure fraction. Its $k$ goes to zero as $r^{-4/3}$, but the nominal diffusivity approaches a constant because $L$ grows as $r^{2/3}$. In an asymptotically cylindrical wind the turbulent pressure fraction tends to zero. In either geometry, evaluate the clock along the actual flow before using a homogeneous heating history. Continued driving, radiative losses, shocks and directional pressure violate the assumptions.

![Turbulent pressure fraction and integrated heating in a sphere and a slowly expanding tube](figures/cascade-expansion.png)

In a [uniform adiabatic stellar wind](cascade-tests.md#central-pressure-and-the-wind-at-large-radius), take source radius $R$, sonic speed $v_*=\sqrt{\dot E/(2\dot M)}$, `fraction=0.872`, `decay=0.0856` and zero growth. Use driving lengths $0.5R$ and $0.75R$ for one and three stages. Both have the same density, bulk velocity and total pressure at fixed geometry. The solid and dashed lines solve the steady equations. Circles show the time-dependent wind on a mesh with 64 cells inside the source, starting from purely thermal pressure. Shading marks the source. The lower panels have different vertical scales.

| Geometry | $\tau(\infty) v_*/R$ from the sonic point | Heat / stellar power, one and three stages | Far-field $P_k/P$, one and three stages |
| --- | --- | --- | --- |
| Sphere | 1.08 | 11.6%, 0.7% | 55.4%, 77.4% |
| `Flared(R, 20*R)` | 28.97 | 33.9%, 29.5% | 2.9%, 0.6% |

Integrate the heating rate over the whole wind. With delayed heating, the eddies do more work on the flow. In the slowly expanding tube the two pressure fractions eventually cross. The change in local temperature and line width can therefore reverse with distance. Both tubes ultimately expand as $r^2$. The driving size approaches the size of the source and the central turbulent Mach number with delay is 3.3. This is a sensitivity test well outside the incompressible calibration.

In the delayed sphere, the mean absolute fractional error in thermal energy over $1.1<r/R<7$ falls from 54% to 22%, 9.25%, 3.99%, 1.77% and 0.80% at 8, 16, 32, 64, 128 and 256 cells per $R$. In the slowly expanding tube the error falls from 3.75% to 0.08%. All twelve runs close the total and turbulent energy budgets within $8\times10^{-15}$ of injected energy. **Conservation alone says little about temperature accuracy.**

## What can propagate upstream?

With flux memory, the new stage fractions move at the same speed as the population fractions, $v+j_k/k$ in smooth gas. Transfer between stages is local. Neither change increases the [maximum signal speed](flux-memory.md#coupling-to-pressure) of the smooth isotropic equations. If the flow speed relative to the source exceeds 1.28 times the total sound speed, every small disturbance travels downstream. Finite resolution, shocks and active bounds still require checks.

As eddies thermalize, the model transfers the same proportion of their energy flux into heat flux and rescales both by the remaining fraction of the rms speed. This damps the combined flux $j_e+j_k$ at the rate $\epsilon/(2k)$. For one population, the instantaneous fractional loss relative to the one-stage law at the same $k,L$ is $(3f_3)^{3/2}B$. Newly deposited stage-1 energy can provide pressure and carry a flux before it begins to heat the gas. Delay can therefore **increase** the transport for some histories.

## Transport and numerical checks

The wind still stores $K=Mk$ and $KL$. The three fractions add two independent numbers per population and no energy. Heat is already included in the conserved total energy. Stage fractions are passive during compression, pressure limiting and condensation. New wake power survives condensation in the same proportion used in the [wake stress update](wake-stress.md). When cloud exchange switches temperature several times within a step, that proportion is an approximation.

With isotropic pressure, advect stage fractions with each population’s share of the pressure invariant. With directional stresses, use the energy fluxes before reversible work. All stages of a wake share its axial fraction. During radial eddy-energy transport, upwind the fractions with their own population’s energy flux. Implicit diffusion uses end-of-step donor fractions so a flux can pass through a cell with a small initial inventory. There is no separate diffusion of stage composition. The stage labels use first-order spatial advection. Nominal diffusivity remains $C_{\rm mix}\sqrt{2k}L$ with the combined mean length. [Entropy mixing](entropy-mixing.md) instead leaves the fractions fixed during pressure work and uses the axial variance and its mean length. Cloud-scale velocity extrapolation still uses each source's mean length. A late heating response does not by itself constrain the radial heat flux or cloud entrainment.

The energy equations permit a waiting time for an exactly empty receiver because the rate contains $\sqrt{k_j}$. The [local update](../rincewind/bands.py) chooses the unique smooth velocity solution for an adjacent pair,
$\dot v_i=-A v_i v_{i+1}$ and $\dot v_{i+1}=A v_i^2$.
Its hyperbolic-tangent solution conserves pair energy and populates an empty receiver immediately. For an isolated stage-1 impulse, initially $k_2\propto t^2$, $k_3\propto t^6$ and $\epsilon\propto t^9$. Fresh onset is much less well tested than switch-off.

The solver splits the pair exchanges, terminal heating and optional growth symmetrically. Local substeps limit $A\sqrt{2k}\,\Delta t$ to 0.2. Two cascade half-steps bracket the gas step and its sources. Shorten the gas step to resolve changes in forcing and cloud exchange. Local substeps resolve free evolution only.

In a uniform, static, nonradiating hydrogen wind with $X=2.85$ and $\alpha=1$, the complex heating error relative to the periodic solution is 0.00449, 0.00112 and 0.00028 at 32, 64 and 128 gas steps per cycle. The [kernel tests](../tests/test_bands.py) also check against exact growing decay at $f_*$. The [wind tests](../tests/test_radhydro_bands.py) cover source deposition, isolated populations under strong diffusion, photons, moving cells, directional stresses and exact restart.

In `Wind.profile`, `k_stages`, `length_stages` and `cascade_rates` have axes **shell, source, stage**. Units are erg/g, cm and erg/g/s. With separate wakes the sources are stellar and wake, in that order. The checkpoint includes `state.medium.stages`. Resume with the same code version and options. Use `Wind.residuals` to audit total and turbulent energy as usual.
