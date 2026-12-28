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

## Does a narrower line mean the eddies heated the gas?

![Kinetic energy, recoverable compression and iron line widths after two impulses](figures/cascade-iron.png)

**Compression can temporarily store most of the missing kinetic energy.** In two adiabatic periodic cubes with $128^3$ cells we gave uniform gas the same rms speed $U_0=1.4c_{s,0}$ and spectrum. Fourier velocities were either transverse or longitudinal to their wavevectors. At 0.151 crossings (dotted line), 42.05% of the longitudinal impulse remained in motion, 57.11% was recoverable by adiabatic pressure equilibration and only 0.84% had raised the minimum internal energy. The kinetic share fell to 30.5% at $0.25$ crossings and rebounded to 42.4% at $0.5$. **The three stages cannot represent this reversal.**

For a closed box at fixed volume, let $P_*=\langle P^{1/\gamma}\rangle_V^\gamma$. Smooth adiabatic motions conserve $P_*$. The available internal energy per volume is $B=(\langle P\rangle_V-P_*)/(\gamma-1)$. The increase $H=(P_*-P_{*,0})/(\gamma-1)$ includes numerical dissipation. We used [Athena++](https://arxiv.org/abs/2005.06651) with HLLC, second-order integration and $\gamma=5/3$. Sixteen mode pairs of equal energy span wavenumbers 1–2 in units of the fundamental. One crossing takes $\lambda/U_0$ for mean wavelength $\lambda$. The axis expands early times.

In the lower panels, the initial thermal plus turbulent pressure corresponds to 4.22 keV per particle with $\mu=0.61$. We use the four main Fe XXV lines, [AtomDB 3.1.3](https://www.atomdb.org/download.php) and the wind's collisional equilibrium charge fractions. The curves give one-axis rms velocities **relative to the gas center of mass**, averaged in quadrature over directions. At the dotted line, mass, emission measure and equilibrium Fe XXV photon weights give 381, 299 and 258 km/s. The [estimate from measured density, pressure and velocity moments](line-moments.md) gives 251 km/s. The shaded range, 238–282 km/s there, spans viewing directions **after removing each line centroid**. Thermal and instrumental broadening are omitted.

| Initial motion | Minimum width ratio, $64^3$ / $128^3$ | Rms displacement after two crossings, $64^3$ / $128^3$ |
| --- | --- | --- |
| Transverse | 0.956 / 0.957 | $1.037\lambda$ / $1.045\lambda$ |
| Longitudinal | 0.783 / 0.784 | $0.417\lambda$ / $0.427\lambda$ |

The table compares velocity dispersions weighted by emission measure ($\rho^2$) and by mass ($\rho$). Subtract each centroid and average the projected full-box **variance** over viewing directions before taking its square root. The longitudinal minimum occurs at 0.151 crossings. Displacements follow gas tracers. Both grids share one realization. For any sight line, if $C=\langle\rho^2\rangle_V/\langle\rho\rangle_V^2$, the two centroids differ by at most $\sqrt{C-1}\,\sigma_{\rm EM}$. This follows by applying Cauchy–Schwarz to the change of weight. For a particular iron line, include the temperature and ion dependence of emissivity, thermal broadening and ordered motion within the aperture.

## Estimate mixing inside a steadily stirred stellar source

A parcel can reverse many times during its residence in the source. To estimate the transport of a **passive** concentration, suppose fresh gas enters uniformly at rest, inherits a sustained spatial gradient and leaves at rate $1/t_*$ per unit mass. Take $t_*$ to be gas mass divided by stellar mass input rate. For homogeneous, stationary, isotropic fluctuations $\boldsymbol v'$, the mass-weighted flux down the gradient is $-D\nabla b$ with

$$
D=\frac13\int_0^\infty e^{-a/t_*}
\langle\boldsymbol v'(0)\cdot\boldsymbol v'(a)\rangle_m\,da .
$$

Follow the same parcels for lag $a$ and weight by mass at the start. Equivalently, the material currently in the source has mean squared displacement $6Dt_*$ since birth, relative to the bulk flow. These relations assume spatially uniform removal and ignore boundaries.

```python
from rincewind.source_mixing import stationary_diffusivity

pc, Myr = 3.08568e18, 3.15576e13
sigma = 500e5  # one-axis mass-weighted dispersion [cm/s]
D = stationary_diffusivity(1.5*sigma**2, longitudinal=[0, 1/3, 1],
                           wavelength=400*pc, sound_speed=700e5,
                           residence_time=.1322*Myr)
print(D / 1e27)  # about [4.21, 3.51, 1.94] in units of 10^27 cm²/s
```

The example gives rms displacements of 105, 96 and 71 pc. Use the **mean stirring wavelength** and the thermal adiabatic sound speed. The longitudinal fraction $f$ measures the kinetic energy in Fourier components of $\sqrt{\rho}\boldsymbol v'$ parallel to their wavevectors. It can differ from the longitudinal fraction of the stirring power. The radial wind gives no measurement of $f$. Even an isotropic field with axial fraction $1/3$ can have any $f$. Try both endpoints to bracket the model. Its response decreases with $f$ and satisfies $0\le D\le3\sigma^2 t_*/7$.

The [estimate](../rincewind/source_mixing.py) assumes independent stirring impulses and uniform isotropic expansion. In units of $1/t_*$ the velocity and pressure damp at rates $\beta=4/3$ and $\gamma=5/3$. Approximate sound by a damped oscillator at frequency $\omega=(2\pi t_*/\lambda)\sqrt{c_s^2+\gamma\sigma^2}$. Approximate the deflection of eddies by pressure using a second oscillator with frequency $\Omega=(2\pi t_*/\lambda)\sqrt{(1-f)k/3}$. For smooth incompressible Euler flow with isotropic Gaussian velocities at one wavenumber, the initial curvature of the normalized parcel velocity correlation is $-\Omega^2$ in these time units. Extending that curvature to a damped oscillator in compressible gas is a model choice.

In the evolution of the transverse velocity correlation, use a pressure memory kernel proportional to $e^{-\nu t/t_*}$. Set the survival-weighted integral of this exponential equal to that of the squared normalized transverse velocity correlation. The actual pressure acceleration along a parcel can have correlations of either sign. The kernel assumption gives

$$
(\nu-2\beta)(1+\beta+\nu)(1+2\nu)=2\Omega^2(1+\nu+2\beta).
$$

The code finds the root in $[2\beta,2\beta+\Omega]$. The transverse and longitudinal contributions to $D/(\sigma^2t_*)$ are

$$
\frac{1-f}{1+\beta+\Omega^2/(1+\nu)}
\quad\text{and}\quad
 f\,\frac{1+\gamma/\big[1+\omega^2/(\gamma(\beta+\gamma))\big]}
 {(1+\beta)(1+\gamma)+\omega^2}.
$$

Rapid sound oscillations suppress the second contribution. The [tests](../tests/test_source_mixing.py) solve both covariance problems independently.

We selected the approximation using five $64^3$ stirred boxes. Given the measured gas energy and its longitudinal share, it came within 5% of the velocity-correlation integral through $4t_*$ in four further boxes with 283–400 pc driving. At 100 pc it overestimated all six additional boxes by 6–14%. In one longitudinally stirred box $f=0.877$ and the measured $D$ was $0.22\times10^{27}$ cm²/s. The estimate gives $0.24\times10^{27}$ with the measured $f$, but only $0.05\times10^{27}$ if all motion is assumed longitudinal.

In four repeats at $128^3$ with 400 pc driving, the measured $D$ changed by less than 1.5% and the model errors stayed below 6%. These tests share one forcing seed. The driving supplied fixed kinetic power every $0.025t_*$, choosing each impulse orthogonal to the box velocity field. Changing the way power is held fixed can alter the velocity correlation even at the same $k$. In one transverse comparison, keeping the random direction and adjusting the impulse amplitude reduced measured $D$ by 21% while $k$ changed by 0.5%.

The model already includes replacement and acoustic reversals. **Use it offline.** Setting `Cascade.mixing` from this $D$ can count losses twice. A scalar response alone determines neither the heat flux nor the speed of a sharp front.

## What can propagate upstream?

With flux memory, the new stage fractions move at the same speed as the population fractions, $v+j_k/k$ in smooth gas. Transfer between stages is local. Neither change increases the [maximum signal speed](flux-memory.md#coupling-to-pressure) of the smooth isotropic equations. If the flow speed relative to the source exceeds 1.28 times the total sound speed, every small disturbance travels downstream. Finite resolution, shocks and active bounds still require checks.

As eddies thermalize, the model transfers the same proportion of their energy flux into heat flux and rescales both by the remaining fraction of the rms speed. This damps the combined flux $j_e+j_k$ at the rate $\epsilon/(2k)$. For one population, the instantaneous fractional loss relative to the one-stage law at the same $k,L$ is $(3f_3)^{3/2}B$. Newly deposited stage-1 energy can provide pressure and carry a flux before it begins to heat the gas. Delay can therefore **increase** the transport for some histories.

### Check the current of material

Let $u$ be the bulk speed, $\sigma$ the axial rms fluctuation, $b$ the mass fraction carrying a passive label and $R$ its net **inward** mass current. For total gas mass $N$ per unit length of tube,

$$
|ub+R/N|\le\sigma\sqrt{b(1-b)} .
$$

The left side is the magnitude of the mass-weighted velocity–label covariance. A label between zero and one has variance at most $b(1-b)$. This test works in a changing tube with directional stresses. If $R\ge0$ and $u>0$, then $b\le\sigma^2/(u^2+\sigma^2)$. A quiet outward flow cannot carry marked **material** inward. Pressure waves obey a different speed limit.

![Upstream thickness and contact concentration from 3D parcel paths compared with diffusion and two or four propagation speeds](figures/source-contact.png)

For the figure, label only the gas supplied downstream of a plane. Impose a uniform drift on the recorded trajectories in two $64^3$ stirred boxes and average over its direction. The stirring takes 98% of the input power, $\lambda=283$ pc and $t_*=0.193$ Myr. The dots include ages through $4t_*$. Gray bands span the variation among five overlapping launches through $2t_*$, with the same pooled contribution from older gas. The comparison uses each box's measured $\sigma$ and $D$. This analysis imposes the plane and drift on homogeneous periodic gas.

At $u=\sigma$, the equivalent thickness $W=\int_{-\infty}^0 b(x)\,dx$ of marked gas upstream is 2.09 pc with transverse stirring and 0.62 pc with longitudinal stirring. Diffusion gives 4.37 and 1.26 pc. Carriers moving at $\pm\sigma$ give zero. Four speeds ($\pm0.742\sigma$, $\pm2.334\sigma$) matching Gaussian velocity moments give 2.06 and 0.60 pc, yet underestimate the concentration at the plane by 41% and 32%. At $2\sigma$ the four-speed thickness is about twice the measured value and diffusion gives about 15 times the measured value. Repeating the transverse trial at $128^3$ gives $W=2.10$ and $0.060$ pc at $u=\sigma$ and $2\sigma$ respectively. Diffusion gives 4.41 and 0.947 pc.

The lower curves jump because parcels retaining their launch speed until replacement stop crossing at that speed. Their travel distances shrink continuously to zero. Rare fast trajectories matter. The four-speed comparison uses positive exchange between adjacent velocities and is offline. These results concern a stationary passive label. They do not measure the return of cold clouds or heat.

For this stationary plane, $R/N=W/t_*$. At the plane, diffusion uses a fraction $\sqrt{D/(\sigma^2t_*)}$ of the allowed covariance, 0.53 and 0.38 in the two boxes. A stronger check sorts the gas by inward velocity relative to the mean. Assign the label to the fastest fraction $b$. Their total fluctuating current divided by $N$ is the largest possible $ub+R/N$. Using the measured distribution of speeds and averaging over plane directions, diffusion exceeds this maximum at drifts above about $1.76\sigma$ and $2.25\sigma$. Passing either check is **necessary but insufficient**.

A second experiment used a prescribed stellar wind in a tube of varying cross section with 52% of stellar power going into turbulent motion. Label hot gas at a rate per unmarked mass of $u/(67\,\mathrm{pc})$ from 200 to 267 pc. With $C_{\rm mix}=0.2$, nominal diffusion required 1.12 times the maximum covariance near 208 pc. This test held the turbulent velocities fixed and imposed steady mass balance.

## Transport and numerical checks

The wind still stores $K=Mk$ and $KL$. The three fractions add two independent numbers per population and no energy. Heat is already included in the conserved total energy. Stage fractions are passive during compression, pressure limiting and condensation. New wake power survives condensation in the same proportion used in the [wake stress update](wake-stress.md). When cloud exchange switches temperature several times within a step, that proportion is an approximation.

With isotropic pressure, advect stage fractions with each population’s share of the pressure invariant. With directional stresses, use the energy fluxes before reversible work. All stages of a wake share its axial fraction. During radial eddy-energy transport, upwind the fractions with their own population’s energy flux. Implicit diffusion uses end-of-step donor fractions so a flux can pass through a cell with a small initial inventory. There is no separate diffusion of stage composition. The stage labels use first-order spatial advection. Nominal diffusivity remains $C_{\rm mix}\sqrt{2k}L$ with the combined mean length. [Entropy mixing](entropy-mixing.md) instead leaves the fractions fixed during pressure work and uses the axial variance and its mean length. Cloud-scale velocity extrapolation still uses each source's mean length. A late heating response does not by itself constrain the radial heat flux or cloud entrainment.

The energy equations permit a waiting time for an exactly empty receiver because the rate contains $\sqrt{k_j}$. The [local update](../rincewind/bands.py) chooses the unique smooth velocity solution for an adjacent pair,
$\dot v_i=-A v_i v_{i+1}$ and $\dot v_{i+1}=A v_i^2$.
Its hyperbolic-tangent solution conserves pair energy and populates an empty receiver immediately. For an isolated stage-1 impulse, initially $k_2\propto t^2$, $k_3\propto t^6$ and $\epsilon\propto t^9$. Fresh onset is much less well tested than switch-off.

The solver splits the pair exchanges, terminal heating and optional growth symmetrically. Local substeps limit $A\sqrt{2k}\,\Delta t$ to 0.2. Two cascade half-steps bracket the gas step and its sources. Shorten the gas step to resolve changes in forcing and cloud exchange. Local substeps resolve free evolution only.

In a uniform, static, nonradiating hydrogen wind with $X=2.85$ and $\alpha=1$, the complex heating error relative to the periodic solution is 0.00449, 0.00112 and 0.00028 at 32, 64 and 128 gas steps per cycle. The [kernel tests](../tests/test_bands.py) also check against exact growing decay at $f_*$. The [wind tests](../tests/test_radhydro_bands.py) cover source deposition, isolated populations under strong diffusion, photons, moving cells, directional stresses and exact restart.

In `Wind.profile`, `k_stages`, `length_stages` and `cascade_rates` have axes **shell, source, stage**. Units are erg/g, cm and erg/g/s. With separate wakes the sources are stellar and wake, in that order. The checkpoint includes `state.medium.stages`. Resume with the same code version and options. Use `Wind.residuals` to audit total and turbulent energy as usual.
