# Can a slower phase carry the absorbers in J1416+1223?

Small clouds can intercept a great deal of starlight. Expose them to a fast wind and they also intercept a great deal of momentum. We test a cooler envelope of gas around a group of clouds. It contributes inertia, exchanges matter with both neighbors and radiates. How much does each of those jobs cost?

**At 100,000 K a dilute, thermally supported envelope is too expensive.** In an example at 316,000 K we can match the Hα and ultraviolet wings by greatly reducing the stress and mixing at the outer surface. The fit requires a large column of slow, dense gas and a force holding the cloudlets to the envelope. Ordinary drag and the assumed mass transfer cannot provide that force together.

## Start with a calculation that needs no wind solution

In an installed checkout, prepare the same [cooling table](README.md) as the earlier CLASSY examples.

~~~sh
python study/classy/references/cooling.py
python -m study.classy.balmer_bound
python -m study.classy.envelope_bound
~~~

The [VLT slit](BALMER.md) contains enough Hα outside the narrow core to set a lower limit on the intrinsic wind luminosity. The code allows any mixture of centered Gaussian cores with dispersions up to 72 km/s, and spherical wind emission with symmetric, unimodal broadening. The nominal floor is $4.46\times10^{41}$ erg/s. Lower the measured spectral contrast by twice its assumed error, sharpen the seeing to 0.83″, increase the flux calibration factor to 1.2 and lower the distance by 10%. The floor becomes $2.29\times10^{41}$ erg/s. These changes illustrate sensitivity to the inputs.

Let $\psi$ be the cold fraction of the **volume inside a group**. The total warm volume is at least $(1/\psi-1)$ times the cold volume. At pressure $p$ each phase has $n_e n_p\le [p/(2k_B T)]^2$. In warm gas take the total particle density to be at most $2.3 n_H$. Grant both phases the Hα coefficient $\gamma=3.56\times10^{-25}$ erg cm³/s for case B recombination at $T_c=10^4$ K. At common pressure,

$$
\frac{L_{\rm cool,w}}{L_{\rm H\alpha}}
\ge
\frac{4\,\Lambda_{w,\min}}{2.3^2\gamma\,[1+\psi(T_w/T_c)^2/(1-\psi)]}.
$$

Here $n_H^2\Lambda_w$ is the net thermal loss per unit warm volume. The bound also holds if the warm rms pressure is at least as high as the cold rms pressure in each group. The code uses a lower envelope of the Wiersma table for $n_H\ge0.01$ cm⁻³. Below that density it grants zero loss and subtracts the maximum equivalent Hα luminosity from a sphere of radius 2.7 kpc. We assume no energy imported from a net-heated region.

| Largest $\psi$ | Minimum abundance in solar units | Minimum cooling / launch power | Relaxed |
|---:|---:|---:|---:|
| 0.02 | 0.692 | 7.59 | 3.90 |
| 0.02 | 0.288 | 4.16 | 2.14 |
| 0.10 | 0.692 | 1.90 | 0.97 |
| 0.10 | 0.288 | 1.04 | 0.53 |

This table uses $T_w=10^5$ K and $4.3\times10^{41}\times37.15=1.60\times10^{43}$ erg/s of injected mechanical power. [Berg et al.](https://doi.org/10.3847/1538-4365/ac6c03) and [James et al.](https://doi.org/10.3847/1538-4357/ae5056) give different nebular oxygen abundance estimates. Neither measures the wind abundance. In a strong local radiation field the net losses and Hα coefficient can also change. A different origin of the wings, warmer gas at lower pressure, strong cold clumping or external heating can weaken the limit.

## Try a hotter envelope

~~~sh
python -m study.classy.fit_envelope
python -m study.classy.test_envelope
~~~

[The example](fit_envelope.py) solves for both the hot wind and the moving groups. At launch the group radius is 0.040 pc. Each group contains 10,000 cloudlets of radius 180 au. The effective fraction of the group area interacting with the hot flow is just 1.94%. The mixing strength on that area is also reduced. These choices allow the groups to cover the stars without picking up too much momentum.

| Measurement | Example | Data |
|---|---:|---:|
| Hα, both sides at 150–300 km/s, in $10^{-16}$ erg cm⁻² s⁻¹ | 31.85 | 32.64 |
| Si II 1193 Å wing, relative flux | 0.495 | 0.432 |
| Si II 1526 Å wing, relative flux | 0.803 | 0.791 |
| Si II* 1265 Å wing, relative flux | 0.741 | 0.840 |
| Si II* 1309 Å wing, withheld | 0.971 | 0.916 |
| Cold hydrogen peak and blue half-width, km/s | 163, 237 | 382, 111 |
| Blue hydrogen and excited silicon, $\log_{10}$ columns in cm⁻² | 20.82, 13.80 | 20.07, 12.92 |

The first row includes the fitted narrow line. See the [optical aperture and uncertainties](BALMER.md) and the [stellar image, velocity windows and line blends](NESTED.md). We fit ten folded Hα bins and 24 COS bins, including five from excited silicon. The ground and excited windows share continuum errors. The joint fit withholds five bins near 1309 Å. The last two rows compare projected columns with reconstructions that reuse COS photons. **Keep their likelihood separate.** The reconstructed hydrogen describes a spectroscopically separated outflow and depends on ionization and covering corrections. The model includes all illuminated cloudlets.

~~~python
from study.classy.fit_envelope import EXAMPLE, JointFit
from study.classy.envelope import POWER, budgets
from study.classy.envelope_h import Hydrogen

m = JointFit()
p = m.wind.solve(**m.launch(EXAMPLE), faces=True)
for values in budgets(p):
    print(max(abs(values / values[0] - 1)))
print(p["warm_rad"][-1] / POWER)
cold, warm, args, h = m.inputs(EXAMPLE)
print(Hydrogen(m.uv).summaries(*args, diameter_NH=h))
~~~

The hot speed falls from 2314 to 1217 km/s while the groups accelerate from 104 to 720 km/s. The hot, warm and cold mass flows start at 4.03, 3.19 and 11.22 solar masses/yr and end at 6.74, 2.59 and 9.10. The wind supplies about 28% of its power to net warm radiation and 31% to net cold radiation. The second fraction depends on the assumed stellar heating. Even using every available unit of local drag heat leaves a deficit equivalent to 23% of launch power. In this model the hot gas supplies that energy through the interface.

## Fit the data

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m study.classy.fit_envelope --sample --seed 842
~~~

The short run teaches the sampling procedure. For longer, independently initialized fits use the following loop. Allow an hour or more on one CPU. Keep the repeated states in the chains and compare the pilots' estimates of the log integrated likelihood. These integrals include the physical cuts and depend on the prior bounds.

~~~python
import numpy as np
from study.classy.chains import run, diagnostics
from study.classy.fit_envelope import JointFit

model = JointFit(max_steps=40000)
chains = []
for seed in (15831, 34439):
    out = run(model.batch, model.bounds, seed, nstep=24576, nchains=2,
              ntrain=4096, rounds=28, components=28, burn=512)
    chains.append(out["chain"])
    print(out["acceptance"], out["log_box"], out["se_log_box"])
print(diagnostics(np.concatenate(chains)))
~~~

For the default model the largest split $\widehat R$ was 1.0008, including log likelihood. The smallest bulk and tail effective sample sizes were 5,977 and 2,498. To predict the 1193 Å flux, continue with

~~~python
states = np.concatenate(chains).reshape(-1, len(model.names))
idx = np.random.default_rng(61729).choice(len(states), 2048, replace=False)
samples = states[idx]
window = model.uv.line == 1193
flux = [model.predict(x)[1][window].mean() for x in samples]
print(np.quantile(flux, [.05, .5, .95]))
~~~

We find **0.408, 0.523 and 0.671** for the model flux at these percentiles. The posterior median exposure is 0.0051. Weight each sample by its exposure to give a prior uniform in exposure and the median moves to 0.062. The inferred group size also shifts. The 1193 Å line helps select these winds. When we refit the fully exposed model excluding that line, the predicted mean relative flux is **0.935 ± 0.128** including measurement uncertainty, far above the measured 0.432. This comparison depends on the assumed velocities, line profiles and continuum.

Repeat with `JointFit(full=True)` to expose the entire envelope and refit the wind. Set `area=1/3` for stronger mass exchange. Set `cold_rate=0` for exact radiative balance in the cold gas. The fit defaults are $\psi=0.10$, $T_w=10^{5.5}$ K, mixing coefficient $a=0.03$, drag coefficient 0.5, and net cold losses six times the intrinsic cold Hα luminosity. That last choice approximates fixed-temperature gas at the higher nebular abundance illuminated by young stars. It assumes photoionization supplies all H ionizations and part of the thermal power. Independently calculated net losses can be passed to `Envelope.solve(net_cooling=...)`.

The prior is uniform in each listed coordinate, subject to the physical and numerical cuts below.

| Coordinate | Range |
|---|---|
| $\log_{10}$ hot and cold mass flows divided by the star formation rate | −1.5 to 0.4 each |
| Group launch speed $u_0$ | 48 to 440 km/s |
| Initial LOS dispersion divided by $u_0$ | 0.02 to 0.72 |
| $\log_{10}[R_{g,0}/(z\,{\rm pc})]$ | −1 to $\log_{10}27$ |
| $\log_{10}$ exposure $z$ | −4 to 0, or fixed at 0 for full exposure |
| $\log_{10}$ fraction of elemental silicon in gas-phase Si II | −3 to 0 |

By default the Si fraction is constant. It folds ionization and depletion into one parameter. Warm gas contains no Si II in this test. Changing the group radius or exposure changes the predicted dynamics, encounter count and spectral saturation. Compare predictions at `shells=240, dv=2, sub=3, max_steps=40000`. Narrow lines in a rapidly accelerating stream need velocity integration through each shell segment. For large columns test natural damping with [the independent profile calculator](NESTED.md).

## What moves and what is prescribed?

This is a steady, spherical experiment. It runs separately from the time-dependent Rincewind solver. Groups launch at the observed half-light radius, 0.27 kpc, and move out to 2.7 kpc. All group mass enters at the inner surface. The kinetic energy, random motion and enthalpy of the groups are deducted from the available launch power. The remaining hot energy, assigned hot mass flux and hot Mach number 1.5 determine the initial hot speed and temperature. Launching groups at a finite speed assumes an unresolved inner source of momentum.

Write $H,W,C$ for hot, warm and cold mass fluxes in units of the star formation rate, $G=W+C$, $v$ for hot speed and $u$ for mean group speed. Define $\theta_i=k_B T_i/(0.62m_p)$ in (km/s)² and $s$ as the one-dimensional **variance** of group velocities. Isotropic motions give a pressure term and transport energy. Individual cloudlets move with their groups. Assume constant $T_c,T_w$ and constant composition by mass

$$
b=C/G=\frac{\psi}{\psi+(1-\psi)T_c/T_w},\qquad
\theta_g=b\theta_c+(1-b)\theta_w.
$$

Only the hot temperature is free. Every phase has the same thermal pressure $p$. In the wind, the group volume fraction is $f$. The volume closure fixes the scaled pressure $P$ and $f$,

$$
P=\frac{4\pi r^2 p}{\rm SFR}
  =H\,\frac{\theta_h}{v}+G\,\frac{\theta_g}{u},
\qquad f=\frac{G\theta_g}{uP}.
$$

Constant group number flux gives $R_g\propto(G/p)^{1/3}$. The cloudlet radius is $R_g(\psi/N)^{1/3}$ for $N$ cloudlets in a group. The radial encounter count per unit $\ln r$ is $\lambda=3fr/(4R_g)$. Through one envelope diameter the mean number of cloudlet encounters is $3\psi R_g/(2R_c)$. [Chord averaging](NESTED.md) conserves the mean column even when groups shadow their interiors.

## Follow the force and the energy

In the following equations primes mean derivatives with respect to $\ln r$. Rates use the same coordinate and flux units. Write $g=v_{\rm circ}^2$ and $Z=d\ln p/d\ln r$. The gravitational acceleration is $-g/r$. The mass picked up from the hot phase is $D$ and the mass shed to it is $L$. In the examples these are **gross** rates. The assumed inner rates are $bD$ from warm to cold and $bL$ from cold to warm. This choice enforces fixed porosity. It does not derive a mixing process between the warm gas and cloudlets.

$$
H'=L-D,\qquad C'=b(D-L),\qquad W'=(1-b)(D-L).
$$

Each mass transfer carries the donor's abundance and momentum. A signed drag force $F$ acts at the group surface. The two equations are

$$
\begin{aligned}
(Hv)'&=-H(g+\theta_h Z)/v+Lu-Dv-F,\\
[G(u+s/u)]'&=-G(g+\theta_g Z-2s)/u+Dv-Lu+F.
\end{aligned}
$$

Adding the pressure term, the total momentum flux is $Hv+G(u+s/u)+P$. Its derivative is $2(P+Gs/u)-g(H/v+G/u)$, including the spherical geometry term. Subtract the direct pressure and exchange sources from the cloudlets' momentum equation. The remaining force on them must be

$$
K=b[D(v-u)+F]+C(\theta_c-\theta_g)Z/u.
$$

The warm phase feels $-K$. Reporting this force lets us test whether **any physical stress** could lock the velocities. Co-motion by itself does not explain the force.

Write $d=v-u$, $\boldsymbol w=d\hat r-\boldsymbol\eta$ and $\boldsymbol\eta$ for isotropic Gaussian fluctuations with variance $s$ per component. Define $A=\lambda H/[v(1-f)]$, $B=z C_D A/2$ and $v_t=0.1\langle|\boldsymbol w|\rangle$. The drag and the total rate of kinetic energy lost to drag are

$$
F=B\langle w_r|\boldsymbol w|\rangle,\quad
D_s=4Bs\langle|\boldsymbol w|\rangle,\quad
Q_d=d F+D_s.
$$

We use the [Fielding & Bryan](https://doi.org/10.3847/1538-4357/ac2f41) exchange scaling at the warm outer surface with $\chi=T_h/T_w$. Evaluate the [mixed-gas cooling time](MODEL.md) at the geometric means of the hot and warm temperatures, densities and metal abundances. Then

$$
\xi=R_g/(v_t t_{\rm cool}),\quad L=4azAv_t\sqrt\chi,\quad
D=L\min(\sqrt\xi,\xi^{1/4}).
$$

These rates are shared by groups at all velocities. This approximation neglects preferential capture or shedding by the fastest groups. The code averages the drag over their velocities. At each geometric encounter of two groups, let a fraction $e=0.1$ of their kinetic energy in the center-of-mass frame be lost to radiation. For identical spheres with independent velocities the loss is $Q_{\rm coll}=16e\lambda Gs^{3/2}/(\sqrt\pi u)$. Return a fraction $j=0.05$ of drag dissipation to group motions. Then

$$
\tfrac32G s'+Gs(2+u'/u)=A_s,\qquad
A_s=jQ_d-D_s-3Ds-Q_{\rm coll}.
$$

A warm phase that imposes the same fluctuations on its cloudlets transfers power $uK+bA_s$ to them. The second term accounts for fluctuating work. Collisions dissipate energy but leave the group number flux unchanged. A collisional population that merges will evolve differently.

Define $B_h=v^2/2+5\theta_h/2$, $B_g=u^2/2+5(\theta_g+s)/2$. The total power balance is

$$
(HB_h+GB_g)'=-g(H+G)-Q_h-Q_w-Q_c-Q_{\rm coll}-Q_{\rm mix}.
$$

$Q_h,Q_w,Q_c$ are net radiative losses of each phase. Without recycling, $Q_{\rm mix}=D[5(\theta_h-\theta_g)/2+(d^2+3s)/2]$ is the additional loss as entrained gas cools and joins a moving group. Keeping the slower phases isothermal also requires heat

$$
Q_{\rm req}=Q_w+Q_c-G\theta_g Z+5L(\theta_w-\theta_g)/2.
$$

The last two terms account for expansion and the heating of shed cloudlet material. The power for the cold gas alone is $Q_c-C\theta_c Z$. Deduct $Q_{\rm req}$ from the hot gas. It is an **internal transfer** and is already accounted for in the total power balance. Optionally return a fraction of $\min(Q_{\rm mix}, Q_w)$ to warm heating with `recycle`, subtracting it from both $Q_{\rm mix}$ and $Q_{\rm req}$.

The joint fit requires $Q_{\rm req}\le(1-j)Q_d+6z A\theta_h^{3/2}$ everywhere. The last term uses a [saturated heat flux](https://doi.org/10.1086/154911) of $5\phi_s \rho_h \theta_h^{3/2}$, $\phi_s=0.3$, across a fraction $z$ of the **whole sphere**. This is an optimistic upper limit at the hot side. Transport inside the envelope and magnetic suppression can further limit the heat. For the example, applying the same area restriction and saturation estimate at the much lower warm temperature leaves up to a factor of 16 shortfall in the heat needed beyond drag.

The [C++17 routine](envelope.cpp) makes each local velocity, temperature and variance derivative a linear function of $Z$. Substitution in the total energy equation determines $Z$. It advances the state with fourth-order Runge–Kutta steps, along with integrated radiative, gravitational and impulse terms. The [tests](test_envelope.py) independently integrate hot and cold force and work, check total mass, metal, momentum and energy balances, and compare the mean column calculated from volume and from intersected chords.

We select solutions with a hot supersonic flow hotter than the envelope, $u^2>5s/3+\theta_g$, decreasing pressure, $f\le0.10$, $R_g/r\le0.10$ and over 1% of the initial group mass surviving. A failed integration returns no likelihood. The step limit can reject stiff, physically admissible solutions with frequent collisions. Increase `max_steps` and check convergence. These cuts exclude shocks and most near-stalled outflows.

## Can the warm gas supply the force?

Suppose the cloudlets shed gas by the same law as the envelopes and feel ram drag across the same surface responsible for shedding. For positive warm–cold slip $w$, the cloudlets gain relative momentum $G_i w$ from pickup and $k L_i w$ from ram drag, with inner gross transfers $G_i=bD$, $L_i=bL$ and $k=C_D/[8 a f_t\sqrt{T_w/T_c}]$. Here $f_t=0.1$. The necessary slip at one radius is

$$
w=K/(G_i+k L_i).
$$

In the teaching example even an unusually low inner mixing coefficient $a=0.03$ requires speeds over 640 km/s. The warm sound speed is only 84 km/s. At $a=1/3$ the discrepancy is worse. For a distribution of slips, Cauchy–Schwarz gives a lower limit $K^2/(2G_i+kL_i)$ on the dissipated power from pickup and drag, since the individual contributions are $G_i w^2/2$ and $k L_i w^2$. With $a=1/3$ the integral exceeds **twice the entire launch power**. The following calculation applies to this trajectory and these prescribed gross rates.

~~~python
import numpy as np
from scipy.integrate import simpson
from study.classy.fit_envelope import JointFit, EXAMPLE
from study.classy.envelope import POWER

m = JointFit()
p = m.wind.solve(**m.launch(EXAMPLE), faces=True)
b = p["cold"] / p["group"]
K = p["d_lock"]
for area in (0.03, 1/3):
    k = 0.5 / (8 * area * 0.1 * np.sqrt(m.temp / 1e4))
    pickup = b * p["d_pickup"]
    drag_weight = k * b * p["d_shed"]
    print(min(K / (pickup + drag_weight)))
    print(simpson(K**2 / (2*pickup + drag_weight), x=m.wind.x) / POWER)
~~~

A connected magnetic stress could transmit momentum with little slip. At the cloudlet surface the required mean force per projected area is only about 0.25–0.47% of the ambient thermal pressure. The topology, lifetime and heat transport of such a connection still need explanation. Another option is much faster growth and loss nearly canceling each other. Count both rates and charge the cooling and heating as that gas cycles.

The wind also needs a viable silicon ionization history. Test it with the stronger Si IV lines, slower excited Si II absorption and the optical [O III] and [S II] wings. Folding the optical spectrum discards a real asymmetry between its red and blue wings. An extinction correction increases the required intrinsic luminosity. Matching the selected wings alone establishes neither the physical survival of the clouds nor the uniqueness of a wind model.

## Release the cloudlets

[The three-stream experiment](DRIFT.md) drops the constraint force. It solves anew for the warm and cold masses, velocities, dispersions and abundances, with an independent transfer law at each surface. At the same launch parameters, the warm envelope is consumed or it outruns the cold material. Even if we remove the local limit on heat transfer, the selected groups last less than 1 pc and emit too little Hα during that time.

~~~sh
python -m study.classy.drift
~~~

This is a test of persistent groups accelerated by drag and mass transfer. Other stresses, repeated formation of cold gas and large motions inside groups need their own budgets. In particular, cloudlets moving at different speeds can absorb light over a larger velocity range even at full exposure. Try adding an internal dispersion in [the silicon calculation](NESTED.md). To make a dynamical prediction, include the resulting momentum flux, rate of collisions and dissipation in the wind equations too.
