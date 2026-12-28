[Manual](README.md) · [Turbulent pressure](cascade.md) · [Energy flux relaxation](flux-memory.md)

# Should eddies carry heat in an expanding wind?

An adiabatically expanding wind gets colder with radius. Imagine displacing a parcel outward and letting it expand to the local thermal pressure. In an isentropic wind it arrives at the same temperature as its neighbors. Exchanging such parcels gives **zero enthalpy flux**. A temperature gradient alone would predict an outward flux.

Use **`Medium(entropy_mixing=True, turbulence=...)`** in the cgs wind to test this picture. One signed flux responds to the gradient of the thermal adiabat over an eddy turnover time. It travels with the wind and exchanges energy with the eddies through pressure work. A flux made near the stars can persist for some distance into an isentropic region.

## Try an open wind

Start from the [adiabatic stellar wind](cascade.md#start-with-a-steady-wind). Turn off dissipation and radiative losses to isolate the effect of mixing. All lengths are in cm.

```python
from dataclasses import replace
import numpy as np
from rincewind.cascade import Cascade
from rincewind.cc85 import profile
from rincewind.radhydro import Medium, Wind, hydrogen

R, mass, power = 6.172e20, 2.e26, 1.e42  # 200 pc, g/s, erg/s
source = Cascade(fraction=.3, length=.1*R, decay=0.)
medium = Medium(turbulence=replace(source, mixing=.33), entropy_mixing=True)
wind = Wind(np.linspace(0., 4*R, 129), R, hydrogen(), mass=mass, power=power,
            medium=medium, mode="cie", cie_curve=([1.e3, 1.e10], [0., 0.]), cfl=.35)
q = profile(wind.inputs.grid.center, R, mass, power, source)
gas = np.column_stack((q["rho"], q["velocity"], q["pressure"]))
s = wind.initial_flow(lambda r: gas, eddies=(np.sqrt(2*q["k"]), q["length"]))
t = 8*R/np.sqrt(.5*power/mass)
s = wind.advance(s, t)
print(wind.profile(s)["turbulent_power"][64]/power)   # face at 2R
print(wind.transfers(s)["entropy_work"]/(t*power))
```

Expect about $-1.07\times10^{-4}$ and $-5.66\times10^{-3}$. The entropy rises in the source. Its inward heat flux persists beyond the sonic surface, and pressure work drains eddy energy. The initial exterior solution has zero flux to roundoff.

Choose a positive `Cascade.mixing`. A value of $1/3$ gives one turnover time for weak fluxes. The default `entropy_mixing=False` retains the existing diffusion or [flux relaxation](flux-memory.md) law. Set `Cascade.flux_memory=False` for entropy mixing. This option requires isotropic turbulence and dilute cloud volumes, so it excludes `WakeStress` and `Displacement`. It works with `separate_wakes=True`, [delayed dissipation](cascade-delay.md), moving cells, and checkpoints.

## What crosses a face?

Write $\gamma=5/3$, $g=\gamma-1$, thermal pressure $p=g\rho e$, eddy energy per mass $k$, radial dispersion $\sigma=\sqrt{gk}$ and thermal enthalpy per mass $h=\gamma e$. The transported variable is $s=p^{1/\gamma}/\rho$. At fixed composition the thermodynamic entropy per mass is $S=c_p\ln(s/s_0)$ up to an arbitrary constant. At equal thermal pressure, $h$ is proportional to $s$. Define $\alpha=h/s$.

With $A$ the cross section, $v$ the mean speed, $\theta=\partial_r(Av)/A$ and $D_t=\partial_t+v\partial_r$, the smooth, unforced equations are

$$
\begin{aligned}
D_t s &= -\frac{\partial_r(A\rho f)}{A\rho}, & f&=\sigma s w,\\
D_t w &= -\sigma\,\partial_r\ln s-w/\tau_{\rm eff},&
\tau_{\rm eff}&=\tau(1-25w^2),\\
D_t k &= -gk\theta+B, & B&=-f\,\partial_r\alpha
                                   =-\sigma w\,\frac{\partial_r p}{\rho}.
\end{aligned}
$$

Here $w$ is dimensionless, $|w|\le 1/5$, $\tau=D/\sigma^2$ and $D=C_{\rm mix} L\sqrt{2k}$. Shortening the relaxation time at large imbalance is a modeling choice. The chain rule gives

$$
D_t e=-ge\theta-\frac{\partial_r(AF)}{A\rho}-B,\qquad
F=\rho\alpha f=\rho h\sigma w .
$$

Only the enthalpy current $F$ contributes to the radial energy flux from mixing. The exchange $B$ cancels in the total energy. The Euler solver still uses pressure $p+g\rho k$. There is no radial diffusion of eddy energy, length, mass or composition in this operator.

For small $w$ and slow material changes, $\sigma w\simeq-D\,\partial_r\ln s$. At fixed composition,

$$
F\simeq -\rho D T\,\partial_r S
       =-\rho D c_p\,\partial_r T+D\,\partial_r p,\qquad
B\simeq -D N^2,\qquad N^2=-\frac{\partial_r p}{\rho}\,\partial_r\ln s .
$$

This is the heat flux of [Kim & Narayan (2003), equation 1](https://arxiv.org/pdf/astro-ph/0308376#page=2) with the wind's eddy diffusivity. If thermal pressure falls outward and entropy rises, mixing spends eddy energy and carries heat inward, even if temperature also falls. If entropy falls, mixing can feed turbulence. $N^2$ is the usual squared buoyancy frequency in a thermally supported hydrostatic atmosphere. In a wind this term describes work against the thermal pressure gradient.

[Brandenburg, Käpylä & Mohammed (2004)](https://arxiv.org/pdf/astro-ph/0306521#page=3) tested flux relaxation for a passive scalar in homogeneous turbulence. [Kupka, Ahlborn & Weiss (2022), Appendix A](https://www.aanda.org/articles/aa/pdf/2022/11/aa43125-22.pdf#page=17) describe stellar convection with an independent entropy variance and buoyant driving of the flux. These results motivate parts of the closure. They do not calibrate it for a galactic wind.

## What entropy increases?

Let $Q=\ln(s/s_0)-w^2/2$. The smooth equations imply

$$
D_t Q + \frac{\partial_r(A\rho\sigma w)}{A\rho}=\frac{w^2}{\tau_{\rm eff}}\ge0.
$$

A delayed flux can run up the instantaneous entropy gradient. Its decay increases $Q$. One interpretation assumes pressure-balanced parcels with a mass-weighted standard normal variable $Z$, radial speed fluctuation $\sigma Z$ and adiabat $s\exp(wZ-w^2/2)$. The parcel means of the adiabat, entropy and enthalpy flux are then exactly $s$, $c_p Q$ and $F$. Gaussian velocities have no third moment to carry eddy energy.

This assumption ties **all** entropy variance to the flux. The model cannot store uncorrelated parcel contrasts, resolve their buoyancy oscillations or start turbulence in quiet gas. Supersonic eddies, magnetic stress and large pressure fluctuations challenge the parcel picture. With changing ionization, abundances or grain depletion, $s$ still measures a thermal adiabat for the adopted equation of state. $c_p Q$ then omits chemical entropy and changes in particle number. The entropy inequality applies to the isolated mixing step.

## Read the budgets

- `Wind.profile(state)` gives signed outward `turbulent_power` and `turbulent_heat_cap` at each face in erg/s. `turbulent_blocked` marks closed faces. Both `turbulent_k_power` and `turbulent_k_cap` are zero.
- `entropy_work_rate` is the instantaneous power in erg/s **received by eddies** in each cell. `Wind.transfers(state)["entropy_work"]` integrates the actual work in erg over accepted steps. It is already included in `eddy_work`. Check `Wind.residuals(state)` for total and turbulent energy closure.
- `state.medium.J[:, 0]` stores $M w$ in grams, with $M$ the gas mass. `turbulent_flux_ratio` gives $5|w|$ after clipping. `turbulent_flux_clipped` flags a state that requires projection. These diagnostics are snapshots. A finite step can further limit the transfers to preserve eddy energy.

The gas mass flux advects $M w$. New mass enters with zero imbalance and condensing material takes its share. Uncorrelated eddy injection further reduces $w$ by the square root of the surviving share of eddy energy. Decay reduces $\sigma$ and heats the gas. With separate stellar and wake energies, use their summed variance and energy-weighted length. Distribute $B$ in proportion to each local energy, preserving lengths and cascade stage fractions during this exchange. This assumes rapid sharing of work between scales.

## Which disturbances travel upstream?

Write $c^2=\gamma g(e+k)$. Linearize in a uniform gas with zero flux and ignore sources. The five wave speeds relative to the gas are $0,\pm\sigma,\pm c$. An adiabatic sound wave leaves $s$ unchanged. In a stationary weak entropy disturbance the decay length against a flow of speed $u>0$ is $D/u-u\tau$, positive only for $u<\sigma$. In the nonlinear smooth equations **$1.10c$ bounds all five speeds**. The solver adds this speed to the gas speed relative to the grid for its timestep. This bound excludes radiation, shocks, active limiters and other streams.

<details>
<summary>Check the wave-speed bound</summary>

Put $z=(\lambda-v)/c$, $x=\sigma^2/c^2$, $T_e=e/(e+k)=1-\gamma x$, $d=w\sqrt x$, $b=T_e d$, $a=T_e w^2/3$. For $e,k>0$, $0<x<3/5$. Linearize the mass, momentum, $s$, $k$ and $w$ equations. In variables $(\delta\ln\rho,\delta v/c,\delta\ln s,\delta\ln k,\delta w)$ the principal matrix in units of $c$ is

$$
\begin{pmatrix}
0&1&0&0&0\\
1-gx&0&T_e&x&0\\
d&0&d&d/2&\sqrt x\\
gb/x&g&gb/x&0&0\\
0&0&\sqrt x&0&0
\end{pmatrix}.
$$

Its monic characteristic polynomial is

$$
P(z)=z(z^2-\gamma x)(z^2-dz-x-a)
     -T_e(z+gd)(z^2+dz/3-x).
$$

For $0<w\le1/5$, $P$ has signs $+,-,+,-$ at $-\sqrt{\gamma x},-gd,0,\sqrt{\gamma x}$ respectively. To bound the outer roots, write

$$
P(z)=(z^3-z-gb)(z^2-dz-x)-4bz(z+gd)/3-az(z^2-\gamma x).
$$

At $z=1.10$, both $P(z)$ and $-P(-z)$ exceed
$(z^3-z-gb_{\max})(z^2-d_{\max}z-x_{\max})-4b_{\max}z(z+gd_{\max})/3-a_{\max}z^3$.
Use $(x_{\max},d_{\max},b_{\max},a_{\max})=(2/5,\sqrt{2/5}/5,2/(15\sqrt5),1/75)$ for $x\le2/5$ and $(3/5,\sqrt{3/5}/5,\sqrt{2/5}/15,1/225)$ otherwise. Both lower bounds are positive. There are five separated real roots. Reversing $w$ reverses every speed. Quiet gas has zero transport and uses the ordinary Euler equations.

</details>

## Conservative mixing on the grid

The [kernel](../rincewind/radhydro/entropy_mixing.py) insulates the end faces. It applies the same [shock veto](../rincewind/turbulence.py) as the other cascade models. Both cells need active eddies. With two populations, multiply transport by the sum of the smaller shared energy fractions at each face. Completely disjoint sources cannot mix.

At fixed cell mass and volume, let $H$ be the signed outward transfer of $Ms$. Use subscripts $l,r$ for the neighboring cells and $\Delta_f y=y_r-y_l$. Define a bounded log jump $q=2\Delta_f s/(s_l+s_r)$, a drift $d=(w_l+w_r-q)/2$ and the harmonic mean $s_H$. The update uses $H=\Delta t\,W s_H d$. The initial mass rate uses $R=A\rho_H\sigma_H$ times the shared fraction. For conductance $G$ from the [diffusion law](cascade.md#optional-radial-transport) with the harmonic speed, use $W=4RG/(R+\sqrt{R^2+16G^2})$. On a uniform grid with a weak steady gradient this gives the correct diffusivity even for short relaxation lengths. With $u=W/R$, $u^2D+u\sigma\Delta r/2=D$.

Predict the change in the carrier speed due to pressure work before limiting $W$. A frozen carrier can amplify short waves at large $w$ and small $k$. Bound $W|d|$ by $A\min(\rho)\min(\sigma)/5$ times the shared fraction. The same positive rate, including all subsequent reductions, drives the update of $w$.

After finding the change of $s$ from both faces, evaluate the **secant** $\bar\alpha_i=\Delta e_i/\Delta s_i$ in each cell, using $e_i\propto s_i^\gamma$ at fixed density. Move energy $H(\bar\alpha_l+\bar\alpha_r)/2$ through the face and give **each** neighbor eddy work $-H\Delta_f\bar\alpha/2$. These updates conserve energy and $Ms$ and give the prescribed thermal change in each cell. They avoid subtracting nearly equal large thermal energies to recover a tiny $k$.

<details>
<summary>Why the isolated update keeps positive energies and increases entropy</summary>

Let $a,b$ be $\Delta t\,W/M_i$ on the left and right faces of cell $i$. Cap each by $\min(1,1/(5|d|))/3$ on its face. For $d>0$ the depleted cell loses a fraction $b d(1+q/2)$ of $Ms$. Since $1+q/2\le 1.2-d$, this is at most $1/15$. The reflected bound holds for $d<0$. The combined fractional change $\xi=\Delta s_i/s_i$ therefore exceeds or equals $-2/15$.

The secant ratio is $\bar\alpha_i/\alpha_i=\int_0^1(1+t\xi)^g dt$. Its difference from unity is at most $|\xi|/2$. Before applying the eddy limit, set $E_i=\alpha_i(|H_{i-1/2}|+|H_{i+1/2}|)/(2M_i s_i)$. The maximum eddy drain from either neighbor is bounded by $\max[0,H\Delta_f\alpha+|H|(E_l+E_r)]/2$. Reduce $H$ and $W$ together so this bound uses at most one quarter of either eddy energy. The bound remains valid if another face is reduced. Each cell retains at least half its eddy energy during transport.

For the entropy check put $X=q+\Delta_f w$, $Y=\Delta_f w-q$, $\delta=a-b$ and $r=3\delta^2$. Now use $-$ and $+$ for the left and right faces of cell $i$. Its increments before relaxation are

$$
\begin{aligned}
\xi &=\delta w-\tfrac12(aX_-+bY_+)-\tfrac12(aq_-d_-+bq_+d_+),\\
\zeta=\Delta w&=-r w-\tfrac12(aX_--bY_+).
\end{aligned}
$$

The term $r w$ damps changes of the carrier rate and is second order in $\Delta t$. Summing by faces gives

$$
2\sum M_i(\xi_i-w_i\zeta_i)
=\sum_f\Delta t\,W_f[q_f^2+(\Delta_f w)^2]+2\sum_i M_i r_i w_i^2 .
$$

Since $\xi\ge-2/15$, $\ln(1+\xi)\ge\xi-(15/13)\xi^2/2$. To bound the quadratic cost, separate the terms in $X,Y$ from the others and use $|u+v|^2\le2(|u|^2+|v|^2)$. This gives

$$
\xi^2+\zeta^2\le a^2 X_-^2+b^2 Y_+^2+3(aq_-d_-)^2+3(bq_+d_+)^2
                         +(3+18\delta^2)\delta^2 w^2 .
$$

Sum with weight $15M_i/13$. The coefficient multiplying $\Delta t\,W_f[q_f^2+(\Delta_f w)^2]$ is at most $(15/13)(2+6d^2)\min(1,1/(5|d|))/3<1$ for $|d|\le1.2$. Also $(15/13)(3+18\delta^2)\delta^2\le2r$. The first-order gain thus covers the quadratic cost. Relaxation reduces $|w|$ further. Consequently $\sum_i M_i Q_i$ cannot fall in this step, up to roundoff. This is a global bound on the mixing operator. Accuracy of the coupled wind still requires refinement.

</details>
