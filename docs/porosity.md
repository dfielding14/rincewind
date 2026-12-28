# How quickly do eddies respond when clouds fill the wind?

Two changes can take time. A cloud can expand or contract after its surroundings change pressure. Eddies moving through the wind can also take time to adjust to the space left open by the clouds. The first response changes the **actual** wind volume. The second changes how a turbulent current responds to compression and to differences in energy between neighboring shells.

[Displacement](displacement.md) divides the available volume among the phases. With [flux memory](flux-memory.md), a heat wave traveling with a cloud stream can grow arbitrarily fast at short wavelengths. Positive velocity viscosity alone cannot control this resonance. The experimental option `porosity_lag` removes the singularity while retaining the turbulent signal speed. It works with either instantaneous or [independent cloud pressures](cloud-compression.md).

The coefficient has **no empirical calibration**. Use diffusion as a control. To enable this model, set `flux_memory=True` in `Cascade` and give `Displacement` a positive `porosity_lag`. A value of 1 means at least one eddy flux response time. In a crowded wind the local lower limit can be longer.

## Expand clouds in a closed shell

Start with ionized hydrogen. The diffuse gas contains 0.1 hydrogen nuclei per cm³ of open space and the clouds are ten times as dense. They occupy 95% of the volume. This deliberately crowded case tests the equations well beyond typical conditions for separated spherical clouds. Disable mass exchange, cooling and turbulent decay. Set the initial cloud pressure 2% above the wind pressure.

```python
import numpy as np
from rincewind import radhydro as rh
from rincewind.cascade import Cascade
from rincewind.clouds import Clouds
from rincewind.physics import GAMMA
from rincewind.radiation.atoms import K_B

net = rh.hydrogen()
T = 1.e6
c = np.sqrt(GAMMA * 2 * net.nuclei[0] * K_B * T)
clouds = Clouds(0., 0., 1.e27, 1.e12, f_mix=0., f_cool=0., c_drag=0.)
eddies = Cascade(decay=0., growth=0., mixing=.2, flux_memory=True)
medium = rh.Medium(clouds=clouds, cloud_ions=(0., 1.), turbulence=eddies,
                   displacement=rh.Displacement(1.e23, porosity_lag=1.), response=1./3.)
wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=medium,
               mode="cie", cie_curve=([10., 1.e8], [0., 0.]), max_step=1.e7)
seed = rh.CloudSeed(.95/net.nuclei[0], temperature=1.02*T/10., pressure_ratio=1.02)
start = wind.initial(.1, (1.-.01*GAMMA)*T, ions=[0., 1.], clouds=seed,
                     eddies=(np.sqrt(.03)*c, 1.e15))
time = rh.cloud_checks(wind, start)["response_time"][0, 0]
end = wind.advance(start, .1*time)

print(wind.profile(start)["transport_lag_ratio"][0])
print(1.-wind.phases(end)["filling"][0])
print(wind.profile(end)["transport_open_fraction"][0])
print(wind.residuals(end)["energy"]/start.initial[2])
```

The starting radial eddy speed is $0.1c$. Subtract its contribution from the gas temperature so the total wind pressure is that of thermal gas at $T$. The response time for turbulent transport starts at 1.89 times the nominal eddy time, despite the input of 1. The actual opening falls from 0.05 to 0.04952 and the eddies' estimate to 0.04981. The energy budget closes to rounding error. This spatially uniform test does not produce a heat flux.

## What does the wind carry?

Let $A=V_h/V$ be the fraction of a shell open to the wind, $m=M_h/V$, $\rho=m/A$ and $D_h=\partial_t+u_h\partial_r$. Eddies moving with the wind carry an estimate $Z$ of the log open fraction. Define the offset $\epsilon$ and the effective density $\rho_*$ by

$$
t_A D_h Z=\ln A-Z,\qquad \epsilon=\ln A-Z,\qquad \rho_*=\rho\exp(\epsilon).
$$

The estimate starts at $\ln A$. With no eddy energy the transport step resets it to the current value. The code advects $\exp(-Z)-1$ with the wind mass before relaxing $Z$ exponentially. Across a moving contact in a uniform wind, $m/A$ is constant. Averaging the reciprocal opening by mass preserves this density. Averaging the log opening by mass would create a spurious energy gradient.

For specific thermal energy $e$, eddy energy $k$ and energy times eddy size $kL$, write $y=(e,k,kL)$ and $a=(2/3,2/3,1/3)$. The corresponding signed current per unit density is $j$. Let $\sigma=\sqrt{2k/3}$, $D=C_{\rm mix}L\sqrt{2k}$ and $\tau=D/\sigma^2$. With no sources, the model is

$$
D_h j=(a+1/3)j D_h\ln\rho_*
-\sigma^2\big[\partial_r y+a y\,\partial_r\epsilon\big]
-j/\tau_{\rm eff}.
$$

The quantity in brackets compares neighbors after an adiabatic change to $\rho_*$. Current saturation shortens $\tau_{\rm eff}$ as in [ordinary flux memory](flux-memory.md#coupling-to-pressure). When the open fraction is constant along the wind and $Z=\ln A$, the original equations apply. The transport response time is $t_A=T_A\tau$. The code takes the larger of the input `porosity_lag` and the [local limit](#what-sets-the-lower-limit).

**The actual volumes** determine thermal and eddy pressures, cloud work, light propagation, capture and the open face area. Eddies transport heat and their energy through the smaller neighboring opening. Both shells use the same face power. The signed currents and $Z$ store no additional energy. A phase can still exhaust its share of a shell.

For a face, let $t=\tanh(a\,\Delta\epsilon/2)$. The factors $(1-t)/(1+|t|)$ and $(1+t)/(1+|t|)$ multiply the outgoing directional inventories on the left and right, respectively. Neither transfer can exhaust more than the original inventory. The moment equation uses the corresponding jump $\Delta y+t(y_{\rm left}+y_{\rm right})$.

Store the [length current](flux-memory.md#conservation-and-diagnostics) in excess of $L_*j_k$, where $L_*=L\exp(-\epsilon/3)$. Removing a share of the wind volume by condensation changes $L_*$. Correct the excess so that proportional withdrawal preserves all surviving specific currents. Stellar eddies and wakes can have separate sizes, but they still share one energy current. A newly stirred population takes its share of this current even when its own excess starts at zero.

## Which disturbances can grow?

Let $n=\delta\ln m$, $q=\delta P/(\gamma P)$ and $b=\delta\ln(h/P^\beta)$, where $h$ is wind enthalpy per mass and $\beta=1-1/\gamma$. At pressure balance $\delta\ln A=n+b-q$. In a uniform wind the drive of the total energy current is proportional to the gradient of

$$w=b+\beta(n-\delta Z).$$

Let $F=\delta[m(j_e+j_k)]/(mh)$. The two equations for $\sigma w$ and $F$ contain symmetric wave terms $-\sigma\partial_r F$ and $-\sigma\partial_r(\sigma w)$. These terms cancel in the rate of change of the integrated squared amplitudes. The $Z$ relaxation contains no spatial derivatives. In the remaining pressure equations all first-derivative couplings involve a velocity. Positive viscosity controls their growth. For example, a cross term $C|k_r||v||w|-\nu k_r^2|v|^2$ is at most $C^2|w|^2/(4\nu)$ for any wavenumber $k_r$.

This gives an upper bound **independent of wavelength** on linear growth with fixed positive response times. It also covers an imposed current below saturation, since its additional first-derivative couplings in the pressure equations involve a velocity. It permits finite growth in a slipping wind. It gives no uniform bound as the wind volume, viscosity or response time vanishes.

### What sets the lower limit?

In a uniform flow at pressure balance with all phases moving together and zero imposed current, too short a delay can cause exponential growth at intermediate wavelengths. Define $c_i^2=\gamma P/\rho_i$, $\alpha_i=V_i/V$, $C=\sum_i\alpha_i c_i^2/c_h^2$ including the wind, and $B=\sigma^2/c_h^2=k/[\gamma(e+k)]\le1/\gamma$. The local limit for instantaneous pressure balance is

$$
M_E=\frac{C+B+\sqrt{(C-B)^2+4\beta A B}}{2},\qquad
T_E=C-1+M_E\max\left(0,\frac{1-\beta}{C-\beta A}-1\right).
$$

If cloud pressure adjusts gradually, also require

$$
C_F=C/A,\qquad M_F=\frac{C_F+B+\sqrt{(C_F-B)^2+4\beta B}}2,\qquad
T_A\ge T_F=(C_F-1)(1-B/M_F).
$$

These are sufficient conditions. The first compares the equilibrated pressure and heat waves. The second accounts for the faster pressure wave when the volume per cloud is effectively frozen. They are independent of grid spacing. The solver also uses the [eddy signal factor](flux-memory.md#coupling-to-pressure) of 1.28 when limiting the time step for waves in the occupied tube.

<details>
<summary>Derive the limits for streams moving together</summary>

Assume $A,\nu,\tau,B,T_A>0$ and $Z=\ln A$ in the background state. Measure speeds in units of $c_h$ and growth rates $s$ in units of $k_r c_h$ in the wind frame, with $k_r>0$. In this derivation define $d=1/(k_rc_h\tau)$, $a=d/T_A$, $v=\nu k_r/c_h$, $L=s(s+v)$ and

$$
R=A+\sum_{i\ne h}\frac{\alpha_i}{1+k_r c_h\tau_i s},\qquad
E=(s+a)[s(s+d)+B]-a\beta B .
$$

Here $\tau_i$ is the mechanical response time of cloud stream $i$. Set it to zero for instantaneous pressure balance. The [mechanical equations](cloud-compression.md) give $(C+LR)q=ALb$ and $Ln=-q$. Heat and opening disturbances satisfy $s(s+d)b=-B[b+\beta(n-\delta Z)]$ and $(s+a)\delta Z=a(n+b-q)$. Eliminate $n,b,\delta Z$ to obtain

$$
(C+LR)E=h(s-aL),\qquad h=A\beta B.
$$

Increase $h$ from zero to $A\beta B$, holding the other coefficients fixed. At zero, both factors on the left are stable. In the closed right half-plane $C/(s+v)+sR$ has positive real part. The cubic $E$ has positive coefficients with $(a+d)(B+ad)>a(1-\beta)B$. No root crosses zero or escapes to infinity. It suffices to exclude a root $s=i\omega$ for $\omega>0$.

Let $x=\omega^2$, $R=r-ij$, $S=rv+\omega j$, $X=C-rx+v\omega j$, $Y=B+ad-x$ and $D=(1-\beta)B-(1+T_A)x$. Here $j\ge0$ and $r_0\le r\le1$, with $r_0=1$ for common pressure and $r_0=A$ otherwise. Real and imaginary parts of the mode equation give

$$
aDX-xYS=hax,\qquad YX+aDS=h(1-av).
$$

Write $p(x)=x^2-(B+1+T_A)x+(1-\beta)B$. Its roots bracket $B$. Let $m_E$ be the smaller solution of $(B-x)(C-x)=A\beta B$ and $M$ the larger solution of $(B-x)(C-r_0x)=A\beta B$. We need $p(m_E)\le0$ and $p(M)\le0$. For $x>0$, $p(x)\le0$ is equivalent to $T_A\ge H(x)=x-1-B+(1-\beta)B/x$. With $g=(1-\beta)/(C-\beta A)-1$, the roots give $H(m_E)=C-1+gM_E$, $H(M_E)=C-1+gm_E$ and $H(M_F)=T_F$. The two local limits therefore suffice.

- If $Y\ge0$, then $DX>0$. If both factors were negative, $|X|<rx$ would imply $r|D|>h$, violating the second equation. Thus both are positive. The equations give $XY<h$, $D>xY$ and $x<B$. Then $p(x)>0$ and $x<m_E$. This would require $XY\ge(C-x)(B-x)>A\beta B\ge h$.
- If $Y<0$, set $y=-Y$, $e=-D>\beta B$ and $Z'=-X$. Then $Z'y=h+a(eS-hv)>h$ and $Z'<hx/e$. Thus $xy>e$, which gives $p(x)>0$ and $x>M$. Because $y>e/x>\beta$ and $B\le1$, we have $e>2\beta B$. The two inequalities for $Z'$ now give $xy/(ae)>v$. The first mode equation yields $rx-C=hx/e-xyS/(ae)+v\omega j<hx/e$. Hence $(r_0x-C)e/x<A\beta B$. But this expression increases above the larger root $x_+$ of $p$. There it equals $(r_0x_+-C)(x_+-B)\ge A\beta B$.

Neither sign allows a crossing. The pressure and heat modes decay, while some disturbances of relative concentration can remain neutral. This argument excludes changes in the coefficients, sources, clipping and shocks.

</details>

## When does flux memory help?

Consider a heat pulse in a uniform cylindrical wind. Decrease the eddy energy by the same amount that you increase the thermal energy. At small amplitude the pressure stays constant. Suppose the carriers move at $u_h\pm\sigma$ and reverse direction relative to the wind at random at rate $1/(2\tau)$. In this physical model the upstream edge of the pulse moves at $u_h-\sigma$. Diffusion spreads the pulse past this edge.

In units of the wind sound speed and a reference length, use $u_h=0.8$, $\sigma=0.5$, cloud speed 0.3 and filling fraction 0.75. Let the initial perturbation equal $10^{-4}(e+k)\cos^2(2\pi x)$ for $|x|<0.25$, and zero elsewhere. With $\tau=0.8$ at time 0.45, a calculation with 64 cells across the initial pulse puts 0.24% of the excess heat upstream of the predicted front. Diffusion puts 13.1% there. With a hundred times shorter $\tau$, both numerical solutions agree with the randomly reversing carriers to within 0.72% in integrated absolute error.

This test checks energy transport through a mostly occupied tube. The opening stays almost constant, so it cannot determine the response time $t_A$. A separate test perturbs the abundance of slipping clouds to change the opening. At 80% cloud filling and slip $\sigma$, the combined error in eight wave amplitudes relative to the linear solution falls from 4.2% to 1.9% to 0.9% on doubling the cells per wavelength from 32 to 128. The remaining flux error at 128 cells is 2.7%. Shocks, a rapidly evolving open fraction and limited currents require their own checks.

## What to check in a wind

- Compare `transport_open_fraction` in `wind.profile(state)` with `1 - wind.phases(state)["filling"]`. The actual lag ratio is `transport_lag_ratio`. Relaxation precedes mass exchange and chemistry in a step, so rapid changes can introduce an additional delay of up to one step. Reduce the step length to check this error.
- `turbulent_signed_ratio` gives $(j_e+j_k)/[\sigma(e+k)]$ after limiting both currents. `turbulent_flux_clipped` flags clipping needed by the current state. Inspect both face powers and their sign. Neither this model nor unmodified flux memory guarantees that heat flows down the instantaneous temperature gradient.
- `wind.pressure_modes(state, wavelength)` uses the measured volume fractions, clocks and admissible current. It freezes the nominal relaxation rate and assumes pressure balance. Positive imaginary phase speed means growth. Compare wavelengths with cloud diameters, the pressure scale height, the eddy signal path $\sigma\tau$ and the grid spacing.

The [tests](../tests/test_porosity.py) include resonance with a nonzero current, the two time limits, an advected contact, reversible compression, mass withdrawal and restart of a radiating wind.

To calibrate the model, measure the heat current and the open fraction together during compression. For an oscillating opening with angular frequency $\omega$ in the wind frame, the amplitude of $\epsilon$ relative to that of $\ln A$ is $|\omega|t_A/\sqrt{1+\omega^2 t_A^2}$. Disturbances with $|\omega|t_A$ near one are sensitive to the delay. A steady open fraction following the wind carries no information about its value.
