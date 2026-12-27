[Manual](README.md) · [Cloud exchange laws](cloud-laws.md)

# Can one cloud stir another?

A cloud moving through a wind loses relative kinetic energy. If some of this energy persists in eddies, a second cloud can cool or erode in the wake even when it moves with the wind. Use the optional [wake model](../rincewind/feedback.py) to test this effect. It couples the energy reservoir of the diffuse gas to both gross mass transfers in [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41). The efficiencies are uncertain.

```python
from rincewind.cascade import Cascade
from rincewind.feedback import Wake

eddies = Cascade()                  # zero stellar stirring, decay coefficient 1.25
both = Wake()                       # store half the drag and shedding losses
drag = Wake(shed_fraction=0.)       # still shed mass but thermalize its slip loss
one_way = Wake(entrainment=0.)      # store energy but leave FB22 rates shear-driven
```

Run [the closed-box experiment](../examples/cloud_wakes.py) with `python examples/cloud_wakes.py`. Add `--figure cloud-wakes` to reproduce the figure with dbfplot.

![In two freely recoiling cloud populations, feedback enhances growth for fast cooling but suppresses it for slow cooling. A comoving test cloud can recover as its wake decays.](figures/cloud-wakes.png)

**Left panel.** The initial cloud to gas mass ratio is 0.1, density contrast 100 and slip Mach number 1. In both boxes the initial mixing time equals the cloud crushing time. It is 0.3 times the mixed cooling time in one box and 10 times in the other. The mixed cooling time varies inversely with diffuse gas density. There is no forcing, inflow or volume cooling. After ten initial crushing times the mass surviving in clouds, divided by the initial cold mass, is

| Model | Slow cooling | Fast cooling |
|---|---:|---:|
| Prompt heating, `wake=None` | 0.719 | 4.575 |
| Storage only | 0.719 | 4.576 |
| Stirring from drag only | 0.703 | 4.795 |
| Stirring from drag and shedding | 0.630 | 5.495 |

The turbulent pressure stays below 0.43% of the thermal pressure. Direct storage has little effect until the eddies stir the interfaces. **Right panel.** Comoving clouds initially shrink in a decaying pulse. Markers show the local solver. Curves give the [independent trace limit](#when-can-a-shrinking-cloud-recover). The dotted line marks 10% remaining mass.

## Follow the energy

In one cell let $M_h$ be the diffuse gas mass, $K$ its turbulent kinetic energy and $L$ the energy-weighted outer scale. The gas total energy includes $K$. For one cloud class write $w=v_h-v_c$, $R$ for the radius of one cloud, $F$ for the signed drag force on the class, $G$ for the condensation rate and $S$ for the stripping rate. Bulk momentum and mass exchange remove relative kinetic energy at the rate

$$
Fw + (G+S)w^2/2 .
$$

The part that stirs the diffuse phase is $Q=\eta_d Fw+\eta_s S w^2/2$. Set $\eta_d$ with `fraction` and optionally override $\eta_s$ with `shed_fraction`. For the default cloud coefficients at density contrast 100 and zero initial turbulence, shedding releases **16 times** the drag power. A drag calibration alone leaves the larger term unconstrained.

Let $k=K/M_h$, $U=\sqrt{2k}$ and $H=C_\epsilon M_h U^3/L$ be the power dissipating into heat. With several classes, no spatial transport, no stellar forcing and no independent length growth,

$$
\dot K=\sum_i(Q_i-G_i k)-H,\qquad
\frac{d(KL)}{dt}=\sum_i(\lambda R_i Q_i-L G_i k)-L H.
$$

The injection length is $\lambda R$ with `length` $\lambda=1$ by default. Condensed mass loses its share of both inventories. Its random motion is radiated in the layer, as is the loss of directed motion on capture. With thermal enthalpies per unit mass $h_h,h_c$ the escaping power is

$$
\sum_i G_i(h_h-h_{c,i}+w_i^2/2+k).
$$

The remaining hot kinetic losses heat the diffuse gas. By default thermal pressure sets the cloud density and mixed cooling time. Passing `confinement=True` to `exchange_cells` adds turbulent support to the confining pressure. The mixed cooling time still uses the thermal state. Diffuse gas dynamics includes isotropic turbulent pressure $2\rho k/3$. The layer counts the incoming random kinetic energy once and neglects extra turbulent pressure work at the surface. Check this approximation when $K$ approaches the thermal energy.

The [exchange step](../rincewind/cloud_sources.py) uses the same finite-step donor velocities for impulse work and radiation. In a nearly comoving class, recoil from other classes can reverse the slip. Stored energy is bounded by the positive hot kinetic loss of that class. The ledger reports `wake_energy` and `dropout`. Dropout is already included in `radiation`. Dissipation redistributes energy inside the hot phase. Never add the change in $K$ to the total energy a second time.

Radial heat transport redistributes energy between **diffuse** cells and vanishes for uniform thermal conditions. Cloud condensation removes donor enthalpy **within** a cell. A second surface heat flux for this same entrainment would double count the loss. This separation requires that the cloud inventory and the resolved cold gas represent distinct material.

## Does stirring favor growth?

The compact-cloud model samples a Kolmogorov spectrum down to the cloud radius. With shear coefficient $a=f_{\rm turb}$ and `entrainment` $b=0.5$, put

$$
u_R=U\min[1,(R/L)^{1/3}], \qquad
v_m=\sqrt{a^2 w^2+b^2 u_R^2},\qquad \xi=\frac{R}{v_m t_{\rm cool,mix}} .
$$

This replaces the shear mixing frequency by $v_m/R$. The crushing time and coherent drag still use the mean slip. With equal FB22 area factors, $G/S=\xi^p$ where $p=1/2$ below $\xi=1$ and $1/4$ above it. When both speeds vanish, both rates vanish. At fixed geometry and cooling,

$$
\frac{d(G-S)}{d\ln v_m}=(1-p)G-S.
$$

More stirring increases *both* gross rates. It enhances net growth only for $\xi>(4/3)^4\simeq3.16$. For evolving clouds the instantaneous sign can change repeatedly. A law that computes its own interface speed from the bulk rms can bypass the `entrainment` coefficient. Use FB22 for these comparisons.

### Number of clouds and thermal pressure

Suppose a monodisperse population maintains its slip and $L=R$. Let $f=M_c/(\chi M_h)$ be the cloud to diffuse volume ratio, $\chi=\rho_c/\rho_h$, $z=U/|w|$ and $y=\sqrt{a^2+b^2z^2}$. Since $\dot M_h=S-G$, the specific energy obeys $M_h\dot k=Q-Sk-H$. In local balance,

$$
C_\epsilon z^3 = f\left[\frac{3 c_{\rm drag}\eta_d}{8}
+\frac{3 f_{\rm mix}\sqrt\chi}{2}y(\eta_s-z^2)\right].
$$

With thermal confinement and equal area factors, the critical individual mass for instantaneous growth is $4\pi\rho_c(|w| y t_{\rm cool,mix})^3/3$. At fixed $f$ and phase temperatures, optically thin two-body cooling gives $t_{\rm cool,mix}\propto P^{-1}$ and the critical mass scales as $|w|^3/P^2$. At fixed cloud number density $n$ substitute $f=4\pi n R^3/3$ in the balance.

With the default coefficients and $\chi=100$, the equilibrium critical mass rises by factors of 1.51 at $f=10^{-3}$ and 4.45 at $f=10^{-2}$ compared with shear alone. With only drag powering the eddies these factors fall to 1.06 and 1.27. **A freely slowing wind may never reach this balance.** In a closed two-phase box the initial relative kinetic energy is $M_h M_c w^2/[2(M_h+M_c)]$.

### When do clouds miss the wake?

An isolated cloud may preferentially sample its own wake. To estimate whether *other* clouds see it, take straight, randomly placed wakes of radius $R=L$. For point targets the expected intercept count in one energy-loss time is $N_w=n\pi R^2 |w| L/(2 C_\epsilon U)$. With the defaults, $N_w bU/(a|w|)=1.5 f$. In dilute gas where stirring rivals shear, narrow wakes rarely overlap. A uniform bath would require wake spreading or another source of eddies.

**Clustering the same eddy energy can reverse the predicted mass change.** Take randomly placed, comoving targets at fixed density, thermal pressure, $R$ and $L$. If a fraction $c$ lies in wakes containing all the energy, the speeds inside increase by $1/\sqrt c$. Outside, both transfers vanish. Write $\xi$ and $S$ for the uniform-bath values. The mean stripping rate becomes $\sqrt{c}\,S$. With equal area factors, the ratio of mean condensation to mean stripping is $(\sqrt c\,\xi)^p$, choosing the branch at $\sqrt c\,\xi=1$. At $\xi=4$ this ratio is 1.41 for complete coverage and 0.63 for 1% coverage. The [three-box test](../tests/test_feedback_box.py) verifies both results.

More generally, at fixed slip, cloud properties and $L$, both gross rates are concave functions of $k$. Using its mean for every cloud thus gives an upper bound on each gross rate for a randomly sampled population. It can overestimate or underestimate their difference. A measurement of $K$ alone cannot determine the sign of the net transfer.

## When can a shrinking cloud recover?

Consider a trace population moving with the gas. Start with $R_0\le L$, zero mean slip and a finite pulse of turbulence. Keep $L$ fixed and make the pulse weak enough that dissipation hardly changes the pressure. In this limit the density contrast and mixed cooling time are constant. With no further forcing,

$$
t_d=\frac{L}{C_\epsilon U_0},\qquad A=1+t/t_d,\qquad U=U_0/A.
$$

For equal area factors and fixed cloud count, $y=(M_c/M_{c,0})^{2/9}=(R/R_0)^{2/3}$. While $R\le L$, the mass equation reduces to

$$
\frac{dy}{d\ln A}=B\left[(\xi_0 A y)^p-1\right],\qquad
B=\frac{2f_{\rm mix} b}{3 C_\epsilon\sqrt\chi}\left(\frac{L}{R_0}\right)^{2/3}.
$$

Growth resumes at $\xi_0 A y=1$. For a chosen minimum surviving mass fraction $d$, integrate backward from $y=d^{2/9}$, using $\ln(\xi_0 A)$ as time. Start at $-\ln y$ and stop at $y=1$. The final time gives $\ln\xi_0$ at the threshold.

For $L/R_0=40$, $\chi=100$ and default coefficients, retaining 10% requires $\xi_0\gtrsim0.220$. The solver removes clouds at 1% remaining mass by default. The 10% test is a separate diagnostic. The marginal cloud reaches its minimum at $6.60t_d$. For indefinitely maintained turbulence the threshold is 1. This distinction is testable by turning off the forcing in a turbulent wind tunnel. The reduction applies to an inherited pulse. In a wind the flow, fresh driving, pressure and the cloud size distribution evolve together.

## Evidence and limits

The [box tests](../tests/test_feedback_box.py) compare the finite-step transfers with an independent integration of the recoil, thermal and turbulent energy equations. Halving the step from 256 to 512 intervals reduces the largest endpoint error from 0.033% to 0.0079%. In a separate test two equal counterstreams stir a third class with exactly zero mean slip. Its mass increases by 40.35% in one initial crushing time of the moving clouds and stays constant when stirring is disabled. The stored energy grows from zero, so the growth rate of the comoving clouds starts as $t^{3/8}$. Halving the step changes their final mass by less than 0.01% here. These tests check the equations.

- [Ghosh et al., Eq. 5](https://arxiv.org/html/2510.03552v1#S3.SS1) found an approximate survival threshold with imposed turbulence. For their $L/R=40$, $\chi=100$ and our $a=0.1$, matching their coefficient 0.6 would give $b=40^{1/3}/(0.6\sqrt{100})\simeq0.57$ if the cooling times agree. They measured survival and found stretched tails. Agreement with an initial growth boundary would leave time histories and wake efficiencies untested.
- [Birnboim & Dekel, §4.2](https://arxiv.org/pdf/1008.1060#page=13) estimated turbulence from clump drag in clusters. [Kriebitzsch & Rzehak, §3.3](https://www.mdpi.com/2311-5521/1/3/29) added drag power to evolved turbulence in bubbly flows. [Skevington & Dorrell, §3](https://arxiv.org/html/2411.19675v2#S3) related production to drag and entrainment in gravity currents. The experiment here follows that energy into later radiative exchange among cloud populations.
- Adding variances assumes direct shear and the shared eddies are uncorrelated. For a stringent test, measure the eddy speed near cloud surfaces as well as in the diffuse volume. Tag stripped material to track its return to dense gas, as in [Abruzzo et al., Fig. 11](https://arxiv.org/pdf/2101.10344v1#page=14). Vary the initial depth of the population at fixed cloud size and filling fraction, as in [Hidalgo-Pineda et al., Table 1](https://doi.org/10.1093/mnras/stag539).
- A single energy-weighted length cannot represent widely separated injection scales. For example, adding 1% energy at $100L$ cuts the inferred velocity variance at $R\le L$ by 36%. Intermittency, anisotropy, cloud collisions, correlated shielding and extended tails can all affect the exchange. Do not infer a unique cloud size or a calibrated survival probability from this model.
