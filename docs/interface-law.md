[Cloud laws](cloud-laws.md) · [Local state](cloud-api.md) · [Tests](../tests/test_interface_law.py)

# Cloud growth in a turbulent wind

Can a cloud keep growing after it reaches the mean wind speed? How much of the stripped gas cools and rejoins the cloud? Two optional [laws](../rincewind/cloud_laws.py) isolate these questions.

| Law | Model |
| --- | --- |
| `turbulent-interface` | Use the ambient turbulent speed in [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41) growth and stripping. Recovers FB22 in a laminar wind. |
| `mixing-parcel` | Use the same speed. Estimate how much hot and cold gas enters the layer and the probability that a mixed parcel cools before it escapes. |

```python
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds

clouds = Clouds(.002, .3, 1.e-7, .0025, law=MixingParcel(mach=.3))
```

`mach` sets a **floor** on the 3D rms turbulent Mach number of the hot phase. Leave it at zero when a turbulent energy is supplied. It imposes no pressure or energy source. For local estimates, `rates(q, C, clouds, None, fields=lambda s: dict(sigma=u, inv_cool=1/t))` accepts the rms speed `u` and mixed-gas cooling time `t` in solver units. Pass scalars or arrays with one value per cell. Use `inv_cool=0.` to disable condensation. The [temperature and occupancy masks](cloud-api.md) still apply.

Try a comoving cloud 1,000 times denser than the wind. Set the turbulent speed to half the hot sound speed and the cooling time to a tenth of the crushing time based on that speed.

```python
import numpy as np
from rincewind.clouds import Clouds, rates

mass = 4*np.pi/3 * 1000.               # unit radius
q = np.array([[1., 0., .6]])           # hot density, speed, thermal pressure
C = np.array([[mass, 0., .0015*mass, 0., 1.]])  # one stationary cloud
tcc = np.sqrt(1000.)/.5
for law in ("turbulent-interface", "mixing-parcel"):
    cloud = Clouds(0., 0., mass, .0006, law=law)
    r = rates(q, C, cloud, None,
              fields=lambda s: dict(sigma=.5, inv_cool=1./(.1*tcc)))
    print(law, float(r.grow[0]/r.loss[0]))
```

The ratios are 1.17 and 0.30. The interface law adds cold mass and the parcel law removes it. Both have zero mean ram force.

## Shear, turbulence and crushing

Let $M$ be cloud mass summed over $N$ spheres of radius $R$, $w=v_h-v_c$, $\chi=\rho_c/\rho_h$, and $\sigma$ the larger of the local 3D rms speed and `mach` times the hot sound speed. Define

$$
U=\sqrt{w^2+(\sigma/e)^2},\qquad
t_{\rm cc,*}=\frac{\sqrt\chi R}{U},\qquad
v_t=f_{\rm turb}U,\qquad
t_e=\frac{R}{v_t},\qquad D=\frac{t_e}{t_{\rm cool,m}}.
$$

[Ghosh et al. (2026), Eq. 5](https://doi.org/10.1093/mnras/stag1018) used $t_{\rm cc,*}$ with $e\simeq0.6$ to describe survival in turbulent winds. Their coefficient is `efficiency` here. Smaller values weight turbulence more strongly. They drove motions at $40R_0$ and used the rms speed at the driving scale. Extrapolation to a very different eddy size is uncertain. For specific turbulent energy $k$, use $\sigma=\sqrt{2k}$. Both laws rebuild the mixing rate from slip and ambient speed, ignoring any externally supplied `inv_mix` so the same turbulence enters just once.

At zero slip, turbulent exchange continues while the mean ram force vanishes. When both speeds vanish, or `f_turb=0`, both mass rates vanish. See [Dutta25](cloud-laws.md#condensation-after-entrainment) for a cooling-driven inflow at rest. The usual `rates` diagnostics `tcc` and `xi` retain their input definitions. To recover $D$ for either new law divide `s.inv_cool` by `clouds.law.mixing_rate(s, clouds)` where the denominator is positive.

In `turbulent-interface` the shell rates are

$$
L_0=\frac{3 f_{\rm mix}M}{\sqrt\chi\,t_e},\qquad
G_0=\frac{3 f_{\rm cool}M}{\sqrt\chi\,t_e}D^{a},
\qquad a=\begin{cases}1/2 & D<1,\\1/4 & D\ge1.\end{cases}
$$

Equal area factors give growth for $t_{\rm cool,m}<t_e$. This is the Ghosh boundary when $f_{\rm turb}\sqrt\chi=1$, including their $\chi=100$ and our default $f_{\rm turb}=0.1$. The substitution in the two **gross** rates is a modeling choice. The measured survival boundary alone cannot determine either rate.

## Which gas changes phase?

`MixingParcel` is a proposed closure. Let $H$ and $C$ be hot and cold mass entering the layer per time. Mixing ideal gases with the same $\gamma$ to specific enthalpy $h_m=\sqrt{h_hh_c}$ requires

$$
\frac{C}{H}=\frac{h_h-h_m}{h_m-h_c}=\sqrt{\theta},\qquad
\theta=\frac{T_h}{T_c}.
$$

Here $T=P_{\rm thermal}/\rho$ and $h=\gamma T/(\gamma-1)$. This estimate neglects kinetic heat in the parcel temperature. Take $A=4\pi N R^2$ and set

$$
v_{\rm in}=v_t\max(1,D^{1/4}),\qquad
H=f_{\rm cool}A\rho_h v_{\rm in},\qquad
C=f_{\rm mix}A\rho_h\sqrt{\theta}\, v_{\rm in}.
$$

Keep `f_mix=f_cool` to preserve the enthalpy argument. Under thermal pressure balance $\theta=\chi$ and the laminar, adiabatic limit recovers FB22 stripping. The fast-cooling exponent comes from [radiative mixing layers](https://arxiv.org/abs/2003.08390) and [turbulent combustion scaling](https://arxiv.org/abs/2008.12302). Applying it to both incident fluxes is an assumption. The effective hot area scales with the sphere area, without the additional $\sqrt\chi$ tail enhancement in FB22. All comparisons here use this geometry with `stretch=0`. [Evolving the cloud surface area](cloud-area.md) scales $G$ and $L$ equally at fixed $R$.

Extra confinement increases cloud density, giving $\chi=\theta P_{\rm conf}/P_{\rm thermal,h}$. The radius, incident area, crushing time and ram force use this density contrast. The Mach number, parcel enthalpy ratio and mixed cooling time use the hot thermal pressure. The `Dutta25` cold-side cooling time uses the confining pressure. Supplied `inv_cool` and `inv_cold` override the respective internal-energy inverse times.

Model cooling and escape as competing processes with constant probabilities per unit time $1/t_{\rm cool,m}$ and $1/(b\,t_e)$, where $b$ is `residence`. The probability of cooling first and the resulting transfers are

$$
p=\frac{bD}{1+bD},\qquad G=pH,\qquad L=(1-p)C,\qquad
\frac{G}{L}=\frac{f_{\rm cool}}{f_{\rm mix}}\frac{bD}{\sqrt{\theta}}.
$$

The fluxes $pC$ and $(1-p)H$ return to their original phases. They contribute neither fresh donor momentum nor fresh donor tracer. The solver exchanges $G$ and $L$ separately, even when $G=L$. The cold mass changes at rate $G-L$ and its velocity at $(Gw+F_{\rm ram})/M$. There is no stored intermediate phase or explicit delay. Rapid changes in the wind during the residence time can invalidate this approximation. Although $G\le H$, the assumed $v_{\rm in}$ has no sonic upper bound as $t_{\rm cool,m}$ decreases.

## Numerical checks against cloud simulations

Use equal area factors of 2 and the other `Clouds` defaults. Each comparison holds the hot pressure, density, cooling time and turbulent speed fixed. Take the reported cooling-to-crushing time ratios as inputs. The wind experiment evolves one sphere, $R/R_0=(M/M_0)^{1/3}$, using the two equations for mass and velocity above.

| Comparison | FB22 | Turbulent interface | Mixed parcel |
| --- | ---: | ---: | ---: |
| [Ghosh et al., Table 1](https://doi.org/10.1093/mnras/stag1018), $\chi=100$, wind survival | 27/42 | 35/42 | 40/42 |
| [Gronke et al., Fig. 8](https://arxiv.org/pdf/2107.13012#page=6), $\chi=100$, box mass change | no exchange | 65/69 | 66/69 |
| [George et al., Fig. 1c](https://arxiv.org/pdf/2507.20962#page=2), $\chi=1000$, box mass change | no exchange | 25/33 | 32/33 |

![Cloud survival in a wind and mass change in two turbulent boxes](figures/cloud-survival.png)

Each curve predicts survival or growth below the line and destruction or loss above it. Symbols mark the simulations listed in the table. The dashed curve uses the turbulent interface law. The horizontal axis measures turbulence relative to wind speed on the left and hot sound speed in the other panels. Input coordinates in the boxes retain the authors' plotting offsets.

**Wind calibration.** Count a cloud as destroyed if its mass reaches $0.1M_0$ by $30t_{\rm cc,0}$, with $t_{\rm cc,0}=\sqrt\chi R_0/|w_0|$. The comparison uses the authors' survival labels and omits their one ambiguous run. We tried $b=3,5,10$, obtaining 38, 40 and 35 matches. At $b=5$, 25 of 26 survivors and 15 of 16 destroyed clouds are identified. Shortening the test to $10t_{\rm cc,0}$ gives 37 matches. Extending it to $60t_{\rm cc,0}$ preserves the scores in the table. Halving a midpoint step from $0.01$ to $0.005t_{\rm cc,0}$ preserves the scores, as does independent adaptive integration. These tests set the default $b=5$. They do not establish a universal escape time.

**Check the cooling convention.** Multiplying the input times by $\gamma=5/3$, as when replacing internal energy with enthalpy, changes the wind scores to 30, 40 and 37 in table order. The two turbulent laws switch places.

**Turbulent boxes.** Set $w=0$ and $t_{\rm cc,0}=\sqrt\chi R_0/\sigma$. Compare the sign of $G-L$ to the sign of the final mass change. For a fixed reservoir and count, growth increases $R$ and hence $D$, so the initial sign persists. The two critical ratios $t_{\rm cool,m}/t_{\rm cc,0}$ are $6/\sqrt\chi$ and $30/\chi$. At $\chi=1000$ these are 0.19 and 0.03. Near turbulent Mach 0.5 the simulated mass grows at 0.01 and falls at 0.1. The parcel law misses the destruction at the highest Mach number and ratio near 0.01. Neither boundary captures a Mach dependence at fixed ratio.

The box counts use marker positions and colors read from the published figures. Omit seven of 76 Gronke markers within the stated 0.1 dex plotting offset of either boundary. All 33 George markers are farther away. These independent simulations informed the model design. The counts include repeated setups and give no estimate of sampling error.

**Survival can conceal large rate errors.** At wind Mach 1.5 and $t_{\rm cool,m}/t_{\rm cc,0}=0.001$, [Ghosh et al., Fig. 2](https://arxiv.org/pdf/2510.03552v1#page=6) give $M/M_0\simeq3.3$ and $44$ after eight crushing times for turbulent Mach 0 and 0.67. The parcel predicts 3.6 and 6.6. The turbulent interface predicts 21 and about 1,160. Neither captures the measured response. Both calculations neglect the evolving wake area and the shape of the cooling curve away from the chosen mixed temperature. Check [fragmentation](pair-law.md), velocity, tracer purity and mixing radiation as well as cold mass. A survival label cannot validate the gross fluxes or the emitted luminosity.

**One cooling time can miss a delay.** [Abruzzo, Bryan & Fielding (2022), Figs. 14–16](https://arxiv.org/pdf/2101.10344v1#page=16) varied only the cooling curve below $T_m$ in four runs. At eight crushing times their dense mass ranges from about 0.63 to $1.61M_0$. The parcel law gives $1.53M_0$ in every case. An optional experiment is to supply the time to cool from $T_m$ to $T_c$ at fixed pressure,

$$
t_{\rm path}=\gamma\int_{T_c}^{T_m}t_{\rm cool}(T,P_h)\,d\ln T .
$$

Here $t_{\rm cool}$ uses internal energy. For their broken power laws, $t_{\rm cool}/t_{\rm cool,m}=\max(1/\eta,(T/T_m)^2)$ on this interval. Supplying `inv_cool=1/t_path` for $\eta=1,2,6,60$ yields $M/M_0=1.02,1.28,1.51,1.60$. The ordering improves, but the early mass loss is still underestimated. This substitution also changes the inflow speed and requires positive net cooling along the path. It can worsen predictions in slow-cooling winds.

**Test the donor assumption with a tracer.** In the fixed reservoir let $Z$ be the fraction of cold mass from the original cloud. Pristine wind inflow and well-mixed loss give $d(MZ)/dt=-LZ\le0$. Yet in [their FastRC-T4e4 run, Fig. 11](https://arxiv.org/pdf/2101.10344v1#page=14), $MZ/M_0$ rises from about 0.72 to 0.94 between 3.5 and 12.5 crushing times. Some original material re-enters the density selection. No adjustment of $G,L\ge0$ can recover this rise under those donor assumptions. In a coupled calculation the ambient gas can itself carry stripped tracer.
