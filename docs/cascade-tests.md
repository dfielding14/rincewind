[Manual](README.md) · [Turbulent pressure and line widths](cascade.md)

# Tests of stellar stirring and cloud wakes

Use the [energy and length model](cascade.md) for the following tests. First check the pressure share a stellar source can sustain. Then place clouds in the supersonic wind and measure the escaping mass.

## Central pressure and the wind at large radius

In the uniformly powered adiabatic sphere let $J=\rho k$, $H=\rho kL$, and $q_E$ be stellar power per volume. The steady moment equations are

$$
\begin{aligned}
vJ'+\tfrac53\theta J &= \eta q_E-\rho C_D u^3/L,\\
vH'+\tfrac43\theta H &= \eta q_E L_d+\rho(C_L-2C_D)ku .
\end{aligned}
$$

Mass dilution alone leaves both moments unchanged. The regular central divergence is $\theta_0=3(2/9)^{9/14}v_*/R$, with sonic speed $v_*=\sqrt{\dot E/(2\dot M)}$. Write $f=P_k/P$. Since $k_0=(6/5)f_0 v_*^2$, energy balance requires

$$
\boxed{\eta=f_0+1.629626\,C_D(R/L_0) f_0^{3/2}.}
$$

Even if all the input is available for stirring, $f_0=1/2$ needs $L_0\geq0.576R$ when $C_D=0.5$. Here $L_0$ is the **evolved** central length. For positive $\eta$ and $C_D$ the second equation gives $L_d/L_0=1-f_0/(5\eta)-(C_L/2C_D)(1-f_0/\eta)$. This bound applies to a local pressure fraction. It cannot be inferred from an unresolved line width alone.

Outside the source the elapsed time for decay in an expanding parcel becomes

$$
\tau(r)=\int_R^r(\rho/\rho_*)^{2/3}\frac{dr}{v}
\ \longrightarrow\ 1.080726\,\frac{R}{v_*}.
$$

For $b=C_D+C_L>0$, $f(r)=f_*[1+b u_*\tau(r)/L_*]^{-2C_D/b}$. Stars denote values at the sonic surface. Even though $k$ vanishes at large radius, the **fraction** of turbulent pressure approaches a positive limit if $f_*>0$. This assumes free expansion of $L$, no cooling and no new stirring.

## Accuracy tests

The [steady wind test](../tests/test_cc85.py) evolves an initially thermal wind and compares the resulting $k$ and $L$ to the steady solution. For the [pressure and length curves](cascade.md#start-with-a-steady-wind), the stationary spherical mesh spans $10^{-4}R$ to $10R$. The calculation runs to $18R/v_*$. The table gives the mean absolute relative errors for $\eta=0.872$, $L_d/R=0.5$, $C_D=0.5$, $C_L=1/3$. Each cell counts equally.

| Cells | $k$ inside $R$ | $P_{\rm th}$ from $1.1R$ to $9R$ | Peak $P_k/P$ |
|---:|---:|---:|---:|
| 128 | 2.74% | 16.26% | 0.518 |
| 256 | 1.09% | 7.54% | 0.532 |
| 512 | 0.43% | 3.61% | 0.545 |
| 1,024 | 0.17% | 1.74% | 0.554 |
| 2,048 | 0.07% | 0.84% | 0.558 |
| Steady | | | 0.560 |

The sharp sonic peak and downstream temperature require finer grids than the inner turbulent speed. In the three cases plotted, global total and turbulent energy balances closed within $5\times10^{-15}$ of their respective injected energies at all five resolutions. The explicit pressure limiter was inactive.

A separate planar test followed stationary and moving shocks of Mach 1.5, 3, 10 and 25, with 5% upstream turbulent pressure. The largest downstream fractional error in the adiabatic compression law for $k$ at the measured density was $1.35\times10^{-4}$ at 512 cells. It changed little between 256 and 512 cells.

Translating a square pulse of turbulence one quarter of a periodic domain converted 5.70%, 3.65%, 2.33% and 1.48% of its energy into heat at 64, 128, 256 and 512 cells. Advection of the nonlinear pressure invariant loses turbulent energy when a sharp interface is smeared. The work budget includes this effect.

## Can wake stirring change the sign of cloud growth?

Yes, in a spherical wind with the default cloud law. Use the [executable test](../tests/test_stirred.py) for the geometry, rates and units. Set `mixing=0` to compare with a steady solution. The stars drive no turbulence. Cloud injection between $2R$ and $2.25R$ adds 0.2 times the stellar mass rate. The only change between rows below is $A$ in the diffuse and mixed gas cooling law $\Lambda(T)=A T^{-0.7}$, cut off at the cloud temperature. The first three results are escaping cold mass rates at $8.75R$ divided by the stellar mass rate. They use 1,024 cells and average the face flux over $9<t v_*/R<10$.

| $A$ | No wakes | `Wake(entrainment=0)` | `Wake()` | Effect of stirring | Steady effect |
|---:|---:|---:|---:|---:|---:|
| 0.0008 | 0.20765 | 0.21071 | 0.18174 | −13.75% | −13.65% |
| 0.0015 | 0.46170 | 0.46501 | 0.47003 | +1.08% | +0.97% |
| 0.0018 | 0.53672 | 0.53955 | 0.57335 | +6.26% | +6.15% |

![Mixing speed, cooling efficiency, cold mass flux and its response to stirring in three cooling regimes](figures/cascade-cooling.png)

An increase in mixing speed (a) changes the ratio of mixing to cooling time (b) and the cold mass flux (c). Panel (d) compares the two wake columns. The annulus is shaded. Symbols sample the time-dependent solution and lines show the steady flow.

To see why the effect changes sign, write $\lambda=1/t_{\rm mix}$, $\xi=t_{\rm mix}/t_{\rm cool}$. At equal area factors the net growth is proportional to $\lambda(\xi^\alpha-1)$, with $\alpha=1/2$ below $\xi=1$ and $1/4$ above. At fixed gas state and cloud geometry, increasing $\lambda$ helps only when $(1-\alpha)\xi^\alpha>1$, or $\xi>(4/3)^4\simeq3.16$. There is a range $1<\xi<3.16$ where the cloud grows and stronger stirring **reduces** its growth. In the slowest cooling case the flow crosses $\xi=3.16$ at $5.64R$. In the fastest it crosses at $2.67R$. The integrated response also depends on changes to the slip, pressure and cloud mass.

The steady comparison integrates hot mass, momentum and energy fluxes and cold mass and momentum fluxes along the supersonic branch. An independent way to include work is to define $F=r^2\rho v$, $a=(r^2v)^{1/3}$, and solve

$$
(Fka^2)'=a^2(J-D),\qquad
(FkLa)'=a(J L_{\rm wake}-D L + r^2\rho k C_L u).
$$

Here $J$ is wake power and $D$ is energy lost from eddies to heat and condensation, both per radius and solid angle. Both fluxes vanish at $2R$. For the middle row with stirring, doubling the grid from 128 to 2,048 cells gives escaping rates 0.47469, 0.47305, 0.47127, 0.47003 and 0.46934, approaching the steady value 0.46862. Mean dispersion error outside the launch zone falls from 3.74% to 0.25%.

At 1,024 cells the wakes in that run receive 2.49% of the stellar power and dissipate 2.34% as heat. The peak $P_k/P$ is 2.64%. In the steady calculation shedding supplies 97.6% of the wake power. This result is sensitive to `shed_fraction`. Single-velocity averaging of the cold stream also costs 1.29% of the stellar power, including the adjustment of fresh clouds to the moving stream. The largest cloud filling factor across the three cases is 4.43%.

![Predicted velocity dispersion, turbulent pressure, driving length and change in cold flux for different sources and rates of decay](figures/cascade-wake.png)

These comparisons use $A=0.0015$. In (d) the reference is now the wind with **no wake**. Setting `shed_fraction=0` lowers the peak dispersion from $0.065 v_*$ to $0.017 v_*$. Keeping both energy sources and changing `decay=0.5, growth=1` raises the peak to $0.101 v_*$. The growing scales in (c) exceed the size of the clouds that produced them. These choices of efficiency and decay are hypotheses.

With `mixing=0.33`, the escaping rate changes by less than 0.001% at 1,024 cells. Both $K$ and cold mass are exactly zero inside the aligned injection boundary at $2R$. Gas variables exhibit small upstream changes. The largest final relative difference in hot density, velocity or thermal pressure from the cloud-only control is $1.1\times10^{-5}$ inside $2R$ and below $6\times10^{-14}$ inside $1.75R$.
