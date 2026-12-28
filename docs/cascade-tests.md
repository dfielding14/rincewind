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

Even if all the input is available for stirring, $f_0=1/2$ needs $L_0\geq0.576R$ when $C_D=0.5$. Here $L_0$ is the **evolved** central length. For positive $\eta$ and $C_D$ the second equation gives $L_d/L_0=1-f_0/(5\eta)-(C_L/2C_D)(1-f_0/\eta)$. For local dispersion $\sigma$ and temperature $T$ in kelvins, $f=\sigma^2/[\sigma^2+k_{\rm B}T/(\mu m_p)]$ with mean particle mass $\mu m_p$. The central bound applies to this local pressure fraction. It cannot be inferred from an unresolved line width alone.

These estimates take `ejecta_drag=0.`. With [local mixing of new ejecta](cascade.md#do-new-ejecta-share-the-velocity-of-an-eddy) at efficiency $m$ and mass rate $q_M$ per volume, subtract $m q_M k$ and $m q_M k L$ from the two source terms. At the center $q_M=\rho_0\theta_0$. The required power becomes

$$ \eta=(1+3m/5) f_0+1.629626\,C_D(R/L_0)f_0^{3/2}. $$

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

## When stars and wakes drive different scales

**The choice of eddy sizes can reverse the sign of the net cloud mass change.** This example deliberately probes the transition between growth and loss. Use the [executable comparison](../tests/test_dual_stirred.py) with the spherical wind and cloud geometry above. Set $\eta=0.3$, $L_d/R=0.1$, $C_D=0.5$, $C_L=1/3$, $A=0.00085$ and turn off radial diffusion. Change only `separate_wakes` in `Cascade`.

![Cold mass gain or loss and diffuse gas dispersion in a wind with stars and wakes](figures/cascade-scales.png)

At $8.75R$ the wind with one length carries **6.41% more** cold mass than the cold source supplies. The wind with separate wakes carries **5.52% less**. An independent steady integration gives a 6.49% gain and a 5.36% loss. Use the two steady moment equations above for each population, depositing all wake power into the second. Both winds lose mass in the inner flow, then recover some farther out as the cooling time becomes shorter relative to the mixing time. The steady flows first recover the launch rate at $7.81R$ with one length and $9.70R$ with two. The effect here is a delay in recovery.

Lines show the steady solution and symbols show the wind after 20 crossing times at 2,048 cells. The table gives escaping cold mass rates from the last two crossing times, divided by the stellar mass rate. The injected cold rate is 0.20. In both winds the Mach number beyond $2R$ exceeds 3 and the cold volume fraction stays below 0.54%.

| Cells | One length | Separate wakes |
|---:|---:|---:|
| 256 | 0.21114 | 0.18611 |
| 512 | 0.21225 | 0.18789 |
| 1,024 | 0.21265 | 0.18863 |
| 2,048 | 0.21281 | 0.18897 |
| Steady | 0.21297 | 0.18927 |

The dotted curve adjusts the single length to preserve velocity variance on scales smaller than both driving lengths. In this steady calculation the second moment from the cloud launch radius onward is $K L^{-2/3}$. The escaping rate is $0.1800\dot M_\star$. This prescription still damps all eddies at one rate and erases long-lived stellar turbulence particularly rapidly.

### Why the length matters

The pressure and velocity dispersion depend on $k=\sum_j k_j$. With [two independent populations](cascade.md#if-stellar-eddies-are-larger-than-wakes), the rms speed at cloud radius $R_c$ and the decay rate per hot mass are

$$
u_c^2 = \sum_j 2 k_j \min[1,(R_c/L_j)^{2/3}],\qquad
\epsilon=\sum_j C_D(2k_j)^{3/2}/L_j .
$$

For $R_c$ below both scales, replacing the two lengths by $L=\sum_j k_j L_j/k$ gives a smaller or equal $u_c$ at fixed energies. This follows from convexity of $L^{-2/3}$. Even at equal lengths, independent and combined decay differ because $(2k)^{3/2}$ is nonlinear. If the lengths differ by a factor of 100, just $1/(1+100^{2/3})=4.44\%$ of the energy in short eddies supplies half of the combined dissipation of the two independent cascades.

![Turbulent energy and cloud-scale velocity through the cloud launch region](figures/cascade-launch.png)

Near the launch zone, the flow with separate eddies has **less turbulent energy but faster mixing**. At $2.25R$ the two steady specific energies in units of $v_*^2$ are 0.012 and 0.014. Their lengths are $0.399R$ and $0.00885R$. Collapsing that state to one energy-weighted length gives only **48% of the cloud-scale speed** (dotted curve) and **12% of the decay rate**. Evolving the wind with one length changes the state itself.

With 2,048 cells the mean absolute relative errors over $2.25R$ to $8.75R$ in the two energies, two lengths and $u_c$ are 0.14%, 0.15%, 0.19%, 0.36% and 0.04%, respectively. With only one source of eddies active, both prescriptions agree to within $3\times10^{-13}$ of the peak value of each field on a 512-cell grid. The two populations omit interactions between cascades. Agreement with their steady equations tests the numerical treatment of this assumption.

At the end of the two-scale run, direct stellar stirring supplies 30% of the stellar power to eddies. Drag and shedding convert relative kinetic energy into wakes at a rate equal to 2.95% of the stellar power. Dissipation returns 21.06% of the stellar power to heat. Work drains 11.54%, condensation drains 0.30% and 0.046% leaves the grid as turbulent energy. Work includes numerical mixing. The gas-plus-cloud and turbulent energy budgets close within $2\times10^{-14}$ of their respective cumulative inputs in both winds.

### When does the sign change persist?

![Gain or loss in cold mass for three choices of stellar length and confining pressure, with and without radial mixing](figures/cascade-confinement.png)

Each line joins a pair of 512-cell winds. Solid symbols enable radial mixing with $C_{\rm mix}=0.33$. The two cases at $L_d=0.2R$ use $A=0.00084$. This puts both pressure prescriptions near the transition. They use `confinement=False` or `True` to set cloud density by thermal or total pressure, respectively.

- At $L_d=0.1R$, radial mixing removes the sign change. With mixing at 1,024 cells the escaping rates are 0.19882 and 0.17809. At 2,048 cells they are 0.19844 and 0.17797, losses of 0.78% and 11.02% of the cold input.
- At $L_d=0.2R$ and thermal confinement, the sign change persists with radial mixing. With total pressure confinement and mixing, both winds lose cold mass.
- Turning off eddy stirring of the clouds with `Wake(entrainment=0)` in the original $L_d=0.1R$ example gives 0.25859 and 0.24788 at 512 cells without radial mixing. Both winds gain mass. The different dissipation rates still affect the flow.

## A stirred upstream wind

These runs use instantaneous radial diffusion. For an alternative that accounts for the time taken by an eddy to carry heat, see the [flux relaxation tests](flux-memory.md#measure-the-upstream-response).

In a supersonic outflow with no eddies upstream of a cloud source, the turbulent heat and energy fluxes across an aligned source edge vanish. Once the **stars** stir the upstream gas, the restriction based on the smaller neighbor speed no longer insulates the boundary. In the steady, constant-coefficient advection–diffusion equation, a small disturbance applied at $r_c$ decays upstream as $\exp[(r-r_c)v/D]$. A speed cap on the *magnitude* of the flux leaves this small-amplitude behavior intact.

Compare winds with and without clouds at the same stellar stirring, radial diffusivity and $A=0.0015$. The cloud injection still starts at $2R$. Use the high-stirring parameters of the pressure test above and a cold rate of $0.05\dot M_\star$ to keep the clouds dilute. At $20R/v_*$ the gas Mach number based on total stress exceeds 1.6 from $1.25R$ through the outer boundary.

![Changes in pressure and dispersion ahead of the cloud injection boundary, with radial transport enabled and disabled](figures/cascade-upstream.png)

With one length and $C_{\rm mix}=0.33$, the nominal $D/v$ at $2R$ is $0.126R$. At $r<1.75R$ the largest thermal pressure change caused by adding clouds is 0.072%, 0.085%, 0.095% and 0.102% at 256, 512, 1,024 and 2,048 cells. Nearly halving the Courant number gives 0.096% at 1,024 cells. Without radial transport the corresponding change falls from 0.053% at 256 cells to 0.003% at 1,024 cells. Both diffusive energy fluxes at the cloud launch edge still point outward. Adding clouds **reduces** these outward fluxes. The changes are 0.04% and 0.10% of the stellar power for heat and turbulent energy, respectively. The length approaches the local radius in this test, straining the assumption of isotropic local mixing. Keep radial mixing off when strict upstream isolation matters.

With `separate_wakes=True`, the wake energy is exactly zero at $r<2R$. The stellar heat and energy fluxes still cross that boundary. At $r<1.75R$ the largest thermal pressure change is 0.064%, 0.074% and 0.080% at 512, 1,024 and 2,048 cells. In the last upstream cell of the finest grid it reaches 0.69%, compared to 0.55% with one scale. Separating the sources protects the wake inventory. It cannot prevent an upstream response of the stellar eddies.

A different control isolates the change caused by storing energy in wakes. Use the $L_d=0.1R$, $\eta=0.3$ two-scale wind near marginal cooling with $C_{\rm mix}=0.33$. Keep the same cloud source and entrainment in the control, setting only `Wake(fraction=0)`.

![Decay of an upstream disturbance in stellar eddies and opposing changes in the two energy fluxes](figures/cascade-edge.png)

At 2,048 cells $\sigma$ increases by 1.89% and $T$ drops by 0.26% in the last upstream cell when wakes draw power. Total pressure increases by only 0.0023%. The dispersion disturbance falls by a factor $e$ over $0.0124R$, close to $D/v=0.0121R$ at launch. The turbulent energy flux there points **inward** with 0.027% of the stellar power. Heat flows outward with 0.071%. The right panel shows the changes from the control. The sum of the two fluxes changes by only $-5.9\times10^{-6}$ times the stellar power. The heat and stellar eddies can both transmit an upstream disturbance even when changes in their fluxes nearly cancel and the wake inventory upstream remains zero.

## What happens at a shock?

A cooling inflow with an expanding wind tests the shock guard separately from the quiet-gas restriction. Use `bubble(10., 30., 8., n=512, end=2., frames=10, turbulence=Cascade(fraction=.1, length=.1, decay=.5, mixing=.1))` with the [default cooling curve and halo](physics.md). A reverse shock propagates through gas stirred by the stars. Both sides of this shock have turbulent energy.

![Signed heat and turbulent energy powers at the reverse shock, with the local guard enabled and disabled for one trial step](figures/cascade-shock.png)

For each saved state, take a trial mixing step lasting 0.175 times the shortest sound plus advection crossing time. Change only the local shock veto. At $t=1.2$ the flux bound alone allows inward heat power of 1.14% of the stellar power at the reverse shock. Turbulent energy also flows inward. With the veto both powers vanish there. The trial steps use identical starting states. A wind evolved without the guard could have different profiles.

In the guarded runs, integrate the **absolute** transfers across independently detected jumps after each accepted half-step. Both energy channels are exactly zero at the forward and reverse shocks for 128, 256 and 512 cells. At 512 cells the forward jump could be identified for 1.93 out of two time units and the reverse jump for 1.35. Undetected intervals are excluded. This test does not guarantee that the veto detects every shock.

## Does the cold shell converge?

Repeat the cooling-inflow example with `moving_budgets=True`. Vary the grid, the number of cells targeted in the shell and the turbulence model. Compare cumulative radiation at $t=2$ to an otherwise matched wind-off control. Divide this excess by the mechanical energy injected. The cold ambient mass is measured within the dense, thermally cold band around the compression peak. Some gas arrived already cold.

![Excess radiation and retained cold ambient mass in five cooling-flow models with default and refined shell meshes](figures/cascade-shell.png)

The upper panels use the tracer-following mesh. Below, `shell_cells=12` asks the mesh to resolve the cold shell. The RT models use the [Rayleigh–Taylor prescription](turbulence-models.md) with either `turbulence=True` or `Turbulence(length_growth=1.)`. The stellar models use `Cascade` as in the shock test, with `mixing=0` or `0.1`. These prescribe different drivers of turbulence. The right panels divide the cold ambient mass by the mass the unperturbed inflow would supply over two time units.

With 1,024 cells and shell refinement, adding radial transport to the stellar model reduces excess radiation from 17.36% to 10.49% of mechanical input. At the end, eddies carry 4.50% of the internal energy in the stellar source and 29.4% in compressed, cold gas. Numerical pressure limiting transferred 0.31% of cumulative stellar stirring to heat. Thermal pressure must be used for the cold-gas criterion.

**The shell results depend on resolution.** With shell refinement and stellar mixing, excess radiation rises through 7.22%, 9.15%, 10.26% and 10.49% at 128, 256, 512 and 1,024 cells. The cold band occupies 0, 16, 19 and 18 cells. Its ambient mass rises from zero to 60.68, 75.41 and 77.16 in code units. At 512 cells, doubling the target to 24 gives 10.21% and 75.86. The local RT model gives 10.61% excess radiation at 1,024 cells. The difference between local RT and stellar mixing is smaller than the last change with grid resolution for stellar mixing alone.

The 128–512 cell runs included an extra measurement of transfer at shocks. Repeating the 512-cell stellar mixing run without this measurement gives 10.28% and 74.12. Small changes in numerical evaluation can affect the shell mass. The 1,024-cell runs use the public driver directly.

The ranking can even change with time on an underresolved grid. With 256 cells on the tracer mesh the stellar model gives 9.56% excess radiation with mixing and 11.21% without mixing at $t=2$. At $t=4$ it gives 17.43% with mixing and 9.73% without.
