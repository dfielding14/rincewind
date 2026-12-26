# Steady equations and priors

## Physical state

Adopt a spherical radial wind and one cold cloud population. The hot wind starts at its sonic point at the measured UV half-light radius $r_*=r_{50}$. Outside $r_*$, gravity is $-v_{\rm circ}^2/r$ and the hot gas cools. Clouds at $10^4$ K are injected uniformly per unit volume between $r_*$ and $4r_*/3$ at speed $u_0=30$ km/s. All clouds at one radius share one bulk velocity and one mass.

Write $H=\dot M_h/{\rm SFR}$, $C=\dot M_c/{\rm SFR}$, $v,u$ for their velocities and $\vartheta_i=k_B T_i/(0.62m_p)$ for temperature in velocity squared. With $\gamma=5/3$, define $B_i=v_i^2/2+5\vartheta_i/2$, the specific kinetic energy plus enthalpy. The hot momentum and energy fluxes per unit SFR are $P=H(v+\vartheta_h/v)$ and $E=HB_h$. The pressure term in $P$ matters. At launch $H=\eta_{h,0}$, $v=\sqrt{E/(2H)}$ and $\vartheta_h=3v^2/5$. The assumed hot input is $4.3\times10^{41}$ erg/s per solar mass formed per year.

Use primes for derivatives with respect to $\ln r$. Let $G,L,F$ be the local gross condensation, stripping and signed drag per unit SFR and per unit $\ln r$. For rates per cloud, multiply by $Cr/(mu)$ with $m$ the cloud mass. Write $A=\eta_{c,0}\,3(r/r_*)^3/[(4/3)^3-1]$ in the injection zone and zero outside. Then

$$
\begin{aligned}
H' &= L-G,                         &C' &= A+G-L,\\
P' &= H(2\vartheta_h-v_{\rm circ}^2)/v + Lu-Gv-F,
& (Cu)' &= Au_0+Gv-Lu+F-Cv_{\rm circ}^2/u,\\
E' &= -Hv_{\rm circ}^2-Q-GB_h+LB_c-uF ,\\
(H Z_h)' &= L Z_c-G Z_h,          &(C Z_c)' &= A Z_0+G Z_h-L Z_c .
\end{aligned}
$$
Here $Q$ is the hot radiative cooling loss in the same energy units. Net power per volume is $n_{H,h}^2[\Lambda_{\rm HHe}+Z_h\Lambda_Z]$ in the [Wiersma et al. tables](https://github.com/dfielding14/MultiphaseGalacticWind/tree/a5ca538309267d796578d8c8e9f67dfc87bfcda8/CoolingTables). Bilinear interpolation in $\log T$ and $\log n_H$ clamps at the table boundaries. The metallicities start at $Z_h=2$ and $Z_c=Z_0$ in solar units. Hydrogen has mass fraction 0.75.

Locally the cold kinetic energy balance implies a loss $A(u-u_0)^2/2$ when new clouds merge into the stream. Condensation radiates $G[5(\vartheta_h-\vartheta_c)/2+(v-u)^2/2]$. Stripping and drag heat the hot gas. The subgrid width in the likelihood has no independent energy reservoir or pressure term in this model.

## Exchange laws

For slip $w=v-u$, set $v_t=f_t|w|$, $f_t=0.1$ and $C_D=0.5$. Pressure balance gives the density contrast $\chi=T_h/T_c$ and interior density $\rho_i=\chi\rho_h$. The cloud number flux is the cumulative mass injected per unit time divided by the launch mass. Its ratio with the instantaneous cold mass flux determines the cloud mass $m$. The cloud radius is $R_c=[3m/(4\pi\rho_i)]^{1/3}$. Evaluate the internal-energy cooling time at the geometric mean temperatures, densities and metallicities of the two phases. A nonpositive net cooling rate gives zero inverse cooling time. Define $\xi=R_c/(v_t t_{\rm cool})$ for nonzero slip.

$$
\frac{L}{C}=\frac{3a v_t r}{\sqrt{\chi} R_c u},
\quad
G=L\begin{cases}\xi^{1/2}&\xi<1,\\ \xi^{1/4}&\xi\ge1,\end{cases}
\quad
\frac{F}{C}=\frac{3 C_D w|w|r}{8\chi R_c u}.
$$

The [Fielding & Bryan journal prescription](https://doi.org/10.3847/1538-4357/ac2f41) sets $a=2$. The [public steady example](https://github.com/dfielding14/MultiphaseGalacticWind/blob/a5ca538309267d796578d8c8e9f67dfc87bfcda8/MultiphaseGalacticWind.py) sets $a=1/3$. Both use **gross** exchange. A control at $a=2$ subtracts $\min(G,L)$ from both rates before applying them. This leaves the local mass derivative unchanged at a fixed state. It changes the impulse, energy and metal transfer and therefore the subsequent evolution. This net-only control is a theoretical experiment.

## Physical support and numerical checks

The hot speed is the supersonic root of $4v^2-5(P/H)v+2E/H=0$. The integration uses fourth-order Runge–Kutta in $\ln r$, with step limits on acceleration, mass exchange and approach to the sonic point. Radial quadrature resolves the same material used by the equations. The solution must exist out to $10r_*$. Clouds must move outward, retain at least 1% of their launch mass, satisfy $R_c/r\le0.1$ and occupy at most 10% of the volume. The hot phase must stay hotter than the clouds and supersonic outside its sonic launch. These are informative selections, especially for large injected cool fluxes.

The ranges below are uniform in the listed coordinates, subject to those physical cuts. The host properties are fixed.

| Parameter | Prior range |
|---|---|
| $\log_{10}\eta_{h,0}$ | −1.5 to 1.5 |
| $\log_{10}\eta_{c,0}$ | −3 to 1.5 |
| $\log_{10}(m_{\rm ref}/M_\odot)$ | 1 to $\min(6.5,\log_{10}(M_*/M_\odot)-1)$ |
| $\sigma$ in km/s | 15 to 200 |
| $\log_{10}\alpha$ in flux fits | fixed at 0 or −3 to 0 |
| $\log_{10} f_{\rm Si}$ in flux fits | −3 to 0 |

Doubling `--resolution` halves radial steps. Halving `--dv` and using `--grouping 0` refines the flux calculation. Check both predictions and physical cuts at finer resolution, especially near two peaks of equal height or a sonic recrossing.

## Projection and the radius ambiguity

Use positive speed $s$ for a blueshift. The column profile is

$$
y(s)=\int \frac{\dot M_c(r)}{4\pi r^2 u(r)(m_p/0.75)}
       \frac{e^{-(s-u)^2/(2\sigma^2)}}{\sqrt{2\pi}\,\sigma}\,dr .
$$

The peak, first half-height crossing on the fast side and column integrated over $s>0$ use this same distribution. No monotonicity of $u(r)$ is required. Here $\sigma$ is an effective smoothing of the *column*. It approximates unresolved motions and finite resolution. Options to test its importance include fixing `--sigma`, reducing the column window with `--blue-max 700` and scaling each zone by $Z_c/Z_0$ with `--metal-weight`. The latter mimics conversion of a measured silicon column to hydrogen using one nebular abundance. The density diagnostic in `steady.KEYS` weights silicon over blue velocities. Xu et al.'s outflow silicon columns include redshifted contributions. Use `--density` only as a sensitivity test.

The cold filling fraction is $f_V=Cv/(Hu\chi)$. The expected number of sphere crossings on a central ray is $\lambda=\int 3 f_V dr/(4R_c)$. The Poisson probability of any intersection is $1-e^{-\lambda}$. At fixed state, jointly rescale

$$
m_0=\alpha^3m_{\rm ref},\qquad f_t=0.1\alpha,\qquad C_D=0.5\alpha .
$$

All radii scale by $\alpha$. Then $\xi,G,L,F$ and the bulk flow are invariant. So is $y(s)$. But $\lambda$ scales by $1/\alpha$. A fit to the hydrogen profile with fixed coefficients cannot distinguish other points on this family. The physical radius cut is applied after rescaling. In the COS fit, `--actual-mass` applies the quoted mass limits to $m_0$. This changes which trajectories can enter the fit. The saved `chain` then uses $\log_{10}m_0$, while `theta` and `best` always use $\log_{10}m_{\rm ref}$.

## Si II transmission

Hold the fraction of silicon in gas-phase Si II, $f_{\rm Si}$, constant in radius. Use $n_{\rm SiII}=3.24\times10^{-5}f_{\rm Si}Z_c n_{H,i}$ inside a cloud. A two-level excitation approximation calibrated to Xu et al. (2023) gives $n_*/n_g=1.919 n_e/(1650+n_e)$ at $10^4$ K, with $n_e=P_{\rm thermal}/(2k_B T_c)$ in cm$^{-3}$. This extrapolates beyond some of the calibrated densities.

For each transition the Gaussian line-center optical depth through a cloud diameter is $t_0=1.49736\times10^{-15}f_{\rm osc}\lambda_{\rm Å}(2R_c n_{\rm level})/b$. The column is in cm$^{-2}$ and $b=20$ km/s unless changed. A chord is a fraction $x$ of the diameter with probability density $2x$. For Poisson intersections the intrinsic transmission is

$$
T(s)=\exp\!\left[-\int d\lambda\;
\left\langle 1-\exp[-x t_0 e^{-(s-u-\delta u)^2/b^2}]\right\rangle_{x,\delta u}
\right],
$$

where $\delta u$ is Gaussian with dispersion $\sigma$. Count well-separated neighboring cores at their shifted wavelengths in the exponent. Convolve **transmission** with the instrumental response and average in each bin. Divide by the predicted red reference transmission. The derived hydrogen summaries use total width $\sqrt{\sigma^2+b^2/2}$. The model omits natural wings, emission, an explicit static absorbing component, photoionization gradients and brightness weighting across the COS aperture.

In the optically thin cloud limit the product of the number of encounters and the depth per encounter becomes independent of $\alpha$. At fixed reference mass a log-uniform prior extending to zero scale would be improper. Changing the lower scale limit, internal width and choice of mass coordinate is essential before interpreting the inferred cloud sizes.
