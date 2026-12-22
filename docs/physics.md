[Rincewind](../README.md) · [Manual](README.md)

# The physics of a wind in a cooling flow

Did the wind help the gas in a dense shell cool? At fixed temperature, denser gas radiates faster. The forward shock also heats the gas. We can predict the change in cooling time across the shock, then follow the same gas with and without a wind.

## Conservation laws

Let $\rho$, $\mathbf v$ and $P$ be the gas density, velocity and pressure. The wind supplies mass, momentum and mechanical energy per unit volume per unit time at rates $s_m$, $\mathbf s_p$ and $s_E$. We follow the wind mass fraction $X_{\mathrm{w}}$ to distinguish the ejecta from the ambient gas.

We treat the gas as ideal, with $P=\rho\mathcal R T$, $\gamma=5/3$ and $\mathcal R=k_{\mathrm{B}}/(\mu m_{\mathrm{p}})$. In code units $\mathcal R=1$, so $T=P/\rho$ has units of speed squared. In a static potential $\Phi$ the total energy per unit volume is

$$
e = \frac{P}{\gamma-1}+\frac{\rho |\mathbf v|^2}{2}+\rho\Phi .
$$

With conductive heat flux $\mathbf q$ and radiative loss rate $\rho^2\Lambda(T)$, the conservation laws are

$$
\begin{aligned}
\frac{\partial\rho}{\partial t}+\nabla\cdot(\rho\mathbf v) &= s_m,\\
\frac{\partial(\rho\mathbf v)}{\partial t}+\nabla\cdot
  (\rho\mathbf v\otimes\mathbf v+P\mathbf I)
  &= \mathbf s_p-\rho\nabla\Phi,\\
\frac{\partial e}{\partial t}+\nabla\cdot[(e+P)\mathbf v+\mathbf q]
  &= s_E+\Phi s_m-\rho^2\Lambda(T),\\
\frac{\partial(\rho X_{\mathrm{w}})}{\partial t}
  +\nabla\cdot(\rho X_{\mathrm{w}}\mathbf v) &= s_m .
\end{aligned}
$$

The momentum flux is a tensor. Its $ij$ component is $\rho v_i v_j+P\delta_{ij}$, the flux of momentum in direction $i$ through a surface normal to direction $j$. Pressure acts equally in all directions. Adding mass also adds its local potential energy $\Phi s_m$. Including $\rho\Phi$ in $e$ already accounts for the work gravity does as gas falls inward.

Subtract the wind mass equation from the total mass equation. The source cancels, so the density of ambient gas $\rho(1-X_{\mathrm{w}})$ changes only by advection. Wind and ambient gas in a shell share one velocity, temperature and cooling law.

## What crosses a sphere?

In spherical symmetry $\mathbf v=v\hat{\mathbf r}$, $\mathbf q=q\hat{\mathbf r}$ and $\mathbf s_p=s_p\hat{\mathbf r}$, with positive components directed outward. Mass crosses a sphere of radius $r$ at a rate $4\pi r^2\rho v$. Subtract the rate entering a thin shell from the rate leaving it and divide by the shell volume $4\pi r^2\,dr$. In the limit $dr\to 0$ we obtain

$$
\nabla\cdot(\rho\mathbf v)
=\frac{1}{4\pi r^2}\frac{\partial}{\partial r}(4\pi r^2\rho v)
=\frac{1}{r^2}\frac{\partial}{\partial r}(r^2\rho v).
$$

The same area factor applies to energy and wind mass. Radial momentum needs one more step.

### Where does the geometric pressure term come from?

Gas moving radially carries a radial momentum flux $\rho v^2$. Along each radial line $\hat{\mathbf r}$ is constant, so the advective part of the momentum equation has the same area factor as the mass equation. The pressure part satisfies $\nabla\cdot(P\mathbf I)=\nabla P$. Its radial component is simply $\frac{\partial P}{\partial r}$.

The Riemann solver returns the **total** radial momentum flux $\rho v^2+P$ through a stationary face. To put $P$ inside the same radial derivative as $\rho v^2$, use the product rule,

$$
\frac{1}{r^2}\frac{\partial}{\partial r}(r^2P)
=\frac{\partial P}{\partial r}+\frac{2P}{r}.
$$

The extra term comes from differentiating the area of the sphere. Including $P$ in the radial flux adds $2P/r$ to the left side of the equation, so we add the same term to the right. The net pressure force per unit volume remains $-\frac{\partial P}{\partial r}$. The [equations solved on the radial grid](../rincewind/radial.py#L121-L149) are therefore

$$
\begin{aligned}
\frac{\partial\rho}{\partial t}
  +\frac{1}{r^2}\frac{\partial}{\partial r}(r^2\rho v) &= s_m,\\
\frac{\partial(\rho v)}{\partial t}
  +\frac{1}{r^2}\frac{\partial}{\partial r}\left[r^2(\rho v^2+P)\right]
  &=s_p-\rho\frac{d\Phi}{dr}+\frac{2P}{r},\\
\frac{\partial e}{\partial t}
  +\frac{1}{r^2}\frac{\partial}{\partial r}\left[r^2((e+P)v+q)\right]
  &=s_E+\Phi s_m-\rho^2\Lambda(T),\\
\frac{\partial(\rho X_{\mathrm{w}})}{\partial t}
  +\frac{1}{r^2}\frac{\partial}{\partial r}(r^2\rho X_{\mathrm{w}}v)
  &=s_m .
\end{aligned}
$$

**Check a gas at rest with uniform pressure.** The outer face of a shell has more area than the inner face. The two pressure fluxes alone would give an inward acceleration. The [volume integral of $2P/r$](numerics.md#how-gravity-and-the-boundaries-enter) cancels that difference exactly, leaving the gas at rest in the absence of gravity and injection.

## What is the wind expanding into?

The [general driver](../rincewind/wind.py) starts with uniform gas at rest unless you specify a sonic radius. Gravity is off, the inner boundary reflects and gas can leave through the outer boundary. The defaults $\rho_0=1$ and $P_0=0.0025$ put the gas at the cooling cutoff. Hotter initial gas can radiate before the shock reaches it.

For a cooling flow we use a singular isothermal sphere truncated at the outer boundary $R_{\mathrm{t}}$. Choosing $\Phi(\infty)=0$ gives

$$
\Phi(r)=v_{\mathrm{circ}}^2
\begin{cases}
\ln(r/R_{\mathrm{t}})-1, & r\le R_{\mathrm{t}},\\
-R_{\mathrm{t}}/r, & r>R_{\mathrm{t}}.
\end{cases}
$$

The [dimensionless driver](../rincewind/bubble.py) sets the source radius $R_\star$, circular speed $v_{\mathrm{circ}}$ and cooling coefficient $\Lambda(T_{\mathrm{vir}})$ to unity. Time is measured in $R_\star/v_{\mathrm{circ}}$. The grid spans $r_{\mathrm{in}}=0.05R_\star$ to $R_{\mathrm{t}}=100R_\star$. Above $T_{\mathrm{cut}}=10^{-1.5}T_{\mathrm{vir}}$ we use

$$
T_{\mathrm{vir}}=\frac{v_{\mathrm{circ}}^2}{2\mathcal R},\qquad
\Lambda(T)=\Lambda(T_{\mathrm{vir}})(T/T_{\mathrm{vir}})^\alpha .
$$

The default slope is $-2/3$. We include the conversion from mass density to number density in $\Lambda$ so that the energy loss per unit volume per unit time is $\rho^2\Lambda$.

The general driver also accepts a table of increasing positive temperatures and positive rates. Each interval defines a power law, with the last slope extended to higher temperatures. Radiative cooling stops at the lowest tabulated temperature. Expansion can cool gas below it. We classify a parcel as cold when $T<1.5T_{\mathrm{cut}}$.

## How does a sonic radius fix the accretion rate?

Consider steady inflow at speed $u=-v>0$ before wind injection or conduction. Compression can keep the temperature nearly constant as the gas radiates. On the hot branch the entropy variable $K=P/\rho^\gamma$ isolates the radiative loss,

$$
\dot M_{\mathrm{cf}}=4\pi r^2\rho u,\qquad
u\frac{d\ln K}{dr}=\frac{1}{t_{\mathrm{cool}}},\qquad
t_{\mathrm{cool}}=\frac{P}{(\gamma-1)\rho^2\Lambda(T)} .
$$

Mass conservation gives $d\ln\rho/d\ln r=-2-d\ln u/d\ln r$. To eliminate the pressure gradient from the momentum equation, use $d\ln P=d\ln K+\gamma\,d\ln\rho$ and $c_s^2=\gamma P/\rho$.

$$
\begin{aligned}
u^2\frac{d\ln u}{d\ln r}
  &= -\frac{P}{\rho}\frac{d\ln P}{d\ln r}-v_{\mathrm{circ}}^2,\\
(u^2-c_s^2)\frac{d\ln u}{d\ln r}
  &=2c_s^2-v_{\mathrm{circ}}^2-\frac{(\gamma-1)r\rho\Lambda(T)}{u}.
\end{aligned}
$$

At $R_{\mathrm{sonic}}$ the left side of the second equation vanishes for a smooth crossing. For a trial sonic temperature we now know $u=c_s$, so setting the right side to zero fixes $\rho$ and hence $\dot M_{\mathrm{cf}}$.

The [inflow solver](../rincewind/inflow.py) follows the accreting branch of [Stern et al.](https://arxiv.org/pdf/1906.07737#page=5). We select the sonic temperature by requiring the Bernoulli parameter to vanish at our finite outer radius,

$$
B=\frac{u^2}{2}+\frac{c_s^2}{\gamma-1}+\Phi,\qquad B(R_{\mathrm{t}})=0 .
$$

The sonic point can lie inside $r_{\mathrm{in}}$, leaving the entire grid subsonic. Some cooling laws admit no regular solution. If the supersonic inflow reaches $T_{\mathrm{cut}}$, we continue the initial profile isothermally, with radiation balancing compressional heating.

During evolution, incoming gas at $R_{\mathrm{t}}$ carries the initial entropy and mass flux at the pressure set by the interior. Outgoing gas can leave. The inner sink absorbs supersonic inflow freely. For subsonic accretion the initial inner state sets the acoustic signal entering the grid. The sink supplies no mass.

## How much mass and power does the wind add?

The three [run parameters](running.md) are

$$
S=\frac{R_{\mathrm{sonic}}}{R_\star},\qquad
\mathcal E=\frac{\dot E_{\mathrm{w}}}{\dot M_{\mathrm{cf}}v_{\mathrm{circ}}^2},\qquad
\mathcal V=\frac{v_{\mathrm{w}}}{v_{\mathrm{circ}}} .
$$

With $S<1$ the wind encounters subsonic inflow outside the source. With $S>1$ the gas just outside $R_\star$ is already falling in supersonically. Changing $S$ or the cooling law changes $\dot M_{\mathrm{cf}}$, so the same $\mathcal E$ can correspond to different wind powers.

For a freely expanding adiabatic wind without gravity, $\dot E_{\mathrm{w}}=\dot M_{\mathrm{w}}v_{\mathrm{w}}^2/2$. This defines the nominal terminal speed. Giving the ejecta a radial speed $f_p v_{\mathrm{w}}$ at injection yields

$$
\frac{\dot M_{\mathrm{w}}}{\dot M_{\mathrm{cf}}}=\frac{2\mathcal E}{\mathcal V^2},\qquad
\dot p_{\mathrm{dir}}=f_p\dot M_{\mathrm{w}}v_{\mathrm{w}},\qquad
\dot E_{\mathrm{th}}=(1-f_p^2)\dot E_{\mathrm{w}}.
$$

At fixed power, doubling $v_{\mathrm{w}}$ reduces $\dot M_{\mathrm{w}}$ by a factor of four. Before the ejecta mix with the resident gas, the power is entirely thermal for $f_p=0$ (the default) and entirely kinetic for $f_p=1$.

Divide $\dot M_{\mathrm{w}}$, $\dot p_{\mathrm{dir}}$ and $\dot E_{\mathrm{w}}$ by $4\pi(R_\star^3-r_{\mathrm{in}}^3)/3$ to obtain the three uniform sources. Gas can accumulate, radiate or accrete inside this volume. Use the [fluxes through the source boundary](outputs.md) to measure what actually reaches the halo.

## Where does heat go?

Spherical symmetry suppresses the instabilities that stir the contact between hot wind and cold gas. We model their heat transport with a constant diffusivity $D$ (length squared per time), measured in $R_\star v_{\mathrm{circ}}$. Following [El-Badry et al., equation 21](https://arxiv.org/pdf/1902.09547#page=6), we use $\kappa_{\mathrm{mix}}=\rho\mathcal R D$.

Set $D$ with `--diffusivity`. In code units $\mathcal R=1$, so the [mixing conductivity](../rincewind/physics.py#L82-L87) is $\kappa_{\mathrm{mix}}=\rho D$. At uniform density, dividing by the heat capacity per unit volume $\rho/(\gamma-1)$ gives a temperature diffusivity of $(\gamma-1)D$. The tracer $X_{\mathrm{w}}$ has no explicit diffusion.

We [add the heat fluxes](../rincewind/physics.py) from mixing, a prescribed conductivity $\kappa$ and electron conduction. In Python, $\kappa$ can be a function of $(T,v,r)$. All three default to zero. Writing $T'=dT/dr$,

$$
q=-(\kappa+\rho\mathcal R D)T'+q_{\mathrm{Sp}},\qquad
q_{\mathrm{cl}}=-\kappa_0 T^{5/2}T'.
$$

By default $q_{\mathrm{Sp}}=q_{\mathrm{cl}}$. For steep gradients, optional [saturation](https://arxiv.org/pdf/1902.09547#page=5) limits the electron flux alone,

$$
q_{\mathrm{Sp}}=\frac{q_{\mathrm{cl}}}{1+|q_{\mathrm{cl}}|/q_{\mathrm{sat}}},\qquad
q_{\mathrm{sat}}=5\phi\rho(P/\rho)^{3/2}.
$$

The hotter gas sets the limit. With electron conduction enabled, `--saturation` without a value selects $\phi=0.3$. The conductive flux vanishes at both boundaries, so conduction redistributes energy within the grid. Heat carried into dense gas can then escape as radiation.

## Did the wind hasten cooling?

A shock compresses the gas, increasing the rate at which it radiates. It also heats the gas. To see which effect wins, first calculate the state immediately behind the shock, then compare the cooling times on the two sides.

### The Rankine–Hugoniot jump conditions

Let the forward shock have radius $R_{\mathrm{fs}}$ and speed $V_{\mathrm{fs}}=\dot R_{\mathrm{fs}}$. In the shock frame the gas flows from the upstream side (pre) to the downstream side (post) at speed $w=V_{\mathrm{fs}}-v$. The upstream Mach number is

$$
\mathcal M_{\mathrm{fs}}=\frac{w_{\mathrm{pre}}}{c_{s,\mathrm{pre}}}
=\frac{V_{\mathrm{fs}}-v_{\mathrm{pre}}}
{\sqrt{\gamma P_{\mathrm{pre}}/\rho_{\mathrm{pre}}}}.
$$

In a cooling flow $v_{\mathrm{pre}}<0$, so the speed of the incoming gas in the shock frame is the sum of the expansion speed and the infall speed.

Across a thin shock the area and gravitational potential change negligibly. Neglect radiation and conduction within the jump. Conservation of mass, radial momentum and energy then requires equal fluxes on the two sides,

$$
\begin{aligned}
\rho_{\mathrm{pre}} w_{\mathrm{pre}}
  &=\rho_{\mathrm{post}} w_{\mathrm{post}},\\
P_{\mathrm{pre}}+\rho_{\mathrm{pre}} w_{\mathrm{pre}}^2
  &=P_{\mathrm{post}}+\rho_{\mathrm{post}} w_{\mathrm{post}}^2,\\
\rho_{\mathrm{pre}} w_{\mathrm{pre}}
  \left(h_{\mathrm{pre}}+\frac{w_{\mathrm{pre}}^2}{2}\right)
  &=\rho_{\mathrm{post}} w_{\mathrm{post}}
  \left(h_{\mathrm{post}}+\frac{w_{\mathrm{post}}^2}{2}\right).
\end{aligned}
$$

Here $h=\gamma P/[(\gamma-1)\rho]$ is the specific enthalpy. Define the compression $C=\rho_{\mathrm{post}}/\rho_{\mathrm{pre}}$ and pressure ratio $p=P_{\mathrm{post}}/P_{\mathrm{pre}}$. Mass conservation gives $w_{\mathrm{post}}=w_{\mathrm{pre}}/C$. Substituting into the momentum equation gives

$$
p=1+\gamma\mathcal M_{\mathrm{fs}}^2\left(1-\frac{1}{C}\right).
$$

Divide the energy equation by the common mass flux and by $c_{s,\mathrm{pre}}^2$. The result is

$$
\frac{1}{\gamma-1}+\frac{\mathcal M_{\mathrm{fs}}^2}{2}
=\frac{p}{(\gamma-1)C}+\frac{\mathcal M_{\mathrm{fs}}^2}{2C^2}.
$$

Eliminate $p$ and multiply by $2(\gamma-1)C^2$ to obtain

$$
(C-1)\left[\left((\gamma-1)\mathcal M_{\mathrm{fs}}^2+2\right)C
-(\gamma+1)\mathcal M_{\mathrm{fs}}^2\right]=0.
$$

The root $C=1$ leaves the gas unchanged. For a compressive shock with $\mathcal M_{\mathrm{fs}}>1$ the other root gives

$$
\begin{aligned}
C &= \frac{(\gamma+1)\mathcal M_{\mathrm{fs}}^2}
              {(\gamma-1)\mathcal M_{\mathrm{fs}}^2+2},\\
p &= \frac{2\gamma\mathcal M_{\mathrm{fs}}^2-(\gamma-1)}{\gamma+1},\\
\frac{w_{\mathrm{post}}}{w_{\mathrm{pre}}} &= \frac{1}{C},\qquad
\frac{T_{\mathrm{post}}}{T_{\mathrm{pre}}} = \frac{p}{C}.
\end{aligned}
$$

### Why is the density jump three here and four in the strong-shock limit?

For $\gamma=5/3$ the [shock diagnostic](../rincewind/shock.py#L66-L77) uses

$$
C=\frac{4\mathcal M_{\mathrm{fs}}^2}{\mathcal M_{\mathrm{fs}}^2+3}
=\frac{4}{1+3/\mathcal M_{\mathrm{fs}}^2},
\qquad
p=\frac{5\mathcal M_{\mathrm{fs}}^2-1}{4}.
$$

At Mach 3 the term $3/\mathcal M_{\mathrm{fs}}^2$ is still $1/3$. Substituting gives

$$
C=\frac{4\times9}{9+3}=3,\qquad
p=\frac{5\times9-1}{4}=11,\qquad
\frac{T_{\mathrm{post}}}{T_{\mathrm{pre}}}=\frac{11}{3}.
$$

The [Mach 3 test](../examples/validate.py#L36-L47) uses $V_{\mathrm{fs}}=2.5$, $v_{\mathrm{pre}}=-0.5$ and $c_{s,\mathrm{pre}}=1$. The gas slows from 3 to 1 in the shock frame. In the halo frame it reverses direction, leaving the shock at $v_{\mathrm{post}}=2.5-1=1.5$.

As the Mach number grows, the upstream pressure becomes negligible compared with the ram pressure $\rho_{\mathrm{pre}}w_{\mathrm{pre}}^2$. The compression reaches $3.88$ at Mach 10 and $3.999$ at Mach 100. In the limit $\mathcal M_{\mathrm{fs}}\to\infty$ it approaches $(\gamma+1)/(\gamma-1)=4$.

**Four is the limiting compression across the adiabatic jump.** Farther downstream the gas can radiate and compress much more, as it does in the [cold shell](getting-started.md#read-the-profiles-from-right-to-left).

### How does the jump change the cooling time?

The thermal energy per unit volume increases by $p$. The radiated power per unit volume increases by a factor $C^2$ from compression alone. If both temperatures lie on the same power law $\Lambda\propto T^\alpha$ above the cutoff, the change in temperature contributes another factor $(p/C)^\alpha$ to that power. Since $t_{\mathrm{cool}}=P/[(\gamma-1)\rho^2\Lambda(T)]$,

$$
J\equiv\frac{t_{\mathrm{cool,post}}}{t_{\mathrm{cool,pre}}}
=\frac{p}{C^2}\left(\frac{p}{C}\right)^{-\alpha}
=p^{1-\alpha}C^{\alpha-2}.
$$

At Mach 3 this gives $J=(11/9)(11/3)^{-\alpha}$. For a flat cooling law the gas has 11 times as much thermal energy per unit volume and radiates nine times as fast. Its cooling time therefore **increases** by 22%. For $\alpha=-2/3$ the cooling time increases by a factor of $2.91$, while for $\alpha=1/2$ it falls to $0.64$ of its original value.

For an expanding shock we can also compare the new cooling time with $R_{\mathrm{fs}}/V_{\mathrm{fs}}$. Both estimates use the predicted state immediately behind the adiabatic jump. The [measured temperature](outputs.md#identify-the-forward-shock) can already be lower if the gas radiates rapidly downstream.

The [paired examples](examples.md) start from the same nonconducting inflow and enable any heat transport in both runs at launch. Set $\mathcal E=0$ in the control.

In steady nonconducting inflow the inward energy flux is $\dot M_{\mathrm{cf}}B$, so a shell from $r_1$ to $r_2$ radiates $\dot M_{\mathrm{cf}}[B(r_2)-B(r_1)]$. The [numerical method](numerics.md) preserves this balance to roundoff for an unperturbed, fixed-grid control without conduction and with a single power law. The [validation tests](validation.md) follow the response to a small density perturbation and compare a confined wind on fixed and moving grids.

> **Compare the same gas with and without a wind.** The shock changes both the thermal energy and the rate at which the gas radiates. A cold shell can contain gas that cooled earlier, gas that cooled later and gas that was cold before the shock arrived.
