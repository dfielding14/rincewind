[Cloud physics](multiphase.md) · [Cloud radius and count](cloud-sizes.md) · [Evolving cloud masses](cloud-bins.md)

# Can the wind confine the optical clouds in M82?

A pressure-balanced cloud of fixed mass expands as the wind pressure falls. Its larger radius affects its drag, its exchange with the wind and its chance of colliding with another cloud. Can the wind provide the pressure inferred for the optical line emitters at 2 kpc?

Under the assumptions below, a spherical supersonic wind supplies **at most 25.4%** of the required thermal pressure. Even including incident ram pressure gives **at most 26%** for a cloud moving at 600 km/s. Concentrating the same fluxes into a smaller solid angle raises both limits.

## Inputs and assumptions

[Xu et al., §§3.1 and 3.3](https://arxiv.org/pdf/2310.00094#page=3) use [S II] to estimate $n_e=100(b/1.165\,\mathrm{kpc})^{-1.17}\,\mathrm{cm}^{-3}$ along the outflow. Approximate the pressure of ionized gas at $10^4$ K as $P_{\rm opt}/k_B=2 n_e\,10^4\,\mathrm K$. Adopt their inferred outflow speed of 600 km/s beyond 0.7 kpc. Evaluate the area at $r=b$, an optimistic choice for a projected distance.

The [XRISM Collaboration](https://doi.org/10.1038/s41586-026-10231-1) infers a nuclear hot mass flux and power of about $7\,M_\odot\,\mathrm{yr}^{-1}$ and $4\times10^{42}$ erg/s. For the estimates above, assign both to the surviving hot wind at 2 kpc. Assume the fluxes are uniform over the area $A$, the wind has $\gamma=5/3$ and its bulk speed is at least sonic. For a two-sided radial bicone use $A=\Omega r^2$ with the **total** solid angle. For a duct use its local cross-section and its share of the mass and power.

## How much pressure can given mass and energy fluxes supply?

Let $v$ be the hot speed, $\rho$ the hot density, $P$ the hot thermal pressure and $u$ the cloud speed. Take

$$
\dot M_h=A\rho v,\qquad L_h=Av\left(\frac{\rho v^2}{2}+\frac{5P}{2}\right),\qquad
V=\sqrt{\frac{2L_h}{\dot M_h}},\qquad y=\frac{v}{V}.
$$

Use the kinetic and enthalpy flux **at the location of the cloud**. Potential energy and photons are excluded. The same bounds apply to the sum of thermal and isotropic turbulent pressures if both energies are advected with the same adiabatic index and the sonic condition uses that total pressure. Nonnegative pressure and $v^2\ge 5P/(3\rho)$ give $1/2\le y\le 1$. Thus

$$
P=\frac{\sqrt{2L_h\dot M_h}}{A}\frac{1-y^2}{5y}
\le \frac{3}{10}\frac{\sqrt{2L_h\dot M_h}}{A}.
$$

The upper limit is the sonic value. Increasing the amount of mass carried in the hot wind helps only as $\sqrt{\dot M_h}$ at fixed power. A sphere at 2 kpc needs **at least $109\,M_\odot\,\mathrm{yr}^{-1}$** of hot gas for thermal support at the adopted power.

## What changes if the wind pushes on the cloud?

For a radial wind overtaking a cloud at $0<u\le v$, the undisturbed normal stress on the leading face is $S=P+\rho(v-u)^2$. It uses the **relative speed**. Ram pressure is directional. Treating it as isotropic support is generous.

Set $\eta=u/V$. Combining the two fluxes gives

$$
S=\frac{\sqrt{2L_h\dot M_h}}{A}
\left(\frac45 y-2\eta+\frac{\eta^2+1/5}{y}\right).
$$

This function is convex in $y$. Its maximum occurs at $y=\max(1/2,\eta)$ or $y=1$. The two endpoints can include zero pressure or equal speeds, so a strictly hot, overtaking wind may only approach the bound. If $\eta>1$, the hot wind cannot keep up. For M82 at 2 kpc with $P_{\rm opt}/k_B=1.06\times10^6$ K cm⁻³, try adding $10\,M_\odot\,\mathrm{yr}^{-1}$ to the hot wind at unchanged power.

| Hot mass rate [$M_\odot$/yr] | Maximum $P/k_B$ at any supersonic speed [K cm⁻³] | Maximum $S/k_B$ for $v\ge600$ km/s [K cm⁻³] |
| ---: | ---: | ---: |
| 7 | $2.70\times10^5$ | $2.76\times10^5$ |
| 17 | $4.20\times10^5$ | $2.09\times10^5$ |

The highest-pressure wind in the second row is too slow to overtake the cloud. Requiring enough speed reduces even the maximum possible stress.

**If the mass flux is unknown**, maximize over it as well. With $x=u/v$ and enthalpy fraction $f=5PAv/(2L_h)$,

$$
\frac{AuS}{L_h}=x\left[2(1-f)(1-x)^2+\frac25 f\right].
$$

The right side is linear in $f$, with $0\le f\le3/4$ for a supersonic flow. At the two endpoints its maxima over $0<x\le1$ are $8/27$ and $3/10$. Hence $S\le 3 L_h/(10 A u)$. The optical pressure and assumed speed require $\Omega/(4\pi)\le0.285$ at 2 kpc, even if all the nuclear power survives. Halving the cloud speed doubles this limit. Without the sonic condition the coefficient is $2/5$.

## Calculate the limits

~~~python
from math import pi, sqrt

L = 4.e42                 # erg/s
unit = 1.989e33/3.156e7   # one solar mass per year in g/s
u = 6.e7                  # cm/s
r = 2.                    # kpc
A = 4.*pi*(r*3.086e21)**2
kb = 1.381e-16            # erg/K
Popt = kb*2.e6*(r/1.165)**-1.17
print("Optical pressure / kB", Popt/kb)
print("Least hot mass rate for thermal support", (A*Popt/.3)**2/(2.*L*unit))
print("Largest radial solid angle / 4pi", .3*L/(A*u*Popt))

for mdot in (7., 17.):
    scale = sqrt(2.*L*mdot*unit)/A
    eta = u/sqrt(2.*L/(mdot*unit))
    assert eta <= 1.
    ends = [max(.5, eta), 1.]
    cap = max(((y-eta)**2+(1.-y*y)/5.)/y for y in ends)
    print(mdot, .3*scale/kb, cap*scale/kb)
~~~

## What to check in a wind simulation

1. Compute the local $L_h$ after gravity, radiative cooling and work on the clouds. Evaluate $P+\rho(v-u_i)^2$ for **each** cloud velocity $u_i$ before averaging.
2. Compare the pressure variation time $t_P=|(\partial_t+u_i\partial_r)\ln P|^{-1}$ with the cloud sound crossing time $t_s=R_i/\sqrt{\gamma P/\rho_{c,i}}$. The assumption that the radius follows the local pressure requires $t_s\ll t_P$.
3. Check that the [cloud volume fraction](cloud-sizes.md) stays small. A wind that condenses so much mass that clouds fill a shell violates the dilute-cloud approximation.

The optical lines favor dense material. The gas setting their density ratio need not move at the adopted speed. The hot wind may be patchy, subsonic, or confined to a narrow channel. Radiation, magnetic stresses and pressure retained from earlier conditions can also matter. These limits test a specific model of **local confinement**. They cannot exclude thermal launching of the wind or establish the pressure in the molecular gas.

### A dilute population can still expand too slowly

One spherical reference calculation deposits the two hot source rates above uniformly inside 200 pc. Use a halo with circular speed 130 km/s truncated at 20 kpc and solar cooling in collisional ionization equilibrium. After 3 Myr, launch $4\,M_\odot\,{\rm yr}^{-1}$ in $10^4$ K clouds moving at 100 km/s between 200 and 267 pc. Divide $dN/dm\propto m^{-2}$ over $10^2$ to $10^5\,M_\odot$ into 12 fixed launch classes. Use [FB22 exchange](multiphase.md) with both area factors $1/3$, a fixed mean particle mass $0.597\,m_p$ and no pressure-gradient force on the clouds.

After 7 Myr of cloud injection the largest cloud volume fraction over 0.5–2 kpc is only 0.046. At 1 kpc even the lightest stream has $R=11.3$ pc, $u=795$ km/s and internal sound speed 15.2 km/s. The log pressure gradient is about $-3.36$ per kpc. Neglecting the small time derivative gives $t_P=0.37$ Myr and $t_s=0.73$ Myr. Including that derivative, the mass-weighted mean of $t_s/t_P$ over 0.5–2 kpc is 5.3. **This wind fails its own test for pressure balance.** Its cloud radii and speeds are conditional on instantaneous expansion. The pressure bounds above are independent of that assumption.
