[Spherical solver](radhydro.md) · [Hydrogen example](../examples/halo_accretion.py)

# Accrete halo gas through a starburst

Choose the sonic radius $R_s$ of a cooling inflow. The circular speed, cooling law and outer boundary then determine the supply rate. When $S=R_s/R_\star\ll1$, hot gas approaches the edge of the stellar source slowly. For $S\gg1$, the gas can cool and accelerate to supersonic speeds well outside the source.

Run `python examples/halo_accretion.py` to compare four winds with the same initial hydrogen atmosphere. At 0.5 Myr the dark control accretes about 99% of the supplied mass. With stellar and gas light this falls to about 89%. With mechanical injection as well it falls to about 45%. These are ratios of *integrated fluxes*. Gas arriving at the sink this early was already near the center at launch. The example uses pure hydrogen with its own cooling law.

## Solar gas

The [ten-element wind experiment](sarkar.md#specify-the-wind) describes the separate `allpaper.npz` archive. Use its composition, ion rates and spectra throughout a matched series of runs. The temperatures and cooling coefficients in `solar_cooling()` alone do not specify ion fractions or the spectrum.

```python
import numpy as np
from rincewind import radhydro

with np.load("allpaper.npz") as data:
    tables = {k: data[k] for k in data if not k.startswith("cx_")}
net = radhydro.plasma(tables, tables["emission"])
pc, Myr = 3.08567758149e18, 3.15576e13
solar_rate = 1.98847e33/(1.e-6*Myr)
R, vc, S = 200*pc, 130.e5, 10.     # try S = 0.1 as well
rin, rout = .05*R, 100*R
n = 48                             # number of shells inside R
m = int(np.ceil(n*np.log(rout/R)/np.log(R/rin)))
edges = np.r_[np.geomspace(rin,R,n+1)[:-1], np.geomspace(R,rout,m+1)]
phi = lambda r: vc**2*(np.log(r/rout)-1.)

curve = radhydro.solar_cooling("cloudy")
flow, mdot = radhydro.cooling_flow(rin, rout, vc, S*R, net, curve)
wind = radhydro.Wind(edges, R, net, potential=phi, reservoir=flow,
                     mode="cie", cie_curve=curve, temperature_floor=1.e4)
start = wind.initial_flow(flow)
end = wind.advance(start, 1.*Myr)
print(mdot/solar_rate, end.boundary[:, 0]/(mdot*end.time))
```

The following supply rates are in solar masses per year. Each row uses the same plasma for the particle count. **Recompute the flow** when changing the losses. Omitting `cie_curve` sums the tabulated losses of the equilibrium ions.

| Cooling law | $S=0.1$ | $S=10$ |
|---|---:|---:|
| `solar_cooling("gnat")` | 0.00725 | 0.574 |
| `solar_cooling("cloudy")` | 0.00796 | 0.609 |
| Per-ion `emission` | 0.00814 | 0.622 |

For an experiment with finite reaction times, use the per-ion loss for both the initial condition and its dark equilibrium control. The following steps each start from identical gas and ions. If the rate table includes charge exchange, remove it to isolate ionization and recombination in the dark. Use a separate NEI run with the complete table to test charge exchange.

```python
flow, mdot = radhydro.cooling_flow(rin, rout, vc, S*R, net)
stars = tables["photons"][np.argmin(abs(tables["time"]-10*Myr))]
cases = {
    "CIE": dict(mode="cie"),
    "NEI": dict(self_light=False),
    "NEI + gas light": dict(),
    "NEI + stars": dict(photons=stars, self_light=False),
    "NEI + both": dict(photons=stars),
    "Add wind": dict(photons=stars, mass=7*solar_rate, power=4.e42),
}
for name, terms in cases.items():
    w = radhydro.Wind(edges, R, net, potential=phi, reservoir=flow,
                      annuli=24, temperature_floor=1.e3, **terms)
    s = w.advance(w.initial_flow(flow), 5*Myr)
    sink, outer = s.boundary
    neutral = radhydro.columns(w, s, [R])[0, 0]
    print(name, (sink[0]-sink[3])/(mdot*s.time), neutral, s.floor_heat)
```

The stellar spectrum is held fixed at the 10 Myr entry for star formation at $10\,M_\odot$ per year in the [Sarkar et al.](https://gitlab.com/kartickchsarkar/pluto-neq-radiation) histories. The mechanical rates are independent choices motivated by the nuclear *outflow* rates inferred by the [XRISM Collaboration (2026)](https://doi.org/10.1038/s41586-026-10231-1). The assumed flat rotation curve extends the peak speed near 500 pc discussed by [Strickland & Heckman (2009)](https://arxiv.org/pdf/0903.4175#page=21) across the entire domain. The injection, extent of the halo, supply and spherical covering are model assumptions. A starburst could drive a polar wind and accrete through the disk at the same time. This spherical model has only one flow direction at each radius.

### Numerical checks at 5 Myr

With 192 shells inside $R_\star$ and 296 outside, the Gnat and Cloudy controls at both $S$ recover the integrated supply at the sink to within 0.03%. The largest absolute change in $\ln T$ at a cell center is below 0.030. Use a finer grid where the gas cools rapidly if you need individual ion columns.

For the per-ion losses, the following results use the same 488 shells, 24 ray annuli and the fixed stellar spectrum above. The wind is off. Temperature and signed velocity are at 200 pc. Columns in cm⁻² include both halves of a chord at 200 pc.

| $S$ | Model | $T$ [K] | $v$ [km/s] | H I | C IV | O VI |
|---:|---|---:|---:|---:|---:|---:|
| 0.1 | Dark NEI | 790,000 | −33.8 | $1.36\times10^{13}$ | $5.66\times10^{12}$ | $1.16\times10^{14}$ |
| 0.1 | NEI + both | 790,000 | −33.5 | $1.25\times10^{10}$ | $5.58\times10^{12}$ | $1.16\times10^{14}$ |
| 10 | Dark NEI | 6,557 | −298.4 | $6.46\times10^{19}$ | $5.02\times10^{14}$ | $1.79\times10^{15}$ |
| 10 | NEI + both | 13,728 | −297.0 | $8.07\times10^{12}$ | $3.83\times10^{16}$ | $1.81\times10^{15}$ |

Doubling the shell count from 244 to 488 changes these columns by at most 1.1%. With both radiative sources on the 244-shell grid, doubling the ray count or halving both step controls changes them by less than 0.1%. For $S=10$, the change in CIE H I on refining the gas grid reaches 0.33 dex among 201 chords at impact parameters from 100 pc to 1.8 kpc. When only the gas emits, doubling the ray count changes H I at 200 pc by 6.6%. The large drop in H I under stellar illumination occurs while the gas is still moving **inward**.

## What does the initializer solve?

Write $v=-u<0$, $c_s^2=\gamma P/\rho$, $\gamma=5/3$ and $\mathcal L=\rho^2\Lambda_\rho$ for the radiative loss per volume. The potential inside the truncation radius is $\Phi=v_c^2[\ln(r/r_{\rm out})-1]$. The steady equations reduce to

$$
\begin{aligned}
\dot M &= 4\pi r^2\rho u, \qquad
B = \frac{u^2}{2}+\frac{c_s^2}{\gamma-1}+\Phi,\\
\frac{dB}{dr} &= \frac{\mathcal L}{\rho u},\\
(u^2-c_s^2)\frac{d\ln u}{d\ln r}
&=2c_s^2-v_c^2-(\gamma-1)\frac{r\mathcal L}{\rho u}.
\end{aligned}
$$

As in [Stern et al. (2019), Appendix A](https://arxiv.org/pdf/1906.07737), both sides of the last equation vanish at the sonic point. With $a=c_s^2(R_s)/v_c^2$ the mass rate is

$$
\dot M=\frac{4\pi R_s v_c^4\,a(2a-1)}{(\gamma-1)\Lambda_\rho(T_s)}.
$$

For each temperature, the solver uses the plasma's equilibrium electron count to find $P/\rho$. It interpolates the loss as a function of $\ln(c_s^2/v_c^2)$, retaining breaks in the input tables. A boundary value problem determines $a$ and the subsonic exterior by imposing **$B(r_{\rm out})=0$ at a finite radius**. The smaller regular velocity slope starts the inward integration. A nearby truncation, a steep loss curve or a high temperature cutoff can prevent the desired branch from existing. The algorithm does not prove uniqueness.

`cooling_flow` returns a function of radius in cm and $\dot M$ in g/s. The last axis of the result contains density [g/cm³], signed radial velocity [cm/s] and thermal pressure [erg/cm³]. Use `Wind.initial_flow(flow)` to assign these values and dark equilibrium charges at shell centers. Supply the **same potential** to `Wind` and use spherical shells. The steady flow excludes stellar sources, light from the gas, a background, charge exchange and advection of binding energy. Only the dark equilibrium control has these same assumptions.

If the solution reaches the initializer's `temperature_floor` (default $10^4$ K) or the first temperature of an explicit cooling curve, it continues inward using the isothermal momentum equation. Compression then sets the required net loss. The numerical evolution still applies the input losses. Its separate `temperature_floor` (default off) adds external heat whenever needed. Check `state.floor_heat` and vary the cutoff. The six solar initial conditions tabulated above stay hotter than $10^4$ K. Gas in the finite-rate experiments can become colder.

## Supply, accretion and escape

With `reservoir=flow`, the gas profile at the two edges fixes the reservoir states. The entering ions are in dark equilibrium at the original outer density and pressure. To prescribe different ion fractions, use `radhydro.Reservoir(flow(rin), flow(rout), fractions)`. The array of fractions must sum to one for each element. The inner radius must be positive.

- At the outer face, while the gas is moving inward, the supplied mass flux and entropy are fixed. The interior pressure determines the incoming density and speed. This prescription assumes a subsonic exterior. Fresh gas carries its prescribed ions and no wind tracer. If the flow turns outward, the actual gas, ions and tracer escape across the outer edge.
- At a supersonic inner sink, the flow leaves freely. When at least three cells are moving inward and the first two are supersonic, the solver extrapolates density, speed and pressure to the sink with limited logarithmic slopes. The ratio of each extrapolated variable to its cell value is capped at $\sqrt{2}$. Check the inner cell width as a moving grid stretches. At subsonic inflow the original inner state supplies the exterior side of the Riemann problem. The sink cannot inject gas. When gas moves away from this edge at Mach number $\mathcal M>0$, the reflecting face transmits only pressure. The symmetric rarefaction gives $P_{\rm face}=P\max(1-\mathcal M/3,0)^5$. A starburst can drive an outward wind farther out while some ejecta continue to accrete.
- `state.boundary[0]` and `state.boundary[1]` give cumulative **signed exports** at the inner and outer boundaries. Each contains mass, radial momentum flux integrated over time (including pressure), gas energy including gravity, wind mass, and stored ionization energy. Inflow gives positive inner mass and negative outer mass. Export of negative specific energy can be negative. The two rows sum to `state.out` up to roundoff.

Use `wind.residuals(state)` to check conservation. The ionization energy assigned by instantaneous equilibrium is in `state.energy[4]`. NEI draws changes in that energy from the gas and photons. A closed budget alone cannot guarantee accurate ion fractions. Compare the accreted mass, local $4\pi r^2\rho v$, temperature where the inflow cools, and ionic columns as you halve the time step and refine the gas and ray grids separately. An unresolved cold layer can hide large abundance errors even at nearly constant mass flux. Following a [material surface](radhydro.md#follow-the-edge-of-the-bubble) during the wind helps test mixing between shocked wind and swept halo.
