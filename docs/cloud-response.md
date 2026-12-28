[Radiating clouds](radiating-clouds.md) · [Internal motions](cloud-internal.md) · [Confinement in M82](m82-cloud-pressure.md)

# How fast can a cloud change size?

A rapid rise in wind pressure pushes on the cloud surface before a wave can cross the interior. Rapid cooling can likewise leave the interior underpressured. The density then depends on the history of compression and expansion. It affects recombination, line emission, shielding, drag and mass transfer.

Instantaneous pressure balance is the default, as in the wind model of [Fielding & Bryan (2022)](https://arxiv.org/abs/2108.05355). To let a cloud retain its volume during short pressure or heat pulses, set `Medium(response=1./3., ...)`. This adds one transported volume per cloud layer. The example uses the same hydrogen network, mechanical power, starlight and cooling light for both choices.

~~~python
from examples.radiating_clouds import cluster
from rincewind import radhydro as rh

for b in [None, 1./3.]:
    wind, state = cluster(cells=48, response=b)
    q = wind.phases(state)
    m = q["mass"][:, 1:]
    nH = (m*q["nH"][:, 1:]).sum()/m.sum()
    star, emitted, absorbed, escaped = state.photons.sum(axis=1)
    print(b, nH, absorbed/(star+emitted), state.medium.peak_filling)
    if b is not None:
        print((m*q["cloud_pressure_ratio"]).sum()/m.sum())
~~~

New clouds launch in balance. To seed a different initial pressure, use `rh.CloudSeed(density, temperature=T, pressure_ratio=x)`. Here `density` is cloud mass per **shell** volume in g/cm³. The ratio $x=P_c/P$ sets the internal density at the specified temperature and turbulent support. Both pressures include isotropic turbulent pressure. A scalar or an array broadcastable over streams and shells is accepted.

## What changes in the cluster wind?

The [example](../examples/radiating_clouds.py) injects one solar mass of clouds over 20,000 years. These runs use the FB22 exchange rates, two layers, two ionizing bands and one flared lobe. Density and speed are mass-weighted over cloud material still in the lobe. The absorbed fraction counts photons from stars and cooling gas over the full history.

| Shells | Response | Cloud mass [$M_\odot$] | $n_{\rm H}$ [cm⁻³] | Speed [km/s] | Absorbed |
|---:|:---|---:|---:|---:|---:|
| 24 | $b=1/3$ | 0.6128 | 450 | 73.4 | 0.786% |
| 48 | $b=1/3$ | 0.6027 | 417 | 74.7 | 0.796% |
| 96 | $b=1/3$ | 0.5993 | 413 | 75.0 | 0.808% |
| 192 | $b=1/3$ | 0.5980 | 413 | 75.1 | 0.815% |
| 192 | Instantaneous | 0.6240 | 502 | 70.6 | 0.595% |

On the finest grid the clouds with finite response are underpressured on average, with a mass-weighted $p_l/P$ of 0.842. Their summed surface area is larger by 13%. Both growth and shedding increase, from 0.118 to 0.134 $M_\odot$ and from 0.494 to 0.536 $M_\odot$, respectively. Less cloud mass remains. The ensemble mean neutral hydrogen column in the clouds along the lobe axis falls from $2.58\times10^{18}$ to $2.43\times10^{18}$ cm⁻², even as more photons are absorbed. The wind as a whole remains transparent to most ionizing photons.

The peak cloud filling is below 1.22% in all rows. At 48 shells and $b=1/3$, reducing `Wind(change=.1)` to `change=.025` gives $0.6041\,M_\odot$ and 0.792% absorbed. With the original time step control, four and eight layers each give $0.6029\,M_\odot$, but the absorbed fraction drops to 0.783% and 0.769%, respectively. The absorbed fraction is more sensitive to resolving the surface than the mass is.

Switching the pressure model also changes the numerical pressure gradient and the treatment of work. At 48 shells and two layers, taking $b=10^{-8}$ recovers $0.6288\,M_\odot$ and 0.581% absorbed. The default gives $0.6280\,M_\odot$ and 0.579% absorbed. Varying $b$ from 0.1 to 1 lowers the mean density from 483 to 325 cm⁻³ and raises absorption from 0.676% to 0.909%. The response time of real clouds is uncertain.

## A surface speed from a pressure wave

Write $V_l$ for the actual volume and $E_l$ for the thermal plus turbulent energy of layer $l$ in one stream and shell. The mass is $M_l$ and the cloud count is $N$. Then

$$
\rho_l=M_l/V_l,\qquad p_l=(\gamma-1)E_l/V_l,\qquad
R=\left(\frac{3\sum_l V_l}{4\pi N}\right)^{1/3}.
$$

At fixed mass, with ambient pressure $P$ and net heating rate $\dot Q_l$,

$$
\dot V_l=\frac{(p_l/P-1)V_l}{\gamma\tau},\qquad
\dot E_l=\dot Q_l-P\dot V_l.
$$

The surface work uses the **exterior** pressure. The pressure difference produces entropy at a rate given by $T_l\dot S_l-\dot Q_l=(p_l-P)\dot V_l\ge0$ at fixed composition. This assumes the unresolved motions dissipate. Internal turbulent energy $K_l$ responds reversibly, conserving $K_l V_l^{\gamma-1}$ during the mechanical adjustment.

The layers share a time $\tau=bL(x)\sum_l\Delta R_l\sqrt{\rho_l/(\gamma P)}$, where $x=\sum_l p_lV_l/(P\sum_l V_l)$ and $\Delta R_l$ is the layer thickness in one cloud. For $\gamma=5/3$,

$$
L(x)=
\begin{cases}
\sqrt{(4+x)/5}, & x\le1,\\
\sqrt{x}\,(1+x^{-1/5}+x^{-2/5}+x^{-3/5}+x^{-4/5})/5, & x>1.
\end{cases}
$$

Near balance $L=1$ and `response` gives $b$ in radial sound crossings. At constant exterior pressure and zero heating a small volume disturbance decays on this time. For a uniform sphere with $b=1/3$, $\dot R$ equals the initial surface velocity of the [ideal-gas shock or rarefaction](https://www.clawpack.org/riemann_book/html/Euler.html) at imposed pressure $P$. In particular expansion toward vacuum approaches $3\sqrt{\gamma p_c/\rho_c}$. Larger $b$ slows the response. This wave argument fixes the **initial** speed for a uniform, initially stationary interior. Using it throughout a cloud's evolution is an approximation.

## Work, light and mass transfer

The energy carried by a layer in the dilute wind is $B_l=E_l+P V_l$. Following a cloud with velocity $u$ gives $\dot B_l=\dot Q_l+V_l(\partial_tP+u\,\partial_r P)$. The force on the stream is $-\sum_l V_l\partial_r P$, with opposite recoil on the gas. **The spatial work cancels in the stream's total energy** when bulk kinetic energy is included. Only $\sum_l V_l\partial_tP$ must be exchanged with the diffuse gas. Crossing a steady pressure jump changes $P V_l$ immediately and costs bulk kinetic energy if pressure rises. Compression of the gas inside the cloud takes time. Finite response uses piecewise linear pressure between shell centers to integrate jumps. The default uses $P\,\partial_r\ln P$.

During a chemical step of length $\Delta t$ the solver freezes $\tau$ and uses the final exterior pressure $P_1$. With $a=\Delta t/(\Delta t+\gamma\tau)$ and net heat $Q_l$ over the step,

$$
V_{l,1}=(1-a)V_{l,0}+a(\gamma-1)E_{l,1}/P_1,\qquad
[1+(\gamma-1)a]E_{l,1}=E_{l,0}+Q_l+aP_1V_{l,0}.
$$

These equations give heating at fixed volume when $a\to0$ and pressure balance when $a\to1$. At fixed shell volume and diffuse turbulent energy, a diffuse heat deposit $Q_h$ changes the diffuse thermal energy by $Q_h/[1+(\gamma-1)f_0]$, where $f_0$ is the initial cloud volume fraction. The remainder funds $\sum_l V_{l,0}(P_1-P_0)$ over all streams. Temperature floors also pay this work. In `implicit=True` the trial density, temperature, populations and radiation field update together.

- At fixed ion and grain inventories, optically thin absorption and the ensemble mean ion column are independent of radius. Thick clouds intercept light in proportion to $\pi R^2$. Compressing a uniform cloud to half its radius quadruples its individual column and quarters its thick absorption area. Recombination and the subsequent ensemble mean column can change.
- Drag uses the current radius and mean internal density. [Skin exchange](cloud-skin.md) uses the actual surface density. Densities are frozen during the mass-transfer step. Newly condensed gas enters in balance at the receiving thermal temperature. Stripping returns the donor's actual energy and volume work. Pressure disequilibrium changes this return by $(P-p_l)V_l$ relative to returning $\gamma E_l$.
- [Detached gas](stripped-gas.md) carries the donor volumes. Bulk motion lost during mixing supplies heat and any prescribed turbulent driving at fixed volume. [Line trapping](line-trapping.md) is available for uniform and layered clouds.
- [Clouds that split or merge](cloud-collisions.md) share their volume by layer. Merger stirring takes place at fixed volume before the pressure adjusts.

## When to use it

Use `rh.cloud_checks(wind, state, previous=earlier)` to compare the surface speed required for balance with the sound speed. At constant mass, a warning sign is $t_s|D\ln P/Dt-\dot Q/E|/(3\gamma)\gtrsim1$, where $D/Dt$ follows the cloud and $t_s$ is its radial sound crossing time. Near balance with slowly varying forcing, the expected fractional pressure error is $x-1\simeq\tau(\dot Q/E-D\ln P/Dt)$. A [spherical M82 example](m82-cloud-pressure.md#a-dilute-population-can-still-expand-too-slowly) requires surface speeds of order the sound speed even with small cloud volume fractions.

With finite response, `cloud_checks` reports `pressure_ratio` averaged by volume, `response_time` in seconds and `response_motion` signed in units of $R/t_s$. `wind.phases` also returns `cloud_pressure` in dyne/cm² and `cloud_pressure_ratio` by shell and cloud layer. Look for large differences between surface and interior.

**Keep the cloud volume fraction small in the dilute model.** The diffuse gas there occupies the full shell in the pressure and density calculation. At prescribed pressures and filling fraction $f$, the thermal plus isotropic turbulent energy budget including $P V_l$ exceeds that for complementary phase volumes by a fraction $\gamma f/(1-f+f\bar x)$, with $\bar x$ the volume-weighted pressure ratio of all the clouds. In balance this is $\gamma f$. A finite adjustment time does not remove this error or justify extrapolation to $f\sim1$.

For independent cloud streams, combine `response` with `displacement` to [compress the diffuse wind as the clouds expand](cloud-compression.md). This requires isotropic pressure and a positive effective viscosity.

The model omits wave propagation through the interior, rebound, self-gravity and stresses between different cloud centers. Each layer responds directly to the same exterior pressure. If $R|\nabla\ln P|\gtrsim1$, even the surface pressure varies appreciably across one cloud.

The pressureless streams can accumulate in narrow shells. Their equations are weakly hyperbolic. A center velocity fluctuation with wavenumber $k$ can drive a concentration fluctuation growing as $kt$. If the centers move with a gas pressure wave, the concentration response can grow as $(kt)^2$. Internal pressure support does not oppose concentration of cloud centers.

Check radial resolution, layer count, the time step and sensitivity to $b$. The implicit work step is first order. For example, in the fast-response limit a pressure cycle $P\to rP\to P$ taken in two steps without heat leaves a fractional excess energy $(\gamma-1)(r-1)^2/(\gamma^2 r)$. Resolve repeated pressure changes even if the global energy residual is tiny.

## Could slow expansion explain the optical densities in M82?

[Xu et al.](https://arxiv.org/pdf/2310.00094#page=3) find $n_e\propto r^{-1.17}$ and adopt $u=600$ km/s beyond 0.7 kpc. Suppose the radial trend traces **one uniform ionized sphere of constant mass and composition**. Then $R\propto r^{1.17/3}$. Take $T=10^4$ K, mean particle mass $0.60\,m_p$, thermal support alone and $b=1/3$. Equating the required expansion speed to the surface response gives

$$
\frac{1.17\,uR}{3r}=3c_c\left[1-(P/p_c)^{1/5}\right],
\qquad c_c=15.1\ {\rm km/s}.
$$

Assign the [XRISM nuclear hot wind fluxes](https://doi.org/10.1038/s41586-026-10231-1) of $7\,M_\odot/{\rm yr}$ and $4\times10^{42}$ erg/s to a **spherical supersonic** wind at 2 kpc. Its [maximum isotropic pressure](m82-cloud-pressure.md) gives $P/p_c\le0.254$. The surface then expands at least 10.9 km/s and the required radius is **at least 93 pc**. At $n_e\simeq53$ cm⁻³ and $\rho_c=1.2\,m_p n_e$ this implies $m_c\gtrsim5.3\times10^6\,M_\odot$ and a thermal virial ratio of at most 2.8. Gravity would deserve attention.

The optical radii [inferred by Xu et al. using a covering fraction from other galaxies](https://arxiv.org/pdf/2310.00094#page=9) are below 1 pc. Our expansion law would require $P/p_c\ge0.987$ for such a small sphere. Pressure lag alone gives little relief.

**Geometry matters.** If the same hot fluxes occupy the [Hα bicone](https://arxiv.org/pdf/2310.00094#page=4) with total solid angle $0.8\pi$, the pressure bound rises fivefold. A supersonic wind can then supply the required pressure up to a local Mach number of about 1.2. This follows from [the pressure as a function of speed](m82-cloud-pressure.md) with $\mathcal M^2=3y^2/(1-y^2)$ and $y=v_h/\sqrt{2L_h/\dot M_h}$. A bright skin on a larger structure need not trace the mass density of that structure. Population changes, projection and mass exchange can also invalidate the assumed density history.
