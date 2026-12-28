[Rincewind](../README.md) · [Manual](README.md) · [Cloud dynamics](multiphase.md)

# Choose a cloud mass exchange law

Does condensation stop when a cloud catches up with the wind? How fast does a supersonic wind strip clouds? How much momentum does a mixing layer transfer when the cloud mass barely changes? Change one assumption at a time with the `law` argument to [`Clouds`](../rincewind/clouds.py).

| Law | What changes from the default | When the difference matters |
| --- | --- | --- |
| `fb22` | Fielding & Bryan (2022), with both growth and loss | Reference calculation |
| `dutta25` | An empirical minimum inflow speed and isobaric cooling times | Clouds nearly comoving with the gas |
| `ng24-loss` | Replace just the stripping law with that of Nikolis & Gronke (2024) | Large relative Mach number |
| `fb22-net` | Cancel the smaller of the two opposing transfers from both rates | Growth and loss comparable |

Also try [turbulent-interface and mixing-parcel](interface-law.md) for turbulent winds. The latter can follow the [changing area of a cloud](cloud-area.md).

[CloudTail](cloud-growth.md) tracks surviving original mass. It applies pressure to the head and lets diffuse gas condense along the tail. Try it when loss and growth act over different areas.

[StirredTail](inward-mixing.md) keeps this head and tail, and estimates the
inward flux from the relative kinetic energy of the two streams. It includes
the cloud's own internal motions.

All four choices in the table use the same explicit ram-pressure force, donor velocities and energy budget. The laws return **shell totals** $G,L\ge 0$ in mass per time and signed force $F$ in momentum per time. They do not create cloud seeds or change the cloud count directly. Choose a separate [population model](population.md) for fragmentation or coagulation.

```python
from dataclasses import replace
from rincewind.clouds import Clouds
from rincewind.cloud_laws import Dutta25, NG24Loss
from rincewind.wind import simulate

base = Clouds(mdot=.002, velocity=.3, mass=1.e-7, temperature=.0025)
for law in ("fb22", "dutta25", "ng24-loss", "fb22-net"):
    run = simulate(clouds=replace(base, law=law), n=32, end=.006, frames=2)
    print(law, *(run[k][-1] for k in ("cloud_grown", "cloud_shed", "mix_radiated")))

floor_only = replace(base, law=Dutta25(isobaric=False))
longer_lived = replace(base, law=NG24Loss(a=4.))
```

The example injects $1.2\times 10^{-5}$ units of cold mass. The following are cumulative transfers in code units from this short, 32-cell calculation.

| Law | Mass condensed | Mass stripped | Energy radiated by mixing |
| --- | ---: | ---: | ---: |
| `fb22` | $2.78\times10^{-6}$ | $1.84\times10^{-6}$ | $1.46\times10^{-5}$ |
| `dutta25` | $2.66\times10^{-6}$ | $1.85\times10^{-6}$ | $1.24\times10^{-5}$ |
| `ng24-loss` | $2.85\times10^{-6}$ | $1.22\times10^{-6}$ | $1.52\times10^{-5}$ |
| `fb22-net` | $9.77\times10^{-7}$ | $8.55\times10^{-8}$ | $1.96\times10^{-6}$ |

The net-transfer control gives nearly the same gain in cold mass as FB22 and only 13% as much mixing radiation. The Dutta prescription can give *less* total growth despite its minimum inflow speed because the longer cooling time reduces the shear contribution. These results illustrate the differences during startup. They do not establish convergence or the ordering at late times.

In the `wind` and `bubble` commands, add `--cloud-law dutta25 --cloud-params '{"isobaric":false}'` to the usual `--clouds` arguments to run the floor-only case. Omitting `--cloud-params` selects the named law's defaults. [Write a custom law](cloud-api.md) to vary other assumptions.

**Check the cooling cutoff before testing the Dutta floor.** In `bubble` the example cloud temperature of 0.01 lies below the cutoff of about 0.01581. At that temperature only the change of cooling time operates. To test the floor at the cutoff, use `temperature=float(halo_cooling(-2/3).cutoff)` from `rincewind.bubble`. Check `cloud_filling` and repeat with smaller `step_fraction` near the [temperature switch](cloud-events.md). The inflow floor can drive the cloud population beyond the dilute limit.

## Baseline and normalization

Use $M$ for total cloud mass in a shell, $N$ for the effective number of clouds, $R$ for the current radius of one cloud, $\chi=\rho_c/\rho_h=T_h/T_c$, and $w=v_h-v_c$. The code temperature is $T=P/\rho$ in velocity squared, so $c_{s,i}=\sqrt{\gamma T_i}$. Write $v_t=f_{\rm turb}|w|$, $t_{\rm cc}=\sqrt{\chi}R/|w|$ and $\xi=R/(v_t t_{\rm cool,m})$. In the [FB22 law](https://doi.org/10.3847/1538-4357/ac2f41) (equations 21, 29, 33 and 35),

$$
G_0=\frac{3 f_{\rm cool}M}{\sqrt{\chi} R}v_t\,\xi^{\alpha(\xi)},\qquad
L_0=\frac{3 f_{\rm mix}M}{\sqrt{\chi} R}v_t,\qquad
\alpha(x)=\begin{cases}1/2 & x<1,\\1/4 & x\ge 1.\end{cases}
$$

With the defaults $f_{\rm turb}=0.1$, $f_{\rm cool}=f_{\rm mix}=2$, $L_0=0.6 M/t_{\rm cc}$. To match the local coefficients of [Smith et al., *Arkenstone II*, equations 17–24](https://arxiv.org/pdf/2408.15321#page=6), use `replace(base, f_cool=1/3, f_mix=1/3)`. At fixed mixed-gas cooling time both mass rates fall by a factor of six and the drag stays the same. Arkenstone also tracks composition, which affects that cooling time.

**The diagnostics keep the FB22 definitions for every law.** `rates(...).tcool` uses the internal energy at $T_m=\sqrt{T_cT_h}$. `xi` uses this time and is set to zero when $v_t=0$. Check `grow-loss` to determine the sign of mass transfer. With any law, empty shells and shells with $T_h\le T_c$ are inactive. See [cloud dynamics](multiphase.md) for temperature tolerances and remnant removal.

## Condensation after entrainment

[Dutta, Sharma & Gronke (2025), §4.1.2, equation 10 and appendix C](https://doi.org/10.1093/mnras/staf1845) modify the inflow speed in FB22. Their cloud simulations motivate a minimum speed even when the velocity difference vanishes. In `dutta25`,

$$
t_P(T)=\frac{\gamma P}{(\gamma-1)(P/T)^2\Lambda(T)},\qquad
x=\frac{R}{v_t\,t_P(T_m)}=\frac{\xi}{\gamma},
$$

$$
v_{\rm in}=\max\left[v_t\, x^{\alpha(x)},\
f_{\rm sat}c_{s,c}\left(\frac{\ell}{c_{s,c}\,t_P(T_c)}\right)^{1/4}\right],\qquad
G=\frac{3 f_{\rm cool}M v_{\rm in}}{\sqrt{\chi}R},\qquad L=L_0.
$$

The default `Dutta25(f_sat=.19, length=0., isobaric=True)` uses the current radius $\ell=R$ as in their expanding CC85 wind. For their uniform-wind prescription use `Dutta25(f_sat=.075, length=R_initial)`, supplying a **fixed, positive length** in the same units as the mesh. A single fixed length is appropriate only for clouds with a common initial radius. Their two fits illustrate sensitivity to the wind and cloud geometry. Neither coefficient is a universal calibration.

These are local mass laws. We retain the configured FB22 areas and apply the modified growth rate to **all** donor mass, tracer, momentum and energy transfers. Appendix C gives the isobaric time for the mixed gas. We use the same convention for the cold-side time. The two inflows compete through a maximum, so they never contribute twice.

- Set `isobaric=False` to use $t_P/\gamma$ at both temperatures and isolate the minimum-speed effect. Set `f_sat=0` as well to recover FB22.
- At zero slip the shear term vanishes, as do stripping and drag. The minimum inflow can still drive condensation, including with `f_turb=0`. Set `f_cool=0` to disable it.
- The minimum requires cooling at $T_m$ and a table that reaches $T_c$. At $T_c$ equal to the cutoff, use the positive **cooling-side limit** $\Lambda(T_c^+)$. The relative tolerance for this comparison is $10^{-10}$. Below the cutoff the minimum is inactive. This convention estimates how fast gas just above the cloud temperature can cool. It leaves the diffuse gas cutoff unchanged.

## Stripping at large Mach number

[Nikolis & Gronke (2024), §2.2.1, equation 24](https://arxiv.org/pdf/2404.19380#page=4) prescribe a longer stripping time in units of $t_{\rm cc}$ at high Mach number. `ng24-loss` tests their loss term in a **hybrid** with FB22 growth and spherical geometry,

$$
\mathcal{M}_{\rm rel}=\frac{|w|}{c_{s,h}},\qquad
G=G_0,\qquad L=\frac{M}{a\,t_{\rm cc}\sqrt{1+\mathcal{M}_{\rm rel}}}.
$$

With `NG24Loss(a=2.)` and the default FB22 coefficients, $L/L_0=5/(6\sqrt{1+\mathcal{M}_{\rm rel}})$ for nonzero slip. At Mach 3, stripping falls to about 42% of the default. Both rates vanish at zero slip. `f_mix` is unused and `f_turb` affects only growth. Adjust the positive, dimensionless `a` to vary the stripping time.

The full [Nikolis & Gronke wind model](https://doi.org/10.1093/mnras/stae1169) also uses an evolving tail, a different turbulent speed and multiple cloud populations. The hybrid deliberately isolates the loss law.

## What if only the net mass crosses the interface?

The [Cold Gas Subgrid Model of Butsky et al. (2024), equations 14 and 24](https://arxiv.org/pdf/2402.03419#page=4) uses the sign of the net transfer to select a momentum donor. `fb22-net` tests that assumption while retaining the FB22 cloud size, cooling and drag. It is a **control experiment** and omits their distinct cloudlet, cooling and energy prescriptions. With $B=\min(G_0,L_0)$, use

$$
G=G_0-B,\qquad L=L_0-B .
$$

At a fixed local state $G-L=G_0-L_0$. The cloud acceleration changes by $-Bw/M$ and the mixing luminosity by $-B[h_h-h_c+w^2/2]$, with specific enthalpy $h_i=\gamma T_i/(\gamma-1)$. If $G_0=L_0$ only drag remains. Subsequent temperatures, velocities and even net mass histories can therefore diverge.

The [rate tests](../tests/test_cloud_laws.py) check these prescriptions and the comoving exchange budget. In a wind run, also compare the integrated transfers, cloud volume fraction, destruction and energy residual as the grid is refined.
