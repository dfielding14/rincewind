[Dust](dust.md) · [Implementation](../rincewind/dust/change.py) · [Tests](../tests/test_dust_change.py)

# Grain survival and growth

A parcel's dust history depends on how long it spends in each phase. Evolve the hot gas and cold gas separately. To update a single well-mixed phase, use

```python
from rincewind.dust.change import evolve

solid, delta = evolve(model, solid, gas_nuclei, dt, nH, T, cold=0.)
gas_nuclei = gas_nuclei + delta
```

Supply nonnegative time in seconds, hydrogen nucleus density in cm$^{-3}$ and gas temperature in K. `gas_nuclei` contains **counts in the gas only**, summed over charge states, with hydrogen first. All leading axes broadcast. The final axis indexes elements for the gas and cohorts for the grains. The returned `delta` is positive for erosion. The caller handles charge states and energy exchange.

A cohort consists of $N_i$ spheres of material density $\rho_i$ and total mass $M_i$. Its radius is $a_i=[3M_i/(4\pi\rho_i N_i)]^{1/3}$. The solid composition $b_{ij}$ gives nuclei of element $j$ per gram of material $i$. The update conserves $G_j+\sum_i M_i b_{ij}$ to roundoff, where $G_j$ is the gas count. The count $N_i$ stays fixed until $a_i$ reaches zero, then the cohort is empty. A dust-free parcel needs seeds from another source before accretion can begin.

## Thermal sputtering

`sputtering(model, nH, T)` gives the positive erosion speed $v_i$ in cm/s. At fixed conditions the new radius is $\max(a_i-v_i\Delta t,0)$. The grain lifetime is $a_i/v_i$ and the **initial** mass-loss time $M_i/|\dot M_i|$ is one third as long. Along a trajectory the radii decrease by $\int v_i\,dt$ until destruction. For substeps with different conditions, resolve this integral in time.

By default, $v_i=n_{\rm H}Y_i(T)$ times the `sputter` multiplier. [Choban et al. (2026), Section 3.5.2 and Table 3](https://doi.org/10.1093/mnras/stag1020) fit the [Nozawa, Kozasa & Habe (2006) erosion curves, Fig. 2a](https://arxiv.org/pdf/astro-ph/0605193#page=40) for gas of metallicity $10^{-4}\,Z_\odot$. We use their tabulated polynomials in $\log_{10}(T/\mathrm{K})$ for $\log_{10}[Y_i/(\mu\mathrm{m}\,\mathrm{yr}^{-1}\mathrm{cm}^3)]$, with 31,557,600 s per year. `yield_index` selects carbon (1), MgSiO$_3$ (2) or iron (3). **MgSiO$_3$ supplies only the erosion speed** of the default MgFeSiO$_4$ grains. The returned gas always follows the actual grain composition.

For comparison, index 0 selects [Tsai & Mathews (1995), Eq. 14](https://arxiv.org/pdf/astro-ph/9502053#page=8). With their $\rho_{\rm gas}/m_p$ approximated by $1.4 n_{\rm H}$, the coefficient is $Y=4.48\times10^{-18}/[1+(2\times10^6\,\mathrm{K}/T)^{2.5}]$ cm$^4$/s. We set all erosion speeds to zero below $10^4$ K and hold them fixed above $10^{10}$ K. These bounds prevent polynomial extrapolation. The fits are most useful in hot gas and omit drift, changes in projectile abundances and finite grain size effects.

Lifetimes for an initially $0.1\,\mu\mathrm{m}$ grain at $n_{\rm H}=0.1$ cm$^{-3}$ and unit multiplier illustrate the material dependence. They scale as $a/n_{\rm H}$.

| $T$ (K) | Carbon (Myr) | Silicate (Myr) |
| ---: | ---: | ---: |
| $10^6$ | 5.36 | 3.13 |
| $10^7$ | 1.54 | 0.495 |
| $10^8$ | 1.38 | 0.373 |

## Accretion in shielded gas

`growth(model, gas_nuclei, nH, T, cold)` gives the instantaneous speed of radius growth in cm/s. Set `cold` to the fraction of the phase exposed to conditions favorable to sticking, between 0 and 1. Growth is off by default and requires $0<T\le300$ K, following the cutoff in [Choban et al. (2026), Table 2](https://doi.org/10.1093/mnras/stag1020). A warm cloud at $10^4$ K cannot grow grains in this model. If it contains a dense, shielded core, supply the core's own density and temperature in a separate phase.

For an atom of mass $m_j$, the thermal collision rate per grain is $\pi a_i^2 n_j \sqrt{8 k_{\rm B}T/(\pi m_j)}$, where $n_j=n_{\rm H}G_j/G_{\rm H}$. With sticking probability $S_i$ and shielded fraction $f$, the radius grows at

$$
\dot a_i = \frac{f S_i}{4\rho_i}
\min_{j\,:\,b_{ij}>0}\left[\frac{n_j}{b_{ij}}
\sqrt{\frac{8k_{\rm B}T}{\pi m_j}}\right].
$$

This extends the [key-element prescription of Hirashita (2012), Section 2.1](https://arxiv.org/pdf/1202.1345#page=2) and [Choban et al. (2026), Eq. 9](https://doi.org/10.1093/mnras/stag1020) by selecting the constituent that can supply the **least solid mass per unit area and time**. A heavy element can limit growth even if it is more abundant than a lighter one. A missing constituent stops growth of that material. The model treats gas-phase metals as free atoms and neglects grain charging, sequestration in molecules, coagulation and shattering. Unit sticking with all gas shielded is an optimistic case for neutral grains.

## Shared elemental budgets

The initial surface area gives each element's instantaneous consumption rate $D_j=\sum_i 3M_i b_{ij}\dot a_i/a_i$, omitting empty cohorts. We evaluate growth again with the positive midpoint estimate $G_j^{*}=G_j/(1+\Delta t D_j/(2G_j))$ for $G_j>0$. This yields trial fractional radius increments $h_i=\Delta t\,\dot a_i(G^*)/a_i$.

For each element, find the largest $s_j\le1$ such that

$$
\sum_i M_i b_{ij}\big[(1+s_j h_i)^3-1\big]\le G_j.
$$

Each material uses the smallest scale among its constituents. The cubic has nonnegative coefficients, so reducing a scale preserves all of the bounds. This keeps equal **absolute** radius increments for grains of the same material and sticking probability, even if the gas runs out. An exhausted element leaves unrelated materials free to grow.

The [closed-box test](../tests/test_dust_change.py) starts with equal carbon in gas and grains. With $u=a/a_0$ and $\tau=t\dot a(0)/a_0$, the reference equation is $du/d\tau=2-u^3$. At the time when $u=1.2$ by quadrature, the absolute errors for 8, 16, 32 and 64 steps are $3.20\times10^{-4}$, $8.00\times10^{-5}$, $2.00\times10^{-5}$ and $5.00\times10^{-6}$. A separate test checks that metallic Fe and two silicate sizes can share a finite Fe reservoir.

Second-order accuracy applies with smooth rates and fixed gas conditions. The budget limit ensures nonnegative inventories even for long steps. **Refine in time** to resolve changes in the limiting element, competition between materials, abrupt cooling and passage through the temperature cutoffs. Mixing grains with different histories into one cohort preserves mass and number. Replacing a spread of sizes by its volume-mean radius **overestimates the geometric area** because $\langle a^3\rangle^{2/3}\ge\langle a^2\rangle$ for averages by number.
