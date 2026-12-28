# Infrared emission from small grains

A single ultraviolet photon can heat a nanometre grain far above its mean temperature. The time spent cooling and the chance of absorbing another photon both affect its infrared colors. Use `rincewind.dust.stochastic` to compute a stationary spectrum for each size and material in a snapshot. This NumPy calculation leaves the wind's [energy and momentum budgets](dust.md) unchanged.

## From hits to a spectrum

This example uses an illustrative far-infrared absorption law for a 5 nm graphite grain. One hit deposits 8 eV every 100 seconds on average.

```python
import numpy as np
from scipy.integrate import trapezoid
from rincewind.dust import stochastic as grain
from rincewind.radiation.atoms import EV, M_H

mass = 4*np.pi/3 * 2.2 * (5.e-7)**3                  # g
nu = np.geomspace(1.e10, 1.e15, 400)                  # Hz
area = mass * 1.8 * (nu/(grain.C/.05))**2             # cm²
T = np.r_[0., np.geomspace(2., 500., 300)]             # K
E = grain.bulk_energy(T, mass/(12*M_H), "graphite")    # erg
spectra = grain.emissivity(T, nu, area)               # erg/s/Hz
L = trapezoid(nu*spectra, np.log(nu))                 # erg/s
p = grain.probability(E, L, 8*EV, .01)
spectrum = p @ spectra                                # erg/s/Hz per grain
```

For incident photon flux in groups [cm⁻² s⁻¹], multiply the scalar flux in each group by its absorption cross section [cm²] to get the hit rate. Supply the energy deposited **in the grain** per event. A distribution of electron impacts can be represented by more deposit and rate pairs. Use the [size-dependent tables](dust-tables.md) for graphite and silicate. Multiply mass absorption opacity by the mass of one grain to get its cross section. Multiply the final spectrum by the surviving grain count. Sum over sizes and phases before comparing with broadband data.

The bulk energy uses the graphite and silicate Debye models in [Draine & Li (2001), Eqs. 33–34](https://arxiv.org/pdf/astro-ph/0011318). A branch of dimension $n$ has normalized mode density $n x^{n-1}$ on $0<x<1$. See also [Richie & Hensley (2026)](https://arxiv.org/abs/2510.16861). For a small polycyclic aromatic hydrocarbon (PAH), construct $q$ with `pah_modes(carbon, hydrogen)` and invert `mode_energy(T, q)` to find the temperature at each energy. For Eq. 32 of Draine & Li, begin the excited grid at $q_1$ and use $T=q_1/(k\ln 2)$ up to the twentieth mode. Pass `energy=E` to `emissivity` to forbid photons more energetic than the state. Include long enough wavelengths for every excited state to cool. [Draine et al. (2021)](https://doi.org/10.3847/1538-4357/abff51) provide [neutral and ionized PAH cross sections and reference spectra](https://www.astro.princeton.edu/~draine/PAHspec/PAHspec.html). A graphite fragment of PAH size need not have PAH bonds or emission bands.

## Distribution and checks

The grain loses energy continuously at rate $L(E)$ and gains $h_k$ at independent Poisson rates $r_k$. Following the thermal-continuous approximation of Draine & Li, the grain at temperature $T(E)$ emits $4\pi C_{\rm abs}B_\nu[T(E)]$. This neglects discrete cooling photons, stimulated emission, and changes in size, charge or environment during a heating cycle. It also permits heating by subthreshold quanta. Molecular transition probabilities and dissociation require additional physics.

The grid solver balances upward and downward crossings of energy levels. Let $w_i(E)$ be the piecewise linear function equal to one at grid point $i$ and zero at all others. A jump starting at $E_j$ supplies the following power to point $i$.

$$
A_{ij}=\sum_k r_k\int_{E_j}^{\min(E_j+h_k,E_{\max})} w_i(E)\,dE.
$$

Stationarity gives $p_iL_i=\sum_{j\le i}A_{ij}p_j$. Start at the highest point $f$ where $A_{ff}\ge L_f$. Move the excess $A_{ff}-L_f$ to $A_{f+1,f}$, set the initial weight to one and solve upward. Normalize at the end. This adjustment keeps weights positive. It can suppress unresolved low-energy states. On a molecular grid the first gap also affects the residence time near zero.

* The linear functions sum to one. Thus the code checks $\langle L\rangle=\sum r_k h_k$ to a relative tolerance and rejects a grid that loses appreciable power at its upper end.
* The continuous process obeys $2\,\mathrm{Cov}(E,L)=\sum r_k h_k^2$. With negligible truncation, the discrete covariance has an excess $p_f(E_{f+1}-E_f)(A_{ff}-L_f)$, since the linear functions reproduce $E$ exactly. A grid too coarse to resolve the width can therefore yield spurious fluctuations. Check this identity when the width matters.
* Double the energy and spectral resolution separately and check the desired observables. A rare hard photon can dominate a weak band even if it contributes little total power. Use a wider grid to check these tails. A narrow distribution approaches equilibrium emission.

Tests use the exact Laplace transform for linear cooling, the resting probability for constant cooling, nonlinear cooling under frequent hits, and independent limits of the vibrational and Planck models.

## If a hit changes the charge

A photoelectron carries off kinetic energy. Some energy goes into removing the electron and may return later when the grain captures another electron. One large deposit and two smaller deposits can give different peak temperatures even when they supply the same total power. Different charges can also have different emission spectra.

Here is an illustrative neutral and positive pair. An ionizing hit leaves 2 eV in the positive grain. Electron capture returns 5 eV to the neutral grain. The neutral grain cools on a 10 s timescale and the positive grain on a 5 s timescale.

```python
import numpy as np
from rincewind.dust import stochastic as grain
from rincewind.radiation.atoms import EV

E = EV*np.linspace(0., 40., 241)                 # erg
L = E[:, None] / [10., 5.]                      # erg/s
r = np.zeros((2, 2, 2))                         # [start, end, deposit]
r[0, 1, 0] = .01                               # ionizations/s if neutral
r[1, 0, 1] = .02                               # captures/s if positive
p = grain.joint_probability(E, L, EV*np.array([2., 5.]), r)
charge_fraction = p.sum(axis=0)                 # [2/3, 1/3]
radiated_power = (p*L).sum(axis=0)              # erg/s in each charge state
```

For spectral power `F[energy, state, frequency]`, use `np.einsum('ij,ijk->k', p, F)`. Provide the same internal energy grid for all states, converting energy to temperature separately if necessary. Include hits that preserve the state on the diagonal of the rate array. A transition can deposit zero energy. Every charge state must have a path to the first charge index via transitions of positive rate. If one charge state is absorbing, put it first. The environment and the rates in each state are stationary. The caller supplies energy deposits and charge transitions. For example, [Weingartner & Draine (2001)](https://arxiv.org/abs/astro-ph/9907251) estimate rates and escaping electron energies.

The solver distributes each arrival between neighboring grid points to preserve its mean energy. Cooling moves down one interval at rate $L_i/(E_i-E_{i-1})$. Both discretizations broaden the energy distribution. Resolve its width as well as the total power. A hit above the grid ceiling retains its final charge and loses the excess energy. The solver rejects a grid if the fraction of lost power exceeds `tolerance`. The [Grassmann–Taksar–Heyman method](https://doi.org/10.1287/opre.33.5.1107) finds the stationary probabilities by eliminating levels and reconstructing their occupations. Memory is quadratic in the combined number of levels and states. Use `probability` for a single fixed state.

The code checks total power. The tests also check the charge fractions and the first two energy moments against the continuous two-state process. Double the grid resolution and compare the bands of interest. Energy-dependent transition rates, destruction of grains and losses of previously stored vibrational energy lie outside this model.
