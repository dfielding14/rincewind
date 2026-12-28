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
