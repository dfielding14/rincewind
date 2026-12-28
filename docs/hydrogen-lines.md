[Manual](README.md) · [Balmer example](balmer.md) · [Lyα transfer](lyman.md) · [Code](../rincewind/radiation/hydrogen.py)

# Hydrogen lines from cold, ionized gas

A cloud that cools faster than it recombines can emit Hα even at 100 K. How many photons will it produce per capture? The answer depends on temperature and on whether photons from the higher Lyman lines are reabsorbed by hydrogen.

~~~python
from rincewind.radiation.hydrogen import ENERGY, recombination

ne, np_ = 1., 1.                      # electrons and protons per cm³
for T in (100., 10000.):
    r = recombination(T, case="B")    # collisionless cascade
    print(T, r.rates[1] / r.alpha_b) # Hα photons per excited-state capture
    j = ne * np_ * r.rates * ENERGY  # Lyα, Hα, Hβ, Hγ in erg cm⁻³ s⁻¹
    print(j[2])                       # Hβ
~~~

The Hα yields are 0.69 and 0.45. At 10,000 K the Hβ coefficient is about $1.24\times10^{-25}$ erg cm³ s⁻¹, as in the [wind example](balmer.md). Apply the rates at the local electron temperature, multiply by the local $n_e n_p$ and occupied volume, then sum over phases. A fully neutral phase produces no recombination light. The function does not solve the ionization balance.

Case A lets every Lyman photon leave its source. Case B assumes that hydrogen recycles every transition from $np$ to $1s$ with $n>2$. For example, a $3p$ atom has a 0.118 probability of directly producing Hα. If Lyβ is absorbed over and over, that probability becomes one. Both cases count Lyα *production* at $2p$. Transfer through gas and dust sets the [escaping luminosity](lyman.md). An existing emission spectrum can already include these photons. Replacing its line contribution requires subtracting the old one.

## How many shells do you need?

The code integrates the Milne relation over Maxwellian electron energies for every orbital angular momentum $\ell$. It uses the [Storey & Hummer radial integrals](https://data.mendeley.com/datasets/9yf88mmf9d/1) in the form given by [Salgado et al., appendices C and D](https://arxiv.org/pdf/1609.06938#page=43). For each excited state it adds the line yield of each allowed decay to that of the receiving state, weighting by the decay probability.

`captures[n-1]` is the direct coefficient into shell $n$, in cm³/s. It includes the ground state in both cases so that you can calculate $\alpha_A=\alpha_B+\alpha_1$. `photons[n-1]` gives the eventual emission from captures into $n$. The code assumes that $2s$ decays by two-photon emission and $2p$ produces Lyα.

Cold electrons often enter high shells. `tail` estimates the omitted capture coefficient by integrating [Seaton’s leading Kramers term](https://doi.org/10.1093/mnras/119.2.81) from $N+1/2$ to infinity, taking the Gaunt factor to be one. `rates` assigns these captures the mean line yields in the last eighth of the resolved shells, with at least four shells in the average. Check this approximation by doubling `shells`. Vary `samples` separately to check energy quadrature.

~~~python
for N in (48, 96, 192):
    r = recombination(50., shells=N)
    print(N, r.tail/r.alpha_b, r.photons[:, 1].sum(), r.rates[1])
~~~

At 50 K, about 18% of excited-state captures lie above shell 48. For 48, 96 and 192 resolved shells, the estimated Hα coefficients are $7.69$, $7.73$ and $7.74$ in units of $10^{-12}$ cm³/s.

The sum over resolved shells is a lower bound for this cascade. With an independent value of $\alpha_B$, each line’s missing coefficient is at most

$$
\alpha_B - \sum_{n=2}^{N}\alpha_n.
$$

Each downward cascade emits at most one photon in a given line. Compare the sum plus the estimated tail with [Hummer’s zero-density totals](https://adsabs.harvard.edu/pdf/1994MNRAS.268..109H#page=2), allowing for numerical error. For Lyα and Hα in the collisionless limit, [Ledos et al., appendix C](https://arxiv.org/html/2604.16294v2#A3.SS1) provide an independent comparison down to 78 K.

## Could collisions change the cascade?

Compare `recombination(50.)` with `recombination(50., protons=1.)`. The latter lets protons change $\ell$ within each shell from $n=3$ upward. It uses the resolved [modified Pengelly–Seaton rates of Badnell et al., equations 3–7, 19 and 22](https://arxiv.org/pdf/2108.09166#page=2). The plasma has equal electron and proton temperatures and densities. Both Debye screening and the radiative lifetime limit the encounter distance. The lifetime includes the ground-state transition even in case B. Reverse rates satisfy detailed balance. In the rapid-collision limit, the sublevels at fixed $n$ acquire statistical weights $2\ell+1$.

Use this option as a sensitivity test. In particular, the calculation always uses **spontaneous radiative capture**. Angular redistribution alone cannot account for changes in the total capture rate with density. It omits collisions changing $n$, three-body recombination, collisional ionization, population changes in $2s$ and $2p$, stimulated emission and pumping. [Hummer, table 2](https://adsabs.harvard.edu/pdf/1994MNRAS.268..109H#page=4) and [Guzmán et al.](https://arxiv.org/abs/2504.07789) discuss finite-density effects. Use a full level-population model when they matter.

The calculation accepts one temperature from 10 to 10,000 K. Use a small grid and interpolate if you need many evaluations. It leaves the default wind chemistry and emissivities unchanged.

The [tests](../tests/test_radiation_hydrogen.py) compare a proton rate limited by Debye screening with [Vrinceanu et al., equation 5 and table 1](https://arxiv.org/pdf/1907.00972#page=6). They also check the rapid-collision limit, the effect of a short lifetime, line branching and the 100 K and 10,000 K coefficients.
