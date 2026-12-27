[Dust](dust.md) · [Manual](README.md)

# How grains exchange heat with the gas

The functions in `rincewind.dust.thermal` return **power per cell** [erg/s] for the
current grain masses and counts. The gas gains $P_{\rm pe}-P_{\rm coll}$.
If grains reradiate all the heat they receive, the infrared power available
from these channels and photon absorption is
$P_{\rm abs}-P_{\rm pe}+P_{\rm coll}$. Count absorbed photons only once.

## Photoelectric heating

`photoelectric(model, grains, absorbed, flux, ne, T)` takes the dust power
absorbed in each group [erg/s], the angle-integrated photon flux
[cm⁻² s⁻¹] in that group, the electron density [cm⁻³] and gas temperature [K].
The flux sets the grain charge. The absorbed power sets the heating budget.
Each grain population receives a share of each group's power proportional to
its absorption cross section. Scattered photons do not enter this budget.

Only groups with representative energies $6\le h\nu<13.6$ eV enter either
the heating or charging calculation. **An ionizing-only spectrum gives zero
photoelectric heating.** To model this process, include stellar or diffuse
far-ultraviolet photons in the transport. Resolve the spectrum near the
grain work functions and the hydrogen edge when testing convergence.

We use the surface yield and parabolic electron energy distribution of
[Weingartner & Draine (2001), Eqs. 2 and 8–17](https://arxiv.org/pdf/astro-ph/9907251),
with the fixed photon attenuation length of 100 Å used by
[Bakes & Tielens (1994)](https://doi.org/10.1086/174188). The electron escape
length is 10 Å. The work functions $W$ are 4.4 eV for graphite and 8 eV for
silicate. With $q=e^2/a$ and grain radius $a$, the neutral threshold is
$I_0=W+q(1/2+0.6\,{\rm Å}/a)$.

For a photon above threshold, let $D=h\nu-I_0+q$ and
$r=\max(0,h\nu-I_0-eU)/D$. For surface yield $Y_s\le1$, the number of
electrons escaping per absorbed photon and their total kinetic energy are

$$
Y=Y_s r^2(3-2r),\qquad
E_{\rm gas}=Y_s D r^3(1-r/2).
$$

We use **one continuous, nonnegative potential** $U$ per grain population.
If emission from a neutral grain exceeds electron capture, we solve for
the positive potential at which the two rates balance. The capture rate per
grain is $\pi a^2 n_e\sqrt{8kT/(\pi m_e)}\,s_e(1+eU/kT)$ with
$s_e=(1-\exp[-a/(10\,{\rm Å})])/2$ from Weingartner & Draine, Eq. 30.
Otherwise we use $U=0$. In the absence of electrons there is no sustained
photoelectric heating. The parameter `pe` multiplies the heat transferred to
the gas after this calculation and must lie between zero and one.

For neutral graphite, 10 eV photons and `pe=1`, the heat fractions are
2.41% at $a=0.01\,\mu{\rm m}$ and 0.90% at $a=0.1\,\mu{\rm m}$. A positive
potential lowers these fractions. The model keeps $D$ and $Y_s$ at their
neutral values while shifting the electron energy by $-eU$. It omits ion
currents, negative and discrete charge states, charge fluctuations and
photoelectrons from extreme-UV or X-ray absorption. It adds no population
of polycyclic aromatic hydrocarbons (PAHs). The graphite yield itself is
uncertain and was calibrated using coronene. Extending the size grid down
to molecular sizes does not supply a PAH charge or abundance model.

## Collisional cooling

`collisions(model, grains, ne, nH, T, Tdust=0.)` returns the gas power
transferred to grains. Supply number densities [cm⁻³] and temperatures [K].
For $N$ grains of radius $a$, the contribution before multiplying by
`cooling` is

$$
N\pi a^2\,2k(T-T_{\rm dust})
\sum_{i=e,{\rm H}} n_i \sqrt{\frac{8kT}{\pi m_i}}\,h_i(a,T).
$$

The deposited fractions $h_i$ come from
[Dwek (1987), Eqs. 1–8](https://adsabs.harvard.edu/pdf/1987ApJ...322..812D).
Hydrogen deposits up to $133(a/\mu{\rm m})$ keV per impact. Electrons
deposit at most 87.5% of their energy after reflection, and less when
their stopping range exceeds the grain mass column $4a\rho_{\rm solid}/3$.
We fit the Maxwellian average of Dwek's electron losses with a smooth
rational function of column divided by stopping range at $kT$. The fit
retains the dependence on solid density and the reflection limit. An
alternative [three-branch fit used by Eatson et al. (2022), Eq. 16](https://doi.org/10.1093/mnras/stac3000)
uses radius and temperature alone and approaches full deposition.

For equal solid masses, grains ten times smaller cool the gas ten times
faster when electrons stop inside both sizes. Once electrons pass through
both, energy deposition scales with column and the two rates per gram
approach one another. At $10^7$ K, the ratio of electron cooling for
0.01 and 0.1 μm graphite is about 2.8.

The fit differs from direct integration by at most 2.26% on a logarithmic
grid of 251 temperatures from $10^4$ to $10^9$ K and 201 mass columns from
$10^{-7}$ to $10^{-3}$ g/cm². This checks the fit to Dwek's model.
Physical uncertainties are larger. The stopping data cover 20 eV to 1 MeV.
The calculation assumes nonrelativistic Maxwellian particles, negligible
drift, a geometric impact cross section and atomic hydrogen. It omits He
and heavier projectiles. In cool gas, incomplete thermal accommodation,
molecules and the grain potential can all change the exchange appreciably.
The standalone collision rate assumes $T_{\rm dust}\ll T$. Supplying a common dust temperature
gives a signed approximation that vanishes at equal temperatures.
The coupled calculation [solves for this temperature](dust-infrared.md)
and uses [area-weighted radii](dust-evolution.md#mixing-fresh-and-eroded-grains) for mixed size bins.

[Tests](../tests/test_dust_thermal.py) independently integrate the electron
stopping and emission laws and check the energy budget and size limits.
