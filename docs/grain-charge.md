[Dust](dust.md) · [Carbon transfer](../rincewind/dust/charging.py) · [Charging tables](../rincewind/dust/encounters.py) · [Tests](../tests/test_dust_charge.py)

# When does carbon stay on a grain?

Grain charge affects how often a carbon ion hits a grain. **An encounter can neutralize an ion without adding any solid mass.** The local spectrum, electron density and ion distribution constrain the encounter rate. They give much less information about which atoms remain in the solid. Rincewind can estimate the former and lets you prescribe the latter.

## Enabling charge-selective graphite growth

The default [growth law](dust.md) counts geometric collisions. For an experiment with a cold atomic cloud, replace the grain model before setting up the wind.

```python
from rincewind import dust

grains = dust.mixture(net, sizes=8, mixing=True)
grains = dust.charged(grains, net, neutral=0.25, ion=0.01, return_neutral=1.)
```

Give the result to `Medium(dust=grains, implicit=True, ...)` and use non-equilibrium ionization. The numbers in the example are **sensitivity parameters**. Neutral C sticks after 25% of its encounters. C⁺ sticks after 1%. In this example every remaining C⁺ that hits graphite returns to the gas as C⁰. Setting `return_neutral=0.` leaves such ions in their original stage. This option replaces the graphite sticking coefficient. Silicate growth and thermal sputtering are unchanged. Carbon in stages above C⁺ stays in the gas during accretion. Reactions on graphite require existing grains and a cloud temperature at or below 300 K.

Independently, set `hydrogen=1.` in `dust.charged` to return neutral hydrogen after every proton impact on graphite. This is an upper limit. Hydrogen never enters the solid inventory and no H₂ is produced. Both `return_neutral` and `hydrogen` default to zero. With either option enabled, the wind requires implicit NEI so recombination can compete with photoionization during a step.

To inspect one phase, supply its ion inventories in gram equivalents, its `GrainState`, hydrogen nucleus density $n_\mathrm H$ in cm⁻³, gas temperature in K, and the **scalar** local photon flux in photons cm⁻² s⁻¹ in each group.

```python
k0, kplus = dust.impacts(grains, net, ions, state, nH, T, flux)
ions, state, energy = dust.react(grains, net, ions, state, dt, nH, T,
                                cold=1., flux=flux)
```

Rates in s⁻¹ are per gas atom or ion and per graphite size bin. They exclude sticking. H⁺ has the same electrical interaction as C⁺ and a thermal speed larger by the square root of the ratio of the atomic masses. Use `flux=0.` for darkness. `dust.react` includes retention, neutral return and ordinary grain processes. `dt` is in seconds. The standalone function returns the full released binding energy in erg and leaves its disposition to the caller. Without an inventory by charge stage, `dust.growth` and `dust.evolve` cannot apply this law.

## How the charge distribution enters

By default, use the area-weighted radius $a$ and projected area $A$ of each cohort. For neutral carbon the encounter rate per atom is $A\bar v_\mathrm C/V$, where $\bar v$ is the mean thermal speed and $V$ is the gas volume. A positive ion encounters a conducting sphere at the rate for neutral atoms times $J(\tau,Z)$. Here $\tau=ak_\mathrm BT/e^2$ and $Z$ is the signed charge in units of $e$. The [Draine & Sutin collision model](https://articles.adsabs.harvard.edu/pdf/1987ApJ...320..803D#page=3) includes polarization of the sphere. Even a *neutral* grain has $J(\tau,0)=1+\sqrt{\pi/(2\tau)}$ for singly charged projectiles.

Electrons move charge down one state. Ion impacts and emission of photoelectrons move it up. Write $s_e=(1-e^{-a/(10\,\mathrm{\mathring A})})/2$ for the electron attachment probability, $F_g$ for the photon flux, and $Q_{\rm abs,g}$ and $Y_g$ for the absorption efficiency and photoelectron yield. Scale the currents by $n_e s_e\bar v_e$,

$$
\alpha=\frac{\sum_i n_i q_i\bar v_i}{n_e s_e\bar v_e},\qquad
\gamma=\frac{\sum_g F_g Q_{\rm abs,g}Y_g}{n_e s_e\bar v_e}.
$$

Here $q_i$ counts the positive charges of ion $i$. The photoelectric current uses the uncharged graphite yield and a 10 Å electron escape length from [Weingartner & Draine (2001), Eqs. 2, 8–16, 28–30](https://arxiv.org/pdf/astro-ph/9907251#page=7). It uses the [grain absorption model](dust-optics.md) at the actual group energies. The scalar flux reaching each cloud layer already includes absorption by gas and grains.

Obtain a stationary charge distribution from adjacent-state balance,

$$
\frac{p_{Z+1}}{p_Z}=\frac{\alpha J(\tau,Z)+\gamma}{J(\tau,-Z-1)}.
$$

The C⁺ collision enhancement is $\sum_Z p_Z J(\tau,Z)$. Averaging the charge first can give a very different answer. A small population of negative grains can dominate the encounter rate.

## Numerical transfer

The setup routine tabulates the logarithm of the mean enhancement once. It integrates the Maxwellian collision rates numerically for each $\tau$ and grain charge, using 16-point Gauss–Laguerre quadrature above the Coulomb barrier. It normalizes the stationary probabilities in logarithms. The three coordinates of the interpolation table are $\ln\tau$, $\ln\alpha$ and $\ln[1+100\gamma\tau/(1+\tau)]$. The variable charge range extends to $|Z|=\lfloor40+24\tau\rfloor$. The table has 97 × 13 × 97 entries. The default evolution needs one spectral integral and a trilinear interpolation for each graphite cohort. With [`track_area=True`](grain-area.md#light-and-heat), it evaluates the same enhancement at $2K-1$ radii for $K$ graphite bins and integrates the ion impact cross-section over each population. This makes the total rate continuous as grains cross a bin edge.

To see how the quadrature works, measure the projectile energy $\epsilon$ in units of $e^2/a$ and its separation $u$ in grain radii. Above the barrier $\theta$, the product of $\epsilon$ and the cross section in units of $\pi a^2$ is

$$
M(\epsilon)=\min_{u>1}\left[\epsilon u^2-Zu+\frac{1}{2(u^2-1)}\right].
$$

Write $u_*$ for the minimizing distance. The derivative of $M$ is $u_*^2$. Integration by parts in the Maxwellian average gives

$$
J(\tau,Z)=e^{-\theta/\tau}
\left[\frac{M(\theta)}{\tau}+\int_0^\infty e^{-x}u_*^2(\theta+\tau x)\,dx\right].
$$

For repulsion, $M(\theta)=0$. For attraction, $\theta=0$. The quadrature solves for $u_*^2-1$. We use the exact neutral-sphere result at $Z=0$.

Let $k_0$ and $k_+$ be the encounter rates summed over all graphite sizes. For retention probabilities $s_0,s_+$ and neutral return probability $b$ conditional on no retention, integrate

$$
\frac{dN_+}{dt}=-k_+[s_++(1-s_+)b]N_+,\qquad
\frac{dN_0}{dt}=(1-s_+)b k_+N_+-s_0k_0 N_0 .
$$

In a standalone call to `dust.react`, the integration at fixed rates is analytic and nonnegative, including equal rates and a step long enough to exhaust either supply. A returned atom can stick in the same step. Each size acquires its share of the accepted atoms according to its separate neutral and ion encounter rates. For mixed bins we solve for the positive radius increment giving that mass gain before translating the radius distribution. The deposited mass and the remaining gas together conserve carbon.

In an implicit wind the gas solver integrates all four reactions together with ionization and ordinary recombination. An atom can ionize and neutralize many times in a step. The added downward rates are $k_+(1-s_+)b$ for C⁺ and $k_+\sqrt{m_\mathrm C/m_\mathrm H}\,b_\mathrm H$ for H⁺. Here $b_\mathrm H$ is the `hydrogen` probability. The ionization network gives the evolving electron count. Graphite rate coefficients use the last solved local photon flux and the initial plasma and grain inventories. If a cold phase has no previous illumination, the solver first computes the radiation field at this initial state. In the absence of free electrons it assumes neutral grains in darkness and suppresses ion capture where photoemission is possible. **Converge the time step** when the spectrum, temperature, electron density or grain area changes rapidly.

The two graphite deposition rates $s_0k_0$ and $s_+k_+$ are diagonal sinks $S_i$ in the stage equations. A change of variables avoids negative abundances or a large matrix solve. Write $N_i^*=(1+\Delta t S_i)N_i^\mathrm{end}$. Divide every outgoing gas rate from stage $i$ by $1+\Delta t S_i$ and solve the ordinary [backward Euler ion equations](../rincewind/radhydro/charge.py) for $N_i^*$. These inventories still sum to the initial supply of gas nuclei for each element. The gas ends with $N_i^\mathrm{end}$ and grains acquire $\Delta t S_i N_i^\mathrm{end}$. Split that final deposit by grain size and update the grain distribution once the gas and radiation converge. For this step the opacity still uses the initial graphite inventory.

### Where does the released energy go?

The evolution uses the binding energies of the supplied atomic network. For H⁺ and C⁺ these are about 13.60 and 11.26 eV. In the default growth law, depositing an ion on a grain records its binding energy directly in the escaping infrared budget.

In implicit NEI, **both deposition and neutral return** on graphite decrease atomic binding energy. The heat equation already credits that energy to the gas. By default the model passes the same energy to the grains through their [thermal balance](dust.md). Collisions can return part of it to the gas. The rest leaves as thermal infrared light. Set `gas_heat` between zero and one to keep that fraction of the energy directly in the gas. The transfer to grains is a debit in `dust_heat`. It has no associated group photon, photoelectric yield, momentum transfer or recoil. No recombination photon is added to the ionizing radiation. The partition is a prescription for a completed neutralization cycle. The model has no time-dependent electrostatic energy, chemical binding energy of the solid or spectrum of ejected atoms.

## Numerical and physical accuracy

We compared the C⁺ impact rate against a discrete charge calculation including charge-dependent electron emission, detachment and multiply charged projectiles. The test covers 98 cold environments at 0.206–2.94 kpc in models of M82, using 56 photon groups and eight graphite sizes. The enhancement over geometric collection ranges from 0.91 to 41, with median 22. The total rate differs from the reference by at most 0.62%. Graphite charge amounts to less than $2.1\times10^{-7}$ of the free electrons. The longest grain charge correlation time is eight hours. Subdividing the size distributions in these clouds changes the rate by up to 7%, and resolving the incident spectrum through a uniform cloud at fixed ion fractions can nearly double it. These numbers apply to this particular sample. Strong photoelectron production can make the relative error much larger when the ion encounter rate is small.

## Physical limits

- The model assumes a stationary distribution on conducting carbon spheres, comoving thermal projectiles, a fixed grain work function of 4.4 eV and negligible net charge stored on solids. It estimates the photoelectron current at zero grain charge. Escape thresholds shifting with grain charge, detachment of excess electrons and multiple electrons emitted after a hard photon are omitted. These approximations can fail close to the photoelectric threshold and for very small grains. The pressure and photoelectric gas heating routines keep their original prescriptions.
- The upward charging current counts each incoming ionic charge as an independent transfer, following the [Weingartner & Draine charging prescription](https://arxiv.org/pdf/astro-ph/9907251#page=13). This requires mostly singly charged ions. It does not adjust the current when the user varies the probabilities for returning neutral C and H. For example, omitting the proton current changes the C⁺ encounter rate by up to 19% in a test of cold M82 clouds. Recombination on silicates and the gas-phase removal of other ions are omitted.
- Electron transfer from graphite to H⁺ is energetically allowed under the simplest comparison of grain and atomic ionization potentials. Adding the work of separating the proton from its electrical image near the surface gives [a much stricter criterion](https://arxiv.org/pdf/astro-ph/0105237#page=2) that is sensitive to the assumed atom–surface distance. Use `hydrogen` to test this uncertainty. There is no calibrated probability of prompt atomic return.
- The numerical table clips $10^{-4}\le\tau\le18$, $0.003\le\alpha\le0.1$ and $0\le\gamma\tau/(1+\tau)\le32$. The spectral calculation uses a minimum radius of 10 Å. There is no model for PAH chemistry or the survival of grains that small.
- A cloud with only one layer assigns each ion and grain the same mean local illumination. Depletion in a shielded core and photoemission at its surface can be very different. The accuracy of charge equilibrium at a specified spectrum does not test that spatial approximation.
- A low grain temperature does not establish permanence of an adsorbed atom. [Bossion et al. (2024)](https://arxiv.org/abs/2411.06125) and [Esmerian et al. (2026)](https://arxiv.org/pdf/2607.14237#page=14) study neutral impact on bare *amorphous* carbon. They give motivation for testing subunit probabilities. They cannot calibrate growth of irradiated graphite in a wind. The [grain-assisted recombination model](https://arxiv.org/pdf/astro-ph/0105237#page=2) distinguishes neutralization from retention. We do not assume that charge transfer makes a lasting bond. Changes in surface chemistry, grain temperature, hydrogenation, ice mantles, CO formation and chemical desorption require additional inputs.
