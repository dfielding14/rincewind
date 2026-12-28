[Cloud size distributions](cloud-sizes.md) · [Single-mass number law](population.md) · [Source code](../rincewind/population.py)

# Binary events across cloud sizes

Use `Sectional` with increasing launch masses to let clouds split and merge across bins. Each bin carries its own mean mass and radial velocity. Two daughters share the parent's mass equally. A merger produces one cloud of mass $m_i+m_j$. Both event rates default to zero. The following coefficients are illustrative.

```python
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional

sizes = Sizes.power_law(1e-8, 1e-6, bins=6)
events = Sectional(fragment_efficiency=.03, stick_probability=.25,
                   turbulent_speed=.05)
clouds = Clouds(.002, .3, sizes, .0025, population=events)
```

## Breakup

In each populated bin let $m_i=M_i/N_i$, $R_i$ be the radius and $\chi_i$ the cloud to ambient density ratio. The split frequency per cloud is

$$
b_i = \beta\,\frac{\sqrt{(v_h-v_i)^2+(\sigma_i/a)^2}}{R_i\sqrt{\chi_i}}
\max\!\left(0,1-\frac{2m_d}{m_i}\right).
$$

Here $\beta$ is `fragment_efficiency`, $\sigma_i$ is the ambient rms turbulent speed in `s.sigma` (zero by default) and $a=0.6$. With `TurbulentInterface` or `MixingParcel`, breakup uses that law's efficiency and ambient Mach floor. The daughter floor $m_d$ is `destroy_fraction` times the **smallest** launch mass. Splitting stops at twice this floor, or wherever the ambient gas is no hotter than the cloud. The hot–cold exchange law governs subsequent mass gain or loss of the fragments.

[Ghosh et al. (2026), Fig. 3 and Eq. 5](https://arxiv.org/pdf/2510.03552#page=7) used this modified crushing time to describe the boundary between mass growth and destruction in turbulent winds. Using it for binary splitting, the equal daughter masses and the taper are **uncalibrated assumptions**. Applying an exchange law measured for a whole fragmenting cloud to every daughter may count the same increase in surface area twice.

## Encounters

For a uniform, dilute population of spheres, the merger kernel and total change in shell count from binary events are

$$
U_{ij}=\sqrt{(v_i-v_j)^2+u^2},\qquad
K_{ij}=p\,W_{ij}\,\pi(R_i+R_j)^2 U_{ij},\qquad
\dot N=\sum_i N_i b_i-\frac{1}{2V}\sum_{ij} K_{ij}N_i N_j .
$$

$V$ is the shell volume. The factor $1/2$ counts each pair once. `stick_probability` sets $0\le p\le1$. The default $W_{ij}=1$ assumes a constant sticking probability. Rejected encounters leave both clouds unchanged.

`turbulent_speed` sets $u$, the unresolved rms **relative** speed of two clouds in solver velocity units. It is independent of the ambient gas speed $\sigma_i$. At $u=0$ only bins with different mean velocities collide. For constant sticking, using the rms speed bounds the mean encounter speed from above if the random relative velocity has zero mean. Only resolved velocity differences contribute to the recorded collision energy loss, $m_i m_j (v_i-v_j)^2/[2(m_i+m_j)]$ per event. There is no kinetic energy reservoir for $u$.

### An estimate from projected area

Let $D$ be the number of mergers per time and $\alpha=\sum_i N_i\pi R_i^2/V$ the cloud area per volume. Average $pW_{ij}U_{ij}$ over pairs with weights $N_iN_j(R_i+R_j)^2$ to obtain $\bar u$. Expanding the squared radius sum gives

$$
\frac{D}{N}=\alpha\bar u
\left(1+\frac{\langle R\rangle^2}{\langle R^2\rangle}\right)
\le 2\alpha\bar u ,
$$

where angle brackets denote number-weighted means. Equal spheres attain the bound. At volume filling fraction $f$ their fractional count loss rate is $3f\bar u/(2R)$.

For a uniform path of length $L$ with mean intercept count $C=\alpha L$, the loss rate times the advection time $L/v$ lies between $C\bar u/v$ and $2C\bar u/v$. [Xu et al., §§4.2–4.3](https://arxiv.org/pdf/2310.00094#page=8) adopt $v\simeq600$ km/s beyond 0.7 kpc in M82 and **borrow** $C\simeq1.7$ from other galaxies. For an illustrative $\bar u=30$ km/s the range is 0.085–0.17. This compares local timescales. The observed sightline and the flow can span different lengths, and $\bar u$ is unconstrained. Clustering and the attraction caused by cooling inflows in [Gronke & Oh (2023)](https://doi.org/10.1093/mnras/stad1874) can invalidate the geometric estimate.

## Optional radiative sticking

Set `radiative_sticking=True` to reduce the merger probability if shocked gas cools slowly. [Miniati et al. (1997)](https://arxiv.org/abs/astro-ph/9706208) found coalescence in symmetric, radiative head-on collisions of diffuse H I clouds. Asymmetric collisions could disrupt the clouds even with cooling. The following prescription extrapolates that result to wind clouds and omits impact parameter, magnetic forces and collision-induced disruption.

Approximate each encounter by two adiabatic planar shocks at a common initial pressure $P$. The clouds may have different temperatures $T_k=P/\rho_k$, with $k=i,j$. Write $c_k=\sqrt{\gamma T_k}$ and $q=U_{ij}/(c_i+c_j)$. Equal downstream pressures require equal shock Mach numbers $\mathcal M$. The ideal-gas jump conditions give

$$
h=\frac{\gamma+1}{4}q,\qquad
\mathcal M=h+\sqrt{1+h^2},\qquad
\rho'_k=\frac{\rho_k}{1-q/\mathcal M},\qquad
\Delta e_k=T_k\left(\frac{q}{\mathcal M}+\frac{\gamma q^2}{2}\right).
$$

Estimate the time to radiate the excess specific internal energy at the initial post-shock cooling rate. Compare the slower of the two cooling times to the time until either shock crosses a cloud diameter.

$$
t_k=\frac{\Delta e_k}{\rho'_k\Lambda[T_k+(\gamma-1)\Delta e_k]},\qquad
t_x=\frac{2}{\mathcal M}\min\!\left(\frac{R_i}{c_i},\frac{R_j}{c_j}\right),\qquad
W_{ij}=\frac{t_x}{t_x+\max(t_i,t_j)} .
$$

The weight is a smooth **model choice**. It modulates the rate and imposes no additional energy sink. It uses the supplied cooling table directly. With this option, mergers stop if the table is absent or its low-temperature cutoff exceeds either cloud temperature. The [tests](../tests/test_pair_law.py) check the Mach 2 jump conditions and the half-probability case $\max(t_i,t_j)=t_x$.

In [radiating clouds](cloud-collisions.md), turbulent support and a finite pressure response can give the clouds different thermal pressures. Use the actual density of the participating material in $\rho'_k$. The common Mach number is then an approximation. It can be poor for large pressure differences. Inspect the pressure ratios and compare with a constant sticking probability.

## How to constrain the rates

- [Gronke et al. (2022), Figs. 15–16](https://arxiv.org/pdf/2107.13012#page=10) found that large jumps in host clump volume accounted for roughly 10% or less of tracer transitions between snapshots separated by about 0.3 initial sound-crossing times. Their cuts below half or above twice the prior volume can miss equal splits and mergers. These tracer fractions cannot be read as per-cloud event rates.
- [Warren et al., Fig. 9](https://arxiv.org/pdf/2410.11747#page=12) measured mean relative cloud speeds as a function of separation in galactic winds. A constant $u$ ignores this dependence. To estimate it, measure relative motions near contact after removing the drift already represented by $v_i-v_j$.
- [Seidl et al. (2025)](https://arxiv.org/abs/2506.05448) found that closely packed clouds can survive collectively. A shell-averaged density misses correlations between fragments and their neighbors.

For calibration, track cloud identities through successive snapshots. Count splits per unit cloud exposure time and mergers per pair exposure, separately by mass and environment. Check sensitivity to the clump threshold, snapshot cadence, bin spacing and daughter floor.

## Custom binary rates

A JAX-compatible callable with `sectional = True` can return any nonnegative split frequency and symmetric merger kernel in code units. Supply scalars or arrays of shape `(bin, shell)` and `(bin, bin, shell)`, respectively. The solver applies the floor, masks empty bins and multiplies by counts and inverse shell volume. For instance, a constant kernel provides a simple control at fixed volume.

```python
def constant(s, model, cooling):
    return 0., 1e-5  # Inverse time, volume per time

constant.sectional = True
clouds = Clouds(.002, .3, sizes, .0025, population=constant)
```
