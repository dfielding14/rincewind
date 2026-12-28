[Turbulent pressure](cascade.md) · [Emission from a wind](emission.md)

# Which part of a turbulent wind supplies the photons?

A wind profile gives the mean density, thermal pressure and random speed in a shell. The bright parts can have different temperatures and speeds from the bulk of the mass. Use this **analysis of a saved state** to estimate the bias. It changes neither the wind nor its radiation field.

## Try equal pressure and equal entropy

Suppose density fluctuations double $\langle \rho^2\rangle$ at the same mean density and pressure. Take a line whose emission coefficient is constant over the relevant temperature range. Which temperature do its photons sample?

```python
from rincewind.line_moments import Fluctuations

for exponent in (0., 1., 5/3):
    gas = Fluctuations.polytrope(2., exponent)
    line = gas.line([1.e2, 1.e10], [1., 1.], temperature=1.e6)
    print(exponent, line.coefficient, line.temperature)
```

Each line has twice the smooth luminosity. At constant pressure its photons sample an average of $5\times10^5$ K. At constant temperature they sample $10^6$ K. At constant entropy they sample $1.59\times10^6$ K. All three gases have the same mass-weighted temperature. A real line can favor a much narrower range of temperatures.

Supply `grid` with increasing temperatures in the same units as `temperature`. The `response` has the temperature axis first. It can contain a column per line. The code integrates the linear interpolant of the coefficients in $\ln T$ and sets them to zero outside the table. `coverage` is the smallest retained probability among the three weights used to calculate the line. Even excellent coverage does not guarantee accuracy for rare ions. Check the range and spacing of the atomic data.

### How much energy does compression require?

The example compares states at equal mean pressure. Now start with uniform gas at temperature $T_0$ and density $\rho_0$. Compress and expand it at **fixed parcel entropy** within the same volume. Then $P/P_0=(\rho/\rho_0)^\gamma$. The mean pressure must rise. Where does the extra thermal energy come from?

Let $B=\rho_0 k(\gamma-1)/P_0$ be the ratio of turbulent to thermal energy. Spend a fraction $\eta$ of the turbulent energy on compression. For lognormal density with clumping $c$, volume averaging gives $\langle(\rho/\rho_0)^m\rangle=c^{m(m-1)/2}$. For $\gamma=5/3$ this fixes both the required clumping and the new mass-weighted temperature,
$$c=(1+\eta B)^{9/5},\qquad T_M=T_0(1+\eta B).$$

Use these values with `Fluctuations.polytrope(c)` and `line(..., temperature=T_M)`. At $B=1$ and $\eta=1/4$ the clumping is about 1.49. There is only $3k/4$ left for turbulent broadening. A lognormal distribution allows arbitrarily high pressures in its densest regions. Check how much light comes from that tail and whether such regions could persist in the wind.

## Predict two diagnostics from three gas moments

Suppose $P=\rho k_B T/(\mu m_H)$ with constant $\mu$. The local photon production rate per volume is $n_e n_H \ell(T)$, with both number densities proportional to $\rho$. Angle brackets denote a volume average. The inputs are

$$ c=\frac{\langle\rho^2\rangle}{\langle\rho\rangle^2},
\qquad p=\frac{\langle P^2\rangle}{\langle P\rangle^2},
\qquad z=\frac{\langle\rho P\rangle}{\langle\rho\rangle\langle P\rangle}.$$

Use `Fluctuations(clumping=c, pressure2=p, density_pressure=z)`. The mean pressure divided by mean density gives the **mass-weighted** temperature $T_M$ up to a unit conversion. Weighting by the local emission measure ($n_e n_H\,dV$) gives two exact moment relations.

$$ \langle T\rangle_{\rm EM}=T_M z/c,\qquad
   \langle T^2\rangle_{\rm EM}=T_M^2 p/c.$$

Approximating the shape of the distribution allows us to estimate the light in a general line. Model $\ln T$ under emission measure weighting by a normal variable with variance $s^2=\ln(cp/z^2)$ and mean $\ln(T_M z/c)-s^2/2$. This matches both temperature moments exactly. It does not require the **joint** distribution of pressure and density to be lognormal. For a spectral application of lognormal temperatures see [Wang et al. on M83](https://arxiv.org/abs/2110.06995).

Multiply `line.coefficient` by $\langle n_e\rangle\langle n_H\rangle V$ for the luminosity from a shell of volume $V$. `line.temperature` is the temperature weighted by the emitted photons. Neither this temperature nor the temperature at the peak of the distribution is generally equal to a single temperature fitted to a pair of line intensities. If the table gives zero light, the temperature and dispersion are undefined.

## Infer the width

Let $v$ be the velocity relative to the bulk motion in **one** direction. Supply the mass-weighted rms value of $v$ as `dispersion`. If the motions are isotropic, its square is $2k/3$ for specific turbulent energy $k$. These formulas give the second moment about the bulk velocity. If the photons select one side of the flow, their centroid can shift and the actual variance around it can be smaller. Add thermal and instrumental broadening separately.

In a numerical experiment measure the correlation of $v^2$ with density and pressure. The following example uses $P/\rho$ as the temperature unit.

```python
import numpy as np
from rincewind.line_moments import Fluctuations

rho = np.array([.7, 1.3, 1., .9])
p = np.array([2., 3., 2., 4.])
v2 = np.array([3., 4., 2., 10.])
volume = np.array([.5, .4, .3, 1.2])
gas = Fluctuations.from_samples(rho, p, speed2=v2, weight=volume)
fast = Fluctuations.from_samples(rho, p, weight=volume*v2)

grid = np.geomspace(.01, 100., 401)
line = gas.line(grid, grid, temperature=(volume @ p)/(volume @ rho),
                dispersion=np.sqrt(np.average(v2, weights=volume*rho)),
                speed_weighted=fast)
print(line.dispersion**2, np.average(v2, weights=volume*rho*p))
```

Here the coefficient is proportional to $T$, so the light is proportional to density times pressure. The two answers should agree to the precision of the interpolation. Try coefficients $1$, $T^2$ and $T^3$. Which powers are determined by the measured moments?

The additional moments in `fast` are $c,p,z$ calculated with $v^2 dV$ as the weight. In that ensemble the mean density and pressure change by factors
$$a=\frac{\langle\rho v^2\rangle}{\langle\rho\rangle\langle v^2\rangle},
\qquad b=\frac{\langle P v^2\rangle}{\langle P\rangle\langle v^2\rangle}.$$
The new mass-weighted temperature is $T_M b/a$. Reuse the two temperature identities to integrate the same line coefficient in this ensemble. This gives a second estimate of the light, weighted by $v^2$. Divide it by the ordinary luminosity to find the line's mean squared speed.

If you only know $a,b$, set `density_speed2=a, pressure_speed2=b`. Omitting `speed_weighted` assumes the same normalized $c,p,z$ with either weighting. This holds for jointly lognormal thermodynamic variables if the conditional mean squared speed is a product of powers of density and pressure. With no velocity information assume $a=b=1$ and no additional weighting. Every line then has the supplied width.

### Can a line be broader than the fastest emitting gas?

If you have a physical limit $V$ on the magnitude of the fluctuating velocity, add `speed_limit=V` to `gas.line(...)`. In the example above use `speed_limit=np.sqrt(v2.max())`. Use the same velocity component for the limit and the rms. Both refer to motions about the local bulk velocity. Thermal and instrumental broadening are separate.

Suppose equal masses at the same density have temperatures 1 and 4. The cooler gas is at rest and the hotter gas has velocities $+1$ and $-1$. The ordinary fit spreads the light between the two temperatures. The fit weighted by squared speed places all its light at 4. Take a triangular response centered at 4 with half-width 0.01 in log temperature. The ratio of the two fits gives an apparent rms of 11.4. Narrowing the line makes the error larger even when `coverage` is one.

With `speed_limit=1.` split the emission measure into two positive parts,

$$
dE_f = (v/V)^2\rho^2\,dV_{\rm gas},\qquad
dE_s = [1-(v/V)^2]\rho^2\,dV_{\rm gas}.
$$

The speed measurements give the first two temperature moments for $E_f$. Subtract its moments from the total to find those of $E_s$. Fit a lognormal to each part and call their contributions to the light $L_f$ and $L_s$. The line rms is then $V\sqrt{L_f/(L_f+L_s)}$. In this example the fits reduce to two sharp peaks with the correct powers and speeds. In general the two weights sample the same gas. They need no division into physical phases.

The code checks that the proposed slow weight has nonnegative moments and a positive semidefinite second-moment matrix for $(1,\rho,P)$. An upper limit above the mass-weighted rms can still be too low for the supplied moments. Higher moments give additional checks. For example, $V^2 \ge \langle v^4\rangle/\langle v^2\rangle$ must hold for any positive weighting. The smallest limit that passes the code's checks can be much lower than the fastest measured speed.

In a $128^3$ test of freely decaying motions with initial Mach number 3.3 and compressive forcing at launch, we compared the estimated Fe XXV width with a sum over all cells. We used the speed squared divided by three to average over viewing directions. At an initial energy scale corresponding to $kT=4.22$ keV, the photon-weighted rms error in the width fell from about 12% to 2.5% with the additional speed moments. Adding the measured limit changed this error by less than 0.1 percentage point. Its main benefit is the bound for every line. Vary the limit when the largest speed is unknown.

## Estimate fluctuations from stored compressive energy

Suppose a parcel expands adiabatically, returning energy to the flow. What fraction of the thermal energy of a region could be recovered by letting every parcel expand or contract to a common pressure at fixed total volume?

For a monatomic gas, $\gamma=5/3$. At the final pressure $P_*$ each element takes up $(P/P_*)^{1/\gamma}$ times its initial volume. Hence $P_*=\langle P^{1/\gamma}\rangle^\gamma$ and the recoverable fraction is $b=1-P_*/\langle P\rangle$. The brackets denote a volume average. This result holds even if the gas has a range of entropies. **A wind's mean thermal and kinetic energies do not specify $b$.** Vary it or measure it within a resolved region.

Try a synthetic line that favors gas near 4 keV. Both temperature inputs here are in keV and the output dispersion is in km/s.

```python
import numpy as np
from rincewind.line_moments import Compression

grid = np.geomspace(.01, 100., 1001)
response = np.exp(-.5*(np.log(grid/4.)/.25)**2)
for b in (0., .05, .2):
    patch = Compression(recoverable=b, longitudinal=.5)
    line = patch.line(grid, response, temperature=2., dispersion=500.)
    print(line.coefficient, line.temperature, line.dispersion)
```

The additional assumptions are equal entropy and a **gamma distribution** for the volume occupied by gas at density $r=\rho/\langle\rho\rangle$. It has mean one and variance $1/a$. The available energy specifies its shape $a$,

$$
\frac{1}{1-b}=\langle r^\gamma\rangle
=\frac{\Gamma(a+\gamma)}{a^\gamma\Gamma(a)}.
$$

For $0<b<1$ the right side decreases from infinity to one as $a$ increases. At $b=0$ the model gives a smooth flow. The temperature is $T=T_M(1-b)r^{\gamma-1}$, where $T_M$ is the mass-weighted mean. Set `longitudinal` to the **kinetic** fraction $f$ in compressive motion. Assign this part of the speed in proportion to the size of an element at fixed mass, as in homologous motion at a fixed strain rate. Keep the rest uniform per mass. The conditional mean squared speed is then

$$
\sigma^2(r)=\sigma_M^2\left[1-f+
f\,r^{-2/3}/\langle r^{1/3}\rangle\right].
$$

Both energies are preserved under mass weighting. For a constant coefficient over all temperatures the enhancement is $1+1/a$. The mean photon temperature is $T_M[1+(2/3)/(a+1)]$ and the squared width is $\sigma_M^2[1-(2/3)f/(a+1)]$. For a general table the calculation integrates the **linear interpolant in temperature** using gamma probabilities. Use separate populations if the eddies have different ages. Sum photon counts and photon-weighted first and second velocity moments before calculating a width.

This is a proposed model of the bright gas. It has no maximum speed at very low density for $f>0$. Use measured speed moments and a limit if they are available. Entropy variations also matter. In a strongly shocked patch the line intensity can differ substantially from this estimate even when both the energy fractions are known.

## When would this fail?

- The wind's specific turbulent energy alone does not fix the variance of density, the variance of pressure or their correlation. State the moments or polytropic response you assume.
- Unmixed hot and cold phases can give two narrow peaks. Apply the calculation to each phase separately. The assumed shape can otherwise create light at temperatures absent from both phases.
- At fixed temperature, density, irradiation, optical depth and ionization history can all change the spectrum. Compare different [ion populations](radhydro.md) before interpreting a line.
- Counting extra photons from fluctuations does not take energy out of the gas. If the change in cooling is dynamically important, follow it in a new calculation.
