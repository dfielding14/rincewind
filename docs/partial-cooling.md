[Cloud exchange](interface-law.md) · [Local kernels](cloud-api.md) · [Numerical tests](../tests/test_partial_cooling.py)

# Can a bright mixing layer destroy its cloud?

A parcel can radiate most of its heat before a slow last stage of cooling. If it escapes the interface during that stage, it rejoins the diffuse gas. Counting it as captured overestimates cloud growth. Ignoring its cooling underestimates luminosity.

Try `MixingParcel(partial_cooling=True)` to model both outcomes. This option follows the [cooling path](interface-law.md#allow-for-cooling-below-the-mixed-temperature) automatically. It uses an instantaneous mean flux through the layer and does not store a third phase. The default `partial_cooling=False` counts radiation only from captured gas.

## Travel and escape

Let $H$ and $C$ be hot and cold mass entering the layer per time. With equal mixing and cooling area factors, $C/H=\sqrt{T_h/T_c}$ gives a mixed temperature $T_m=\sqrt{T_h T_c}$. With specific enthalpy $h$, the available thermal power is

$$
(H+C)(h_m-h_c)=H(h_h-h_c).
$$

Use these equal factors for the geometric-mean mixture. The hot and cold enthalpies use thermal pressure. Escape is a memoryless process with mean waiting time $1/\nu_e$, where `model.law.escape_rate(s, model)` returns $\nu_e$.

Estimate the time $t(h)$ to cool from $h_m$ to each enthalpy $h$ on a monotone isobaric trajectory. Choose one of two probabilities $P(h)$ of reaching that level before escape.

- `deterministic=True` gives every parcel the same cooling trajectory and $P(h)=\exp[-\nu_e t(h)]$.
- `deterministic=False` multiplies the travel times on each parcel's trajectory by a single random number with an exponential distribution of mean 1. Averaging over this number gives $P(h)=1/[1+\nu_e t(h)]$ and recovers the usual [capture probability](interface-law.md#which-gas-changes-phase).

These are assumptions about the spread in travel times. Set $P(h)=0$ where gas cannot cool. Define the captured fraction $p$ and the fraction $F$ of available excess heat emitted,

$$
p=P(h_c),\qquad F=\frac{1}{h_m-h_c}\int_{h_c}^{h_m}P(h)\,dh .
$$

Every captured parcel radiates its full excess, so $0\le p\le F\le1$. The mean specific enthalpy of the returning mixture is

$$
h_{\rm esc}=h_c+\frac{1-F}{1-p}(h_m-h_c) \qquad (p<1).
$$

At $F=p$ the escaped mixture retains its initial enthalpy. At $F=1$ it returns at the cloud enthalpy. A cooling table that ends above $T_c$ can have $p=0$ and a nonzero $F$.

## Which reservoir pays?

The gross phase changes are condensation $G=pH$ and stripping $L=(1-p)C$. Returning matter mixes into its destination. Material carries its original donor's momentum and extensive passive inventories. Relative to the binary cooling model, the hot gas gives up an additional thermal power

$$
Q_{\rm part}=(F-p)H(h_h-h_c).
$$

Adding the usual $G(h_h-h_c)$ gives the emitted thermal power $F H(h_h-h_c)$. The hot thermal transfer is $-G h_h+L h_c-Q_{\rm part}$. The cold enthalpy transfer is $(G-L)h_c$. Their sum is the negative of the emitted power. Ram drag, directed kinetic losses and hot eddy dropout retain their [usual prescriptions](multiphase.md). The model omits any additional dissipation of shear inside partially cooled parcels.

`rates(...).partial` gives $Q_{\rm part}$ summed over the clouds in each bin and cell. The [exchange ledger](cloud-api.md#use-local-exchange-on-another-grid) reports its time integral in `partial`, already included in `radiation`. The [spectral model](emission.md) assigns this emission the same line fraction and velocity prescription as the rest of the interface.

To supply an external trajectory, return `inv_capture` and `release` from `fields(s)`. Use the reciprocal travel time to the cloud and the heat fraction $F$ averaged over **all** parcels. Incomplete trajectories can supply `inv_capture=0.` and nonzero `release`. The model clips the additional heat fraction to $[0,1-p]$. For a prescribed ambient turbulent energy, `s.sigma` and `s.driving_length` include its current value at each stage. The callbacks can use `model.law.escape_rate(s, model)` and `model.law.deterministic` to calculate $P(h)$.

## Check a uniform cooling rate

Set $\Lambda(T)=0.009T$ and $P_h=100$. Along an isobar $dT/dt=-0.36$. The trip from $T_m=10$ to $T_c=1$ takes 25 time units. Choose the same escape time.

~~~python
import numpy as np
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds, rates
from rincewind.physics import Cooling

q = np.array([[1., 2., 100.]])
m = 100.*4.*np.pi/3.             # one cloud, unit radius, contrast 100
C = np.array([[m, 0., 2.5*m, 0., 1.]])
table = Cooling.power_law(.009, 1., 1.)
for fixed in (False, True):
    law = MixingParcel(partial_cooling=True, deterministic=fixed)
    r = rates(q, C, Clouds(0., 0., m, 1., law=law), table)
    H = r.grow + r.loss/10.      # C/H = 10 for the two entrained fluxes
    p = r.grow/H
    F = p + r.partial/(H*2.5*99.)
    print("Captured and radiated fractions", p, F)
~~~

Random travel gives $p=1/2$ and $F=\ln 2=0.693$. Fixed travel gives $p=1/e=0.368$ and $F=1-1/e=0.632$. Raise the table cutoff to 5.5. No parcels reach the cloud, but the random-travel model still radiates $\ln(1.5)=0.405$ of the available heat.

## A cloud with solar cooling

Use the [solar cooling curve example](interface-law.md#allow-for-cooling-below-the-mixed-temperature) at $10^4$ and $10^6$ K with thermal pressure $P_h/k_B=10^6$ K cm⁻³, slip 600 km/s and uniform composition. The final approach to $10^4$ K accounts for most of the time but little of the heat. Vary the cloud radius while keeping these gas properties fixed.

| Radius | Travel times | Captured fraction $p$ | Heat fraction $F$ | Growth / stripping |
| ---: | --- | ---: | ---: | ---: |
| 1 pc | Exponential | 0.869 | 0.992 | 0.662 |
| 1 pc | Fixed | 0.860 | 0.992 | 0.613 |
| 0.1 pc | Exponential | 0.398 | 0.933 | 0.066 |
| 0.1 pc | Fixed | 0.221 | 0.929 | 0.028 |

The smaller cloud loses mass fast while its layer radiates most of the available heat. Both models give nearly the same radiated fraction despite a factor of 1.8 difference in capture. **Brightness alone gives little information about growth** in this example.

## A wind comparison

Repeat the [spherical M82 reference calculation](m82-cloud-pressure.md#a-dilute-population-can-still-expand-too-slowly) with a higher cloud injection rate of $10\,M_\odot/{\rm yr}$, six mass classes and `MixingParcel(mach=0.3, cooling_path=True)`. Use area factors of 2 and disable stretching. With 32 cells inside the source radius, enabling partial cooling raises the total interface radiation over 7 Myr from $3.20\times10^{56}$ to $3.24\times10^{56}$ erg. The increase is 0.49% of the injected hot energy, or 0.50% with half as many cells. It includes the response of the wind and the change in condensation.

At 2 kpc the hot kinetic plus enthalpy flux falls by 2.4% and thermal pressure falls by 6.7%. Summing `r.partial` in the final snapshot over 0.5–2 kpc gives $1.7\times10^{40}$ erg/s. The gross masses condensed and stripped both change by less than 1%. Although the sampled cloud volume fraction stays below 0.02, 79% of the cloud mass in this interval fails the sound crossing test for pressure balance. The fixed-temperature cloud response is a larger uncertainty here than whether the escaping gas radiates.

## Accuracy and limits

The [trajectory integrator](../rincewind/cloud_cooling.py) sums isobaric travel times analytically for a piecewise power law. It integrates the release for a constant cooling speed analytically and uses 20 quadrature points to account for variation in that speed. Against a 4,096-point calculation on 120 paths through the solar table at 17 escape rates, the maximum absolute error in $F$ was 0.00011. A narrow, artificial 100-fold dip in the cooling rate raised that error to 0.016. Examine narrow features and supply a refined `release` if necessary.

Smooth source updates converge at second order in time. The [thermal limit](cloud-events.md) includes $Q_{\rm part}$ and acts on all transfers together. Sharp changes in entrainment at a table cutoff can lower the order. Radiative escape, an instantaneous return flux, and neighboring gas of uniform composition and velocity are assumptions. The model lacks a stored layer with its own mass, energy or flight history. The [tracer measurements](cloud-area.md#can-a-closed-reservoir-return-enough-stripped-gas) limit what can be recovered with two homogeneous phases. The fraction $F$ is a model prediction, without a direct luminosity calibration.
