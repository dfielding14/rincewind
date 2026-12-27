[Rincewind](../README.md) · [Manual](README.md) · [Direct absorption](absorption.md) · [Optically thin emission](emission.md)

# Resonant scattering and fluorescence

After absorbing a Si II 1260 photon, an ion can return to the ground state or emit at 1265 Å and remain in the excited fine-structure state. One decay has a 16% chance of producing Si II* 1265. If the resonant photon gets absorbed again, it gets another chance. Even a wind with few clouds along a ray can have a high fluorescent yield if each cloud is opaque.

[`resonance`](../rincewind/radiation/resonance.py) adds scattered light to the direct beam from an isotropic **central point source**. It assumes a spherical wind, isotropic decays and negligible opacity at the fluorescent wavelength. Use [direct absorption](absorption.md) if you need an extended source, a flow tube or the true column per velocity bin.

## Compute one pair

Here is a spherical wind like the one in the [cloud size experiment](cloud-scale.md). You can replace `run` with an open NumPy archive. These scales and abundances are illustrative. Use `Units` from `rincewind.observables`, with scales in kpc, km/s and solar masses.

```python
import numpy as np
from rincewind.bubble import bubble
from rincewind.clouds import Clouds
from rincewind.observables import Units
from rincewind.radiation.resonance import SI1260, SI1526, resonance

clouds = Clouds(mdot=.2, velocity=.3, mass=1.e-5, temperature=.5 * 10**-1.5)
run = bubble(.1, 50., 5., n=64, end=1., frames=20, clouds=clouds)
edges = np.arange(-550., 551., 5.)
x = resonance(run, edges, frame=-1, pair=SI1260, units=Units(.5, 100., 1.e7),
              X=1/1.4, mu=.61, ion_per_h=3.2e-6,
              b_turb_kms=10., sigma_cl_kms=30., sigma_inst_kms=15.,
              pump_band_kms=(-500., 500.), aperture_kpc=.8,
              damping=True, packets=50000, seed=14)
A = x["absorbed_kms"]
R, F = x["captured_kms"]
print("Removed, returned in resonance, returned in fluorescence", A, R, F)
print("Fluorescence / signed resonance deficit", F/(A-R) if A > R else np.nan)
```

`ion_per_h` counts ground-level absorbers per H nucleus. Supply a scalar, an array per shell or one per cloud class and shell. The classes can move in different directions. Choose a **pump band** wide enough to include all relevant absorption velocities. Only incident photons in this band contribute. The independent **output edges** refer to velocities about each line's own center. Negative velocity means blueshift. `aperture_kpc` is the projected radius of a centered circular aperture. Even at radius zero the central point source is retained.

The [NIST compilation, Table 8](https://srd.nist.gov/jpcrdreprint/1.2734566.pdf#page=37) gives the decay rates and vacuum wavelengths. [Carr et al., Table 4](https://arxiv.org/pdf/2503.22312#page=15) tabulate the same pairs. The resonance lines use Rincewind's [absorption presets](absorption.md).

| Pair | Resonance [Å] | Fluorescence [Å] | Resonance rate [s⁻¹] | Fluorescent rate [s⁻¹] | Probability `pair.p` |
|---|---:|---:|---:|---:|---:|
| `SI1260` | 1260.42 | 1265.002 | $2.57\times10^9$ | $4.73\times10^8$ | 0.1554 |
| `SI1526` | 1526.707 | 1533.431 | $3.81\times10^8$ | $7.52\times10^8$ | 0.6637 |

Use `Pair(line, wavelength_star, rate_res, rate_star)` for another isolated pair sharing an upper level. Supply a `rincewind.absorption.Transition` for `line`. Other decay channels are omitted. Si II* 1264.738 has a **different** upper level. A populated excited lower level can absorb in both 1264.738 and 1265.002. Check that each cloud and the whole wind are transparent at these wavelengths.

## Reading the spectrum

The incident continuum is flat in **photons per km/s** in the pump band. The returned profiles are normalized by this continuum. Areas in km/s measure photon counts in units of this photon density. With dust, the reference is the extinguished central continuum.

| Output | Meaning |
|---|---|
| `velocity_kms`, `direct` | Bin centers and positive direct absorption depth |
| `resonant`, `fluorescent` | Added light, binned about each line's own center |
| `flux` | $1-\text{direct}+\text{resonant}$ in the resonance band |
| `absorbed_kms`, `direct_outside_kms` | Gross direct deficit $A$ and its area outside the output bins |
| `first_capture_kms` | Expected area $W_B$ in the aperture if every photon escapes at the first decay without dust |
| `captured_kms`, `stderr_kms` | Aperture totals $(R,F)$ at all velocities and their Monte Carlo standard errors |
| `outside_aperture_kms`, `outside_velocity_kms` | Missed light in each branch, first outside the aperture, then outside the velocity window within the aperture |
| `dust_lost_kms` | Extra attenuation on the scattered paths relative to direct paths |
| `packets`, `mean_scatterings`, `mean_clouds` | Absorbed photons sampled and mean numbers of atomic excitations and absorbing clouds visited |
| `sampled_area_kms` | Second estimate of $A$ from the rejection rate, using the same foreground transmission grid |

If the fluorescent continuum differs, multiply `fluorescent` by the ratio of the resonance and fluorescent continuum photon densities per km/s before adding one. For measurements, integrate $\lambda(f_{\lambda,\rm cont}-f_\lambda)\,d\lambda/(hc)$ over the resonance and reverse the sign for fluorescence. Include emission above the continuum when computing the signed resonance deficit $D=A-R$. A flat $f_\lambda$ gives photon counts proportional to $\lambda_0^2 W_v$ for a narrow line with velocity equivalent width $W_v$.

## Photon checks

```python
emitted = np.array([x["resonant"], x["fluorescent"]]) @ np.diff(edges)
np.testing.assert_allclose(emitted + x["outside_velocity_kms"], [R, F])
np.testing.assert_allclose(R + F + x["outside_aperture_kms"].sum() + x["dust_lost_kms"], A)
```

These identities hold up to roundoff. At full aperture without dust, $F=D$. Fluorescence leaves excitation energy in the lower level, so the two UV photon energies differ.

For isotropic light emitted at radius $r$, the aperture of radius $B$ accepts a fraction $g_B(r)=1-\sqrt{1-\min(1,B/r)^2}$. Weight first absorptions by this fraction to obtain $W_B$. Without dust, one decay gives $F=pW_B$ and $R=(1-p)W_B$. With repeated scatterings, the ensemble means satisfy

$$
F\ge p W_B,\qquad pR\le (1-p)F,\qquad F+R\le A-p(A-W_B).
$$

First decays alone supply $pW_B$ inside the aperture and $p(A-W_B)$ outside it. At every excitation a fluorescent photon emitted toward the aperture escapes, whereas a resonant one may be reabsorbed. When both branches emit at line center in the atom frame, that same comparison applies to **each velocity bin** with a common instrument response. For $p>0$, $D(v)\le A(v)\le D(v)+(1-p)F(v)/p$. Retained resonance detuning with `damping=True` can break the velocity comparison. Check sampling errors before interpreting a numerical violation.

## Transfer and limits

The [direct transmission model](absorption.md) averages the probability of absorption over random chords through each cloud and over its Gaussian velocity dispersion. In shell $j$ with effective radial depth $k_j(v)$, first absorptions have probability $e^{-\sum_{h<j} k_h}(1-e^{-k_j})$. In the thin limit the absorption area approaches the ionic column times the integrated cross section. **Both** individual cloud optical depths and total wind optical depth must be small for this limit.

The [Monte Carlo calculation](../rincewind/radiation/_scatter.py) samples the first absorbing cloud and atom conditional on the incident velocity. Resonance scattering retains the incoming detuning in the atom frame. Fluorescence resets to line center in that frame, following [Li et al., Appendix A](https://arxiv.org/html/2603.06546v1). Doppler shifts are first order in speed over light speed. With `damping=True` the total decay rate gives a Voigt profile. The default Doppler profile matches direct absorption.

- `mode="single"` stops after one decay. `"cloud"` follows repeated resonance scattering in the first uniform cloud. `"multiple"` also traces subsequent wind crossings. The first absorption calculation is identical in all three.
- Every new free ray samples an independent Poisson process. This ignores previously cleared paths, returns to earlier clouds and the cloud size on the wind scale. Check that the cloud volume fraction is small and the cloud radii are short compared with wind gradients.
- Optional `dust_tau` is the radial depth of a uniform gray absorbing sphere of radius `dust_radius_kpc`. A broken ray of length $L$ inside it contributes a factor $\exp[-\tau_{\rm d}(L/R_{\rm d}-1)]$ relative to the direct ray. The model omits extra path lengths inside individual clouds, dust scattering and source occultation.
- Fluorescent reabsorption, pumping from the excited lower level, collisions, line overlap and additional emission sources are omitted. [Li et al., §§II.2–3](https://arxiv.org/html/2603.06546v1) model several of these processes. This calculation makes no inference about level populations.

## Numerical accuracy

Increase `packets` and vary `seed` to check the line shapes. In a dustless run the standard error on a captured fraction $f$ is about $\sqrt{f(1-f)/N}$ for $N$ packets. Zero recorded hits give zero estimated error, but a true fraction of order $3/N$ is still compatible at 95% confidence. For zero pump absorption, the result has flat flux, zero scattered light and zero packets.

Widen the pump band and double `samples_per_b` (default 16) to check grid and window effects. Photon accounting alone cannot reveal biased first absorptions. Their sampler interpolates foreground optical depth on the same grid used to compute $A$. Compare `sampled_area_kms` with $A$ and single-decay totals with $W_B$. The sampler raises an error on a prohibitively inefficient pump band or if any packet remains trapped at `max_order` (default 512). Memory for the pump tables grows with shells times velocity samples. The [tests](../tests/test_resonance.py) check the thin limit, projected paths, atomic velocities, counterstreaming clouds and photon accounts.
