[Wind solver](radhydro.md) · [Charge exchange at a cloud surface](interface-cx.md) · [Cooling parcels](parcel-cooling.md)

# Can light from electron capture ionize the wind?

An ion can take a bound electron from a neutral atom in the same gas. The new ion can radiate several photons as the electron falls to lower energy levels. This sequence is called a **cascade**. The transfer itself conserves the number of free electrons. If another atom absorbs an ionizing photon from the cascade, it releases a free electron.

Use this option when you have both reaction coefficients and a spectrum per exchange. Add the following arrays to the [plasma inputs](radhydro.md). Hydrogen and helium must be the first two elements. Keep each element's charge states in order from neutral to bare. Count He reacting with H only once, with H as the partner.

| Input | Axes | Units |
|---|---|---|
| `cx_ion`, `cx_rec` | Temperature, initial ion, partner | cm³/s |
| `cx_heat_ion`, `cx_heat_rec` | Initial ion, partner | eV per event, positive for heating |
| `cx_emission_ion`, `cx_emission_rec` | Initial ion, partner, photon group | erg per event, integrated over each group |

Partner index 0 means hydrogen, index 1 helium. The suffix `rec` describes $X^q+B^0\to X^{q-1}+B^+$. The suffix `ion` describes $X^q+B^+\to X^{q+1}+B^0$. The emitted spectrum is indexed by **the initial charge of X** in both cases. Supply both rate arrays even when one is all zero. The two heat and two emission arrays are optional.

## Count the energy once

Write $I(X^q)$ for the energy to remove an electron from $X^q$. An exchange releases ground-state energy $G=I(X^{q-1})-I(B^0)$ for `rec`, or $G=I(B^0)-I(X^q)$ for `ion`. This can be negative. Given a signed heat $H$, the prompt radiated energy is $P=\max(G-H,0)$, and the gas receives $G-P$ as heat. Without a heat table the entire defect becomes heat and $P=0$.

In the time-dependent ion solver (`mode="nei"`), charge changes already account for $G$. The solver deducts $P$ once. The group energies must be finite, nonnegative and sum to at most $P$ in erg for each reaction. Any remainder leaves without further interaction. Omit the emission arrays to let **all** prompt emission escape. The equilibrium control (`mode="pie"`) projects onto instantaneous charge balance and records the associated change in ionization energy separately.

With `self_light=True`, divide the energy in each group by its representative photon energy and multiply by the rate coefficient, both reacting number densities and the gas volume. The resulting photons enter the ordinary transfer calculation. Absorption contributes to photoionization, energy and momentum. With `self_light=False` the gas still pays the energy cost. The snapshot diagnostic `radhydro.intensity` includes the supplied spectrum in either case. The optically thin `parcel.spectrum` also includes it.

## Try an energy-budget test

These coefficients and the single photon energy are **synthetic**. Each transfer makes one He⁺ ion and releases 40.8 eV. The remaining 31.5 eV after heating includes one 15 eV photon that can ionize hydrogen.

```python
import numpy as np
from rincewind import radhydro
from rincewind.radiation.atoms import EV

rates = dict(
    Z=[1, 2], abundance=[1., .1], atomic_weight=[1., 4.],
    logT=[3., 7.], energy=[15.], threshold=[13.6, 0., 24.6, 54.4, 0.],
    impact=np.zeros((2, 5)), recombination=np.zeros((2, 5)),
    sigma=np.zeros((5, 1)),
    cx_ion=np.zeros((2, 5, 2)), cx_rec=np.zeros((2, 5, 2)),
    cx_heat_rec=np.zeros((5, 2)), cx_emission_rec=np.zeros((5, 2, 1)),
)
rates["sigma"][0, 0] = 1.e-20
rates["cx_rec"][:, 4, 0] = 1.e-9
rates["cx_heat_rec"][4, 0] = 9.3
rates["cx_emission_rec"][4, 0, 0] = 15.*EV
net = radhydro.plasma(rates, emission=np.zeros((2, 5, 2)))
wind = radhydro.Wind([0., 1.e19, 2.e19], 1.e19, net, field_tol=1.e-11)
start = wind.initial(10., 2.e4, ions=[1, 0, 0, 0, 1])
end = wind.advance(start, 1.e6)
captures = end.ions[:, 3].sum()*net.weight[3]
emitted, absorbed, escaped = np.asarray(end.photons)[1:, 0]
np.testing.assert_allclose([emitted, absorbed+escaped], captures)
print(absorbed / emitted)
```

Try removing the hydrogen opacity. The gas then gains 9.3 eV of heat per capture and every transported photon escapes. The [tests](../tests/test_cx_light.py) check these budgets with absorption, both directions of exchange and the diagnostics.

A rare ion can supply a whole spectral line. With absorption off, try `ions=[1, 0, 1.-1.e-10, 0, 1.e-10]` and advance to $10^{10}$ s. Almost all the He²⁺ reacts. Count the new He⁺ ions, new protons and emitted photons. All three counts should agree.

In NEI each reactant's exchange count must converge within `field_tol` times its available population or estimated count, whichever is larger. The minimum scale is $10^{-14}$ of the element's reference abundance. This check also applies without photon yields. With clouds, `cloud_trace` can relax the tolerance in low-mass streams.

When the solver holds temperature and electron density fixed during a step, it can update both partners twice before tracing the light. Each trial starts from the same initial populations. Only the final result contributes to the step's energy and photon budgets. With the default `field_tol=1.e-6`, the example with rare He²⁺ and transparent hydrogen takes one radiation sweep.

## Limits

- Reaction coefficients vary with temperature. Here the heat and spectrum per event are fixed. Test the yield at the relevant relative collision speeds. A line near a band edge can be assigned to the wrong group if its energy is uncertain.
- Check whether your ordinary electron–ion emission table already includes light from capture by gas. Counting it there and in the exchange inputs would duplicate the emission.
- This reaction uses two densities **within one gas phase**. With clouds it runs separately in each layer and the diffuse gas. [Surface capture](interface-cx.md) uses encounters between different phases. Supply separate populations and encounter rates when using both descriptions. An unresolved cooling trajectory that omits charge exchange still omits its photons.
