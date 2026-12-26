[Moving budgets](outputs.md) · [Turbulence models](turbulence-models.md) · [Implementation](../rincewind/entropy.py) · [Tests](../tests/test_entropy.py)

# Can this much shocked gas have cooled?

A finite-volume calculation can conserve energy while transferring heat across an unresolved interface. If this transfer heats dense cells that radiate quickly, an apparently converged cold mass may include numerically cooled gas. In a wind **without explicit heat or mass exchange**, there is a useful independent check.

## How fast can a parcel lose entropy?

For an ideal gas with $T=P/\rho$, work outside the injection region. Write the entropy variable as

$$
 Z = (P/\rho^\gamma)^{1/(\gamma-1)} = T^{1/(\gamma-1)}/\rho.
$$

It is constant under adiabatic compression and expansion, including expansion to temperatures below the cooling cutoff. Shocks increase it. With radiative power $\rho^2\Lambda(T)$ per volume, the smooth gas satisfies

$$
 \frac{DZ}{Dt}=-T^{1/(\gamma-1)-1}\Lambda(T).
$$

The density cancels. With $B$ the supremum of the right-hand side's magnitude over temperature, the same parcel must obey

$$
 Z(t_2) \ge \max\{0, Z(t_1)-B(t_2-t_1)\}.
$$

For $\gamma=5/3$ the supremum is the largest value of $\sqrt{T}\Lambda(T)$. On each power-law segment of a cooling table it suffices to check the endpoints. The table extends its last slope to infinite temperature. If that slope exceeds $-1/2$, this diagnostic has no finite bound. For the default bubble cooling curve the maximum is $2^{-2/3}T_{\rm cut}^{-1/6}=1.25743343$, approached from above the cutoff. There is no radiative loss below it.

## Find the same gas on a moving grid

Outside the fixed source surface, integrate **total** mass inward of each face and subtract the cumulative mass flux out of the source since the first snapshot. The resulting coordinate follows the gas, whether ambient or wind. A parcel newly supplied at the launch boundary has no initial exterior state to test. The audit checks only final cells whose entire label interval is inside the exterior domain at every saved time.

The floor uses the smallest initial $Z$ among **all** cells intersecting the final mass interval, plus one neighbor on each side by default. Interpret the initial snapshot as piecewise constant. Increase `buffer` to test sensitivity to the edges of the interval. The check cannot rule out unresolved low-entropy structure in the starting state or unseen exits and reentries through a domain boundary between outputs.

A cell containing parcels with $Z\ge Z_{\min}$ must have volume-averaged pressure at least $Z_{\min}^{\gamma-1}\bar\rho^\gamma$ by convexity of $\rho^\gamma$. Unresolved kinetic energy can only raise the inferred pressure. The audit also allows a conservative correction for storing potential energy at the volume centroid. It adds $(\gamma-1)v_c^2\ln(r_{\rm centroid}/r_{\rm left})$ to the final $T$ before testing, as if all mass were at the minimum cell potential. This gives an **upper** estimate of the entropy variable to compare with the **lower** bound.

The same inequality bounds the mass fraction $x$ that could possibly satisfy the floor. Assign that mass all the volume and thermal energy of the cell. Even then its pressure contribution must be at least $Z_{\min}^{\gamma-1}(x\bar\rho)^\gamma$. Thus, for a positive floor,

$$
 x\le\min\left\{1,\left(\frac{Z_{\rm upper}}{Z_{\min}}\right)^{(\gamma-1)/\gamma}\right\}.
$$

The implementation subtracts a tolerance times the initial minimum from the floor before testing and evaluating this inequality. The result `mass_deficit` is a lower bound on mass incompatible with the parcel inequality, conditional on the assumed starting state.

## Run a control

Use `face_budgets=True` to obtain the launch flux or `moving_budgets=True` to also locate the cold band. Leave conductivity, thermal diffusivity and Spitzer conduction off. To retain the mesh used for a turbulent shell while disabling turbulent transport, set `Turbulence(mixing=0.)` with entrainment off.

```python
import numpy as np
from rincewind.bubble import bubble
from rincewind.entropy import entropy_audit
from rincewind.turbulence import Turbulence

run = bubble(10., 30., 8., n=256, end=2., frames=40, moving_budgets=True,
             shell_cells=12, turbulence=Turbulence(mixing=0.))
test = entropy_audit(run, start=20, stop=40, buffer=1)
a, b = run["moving_faces"][40, 2:4]
band = (np.arange(len(test["mass"])) >= a) & (np.arange(len(test["mass"])) < b)
for mask in [band, band & test["checked"], band & test["violated"]]:
    print(test["mass"][mask].sum())
```

The three numbers are total, tested and flagged mass. The audit also returns cell arrays `initial`, `floor`, `observed` and `upper`. Inspect the size of a violation and its location. An invalid cell does not tell you what fraction of its mass would have stayed hot.

In the 256- and 512-cell controls of this wind, time 1 to 2, five final cells of the nine-cell cold band violate the bound at each resolution. The flagged cells contain 42.97 of 106.82 and 39.97 of 104.59 mass units. Increasing the initial buffer to eight cells still flags 31.55 and 39.97. Thus agreement within 3% in total shell mass coexists with a large entropy deficit on the outer side of the shell. This alone cannot identify which numerical operator caused the discrepancy.

Summing `test["mass_deficit"][band]` gives at least 42.47 and 39.54 inconsistent mass units, respectively, or 30.74 and 39.10 with the wider buffer. The result cannot determine the cold mass after correcting the solver.

The bound is necessary and can be very loose. Consider several starting times, especially just after a strong shock. A zero floor supplies no constraint. Heat flux divergences and exchange with another phase invalidate the parcel argument. The audit rejects active transport. It never changes the simulation.
