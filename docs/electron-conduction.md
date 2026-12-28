[Halo accretion](halo-accretion.md) · [Wind and plasma](radhydro.md) · [Eddy transport](turbulence-models.md)

# Can electrons heat a cold shell?

Compare two otherwise identical winds. Leave `conduction` unset for the control. Add it to the second wind and count the heat that crosses the **material** faces around the halo gas. The example uses an insulated region of 32 cells centered on face 80 of a larger mesh.

```python
import numpy as np
from rincewind import radhydro as rh

pc = 3.086e18
edges = np.linspace(0., 12.*pc, 121)
temperature = np.where(np.arange(120) < 80, 1.e7, 2.e5)
nH = 1.e5/temperature                 # start with uniform gas pressure
law = rh.Spitzer(f=0.001, left=64, right=96)
wind = rh.Wind(edges, edges[20], rh.hydrogen(), material_face=80,
               annuli=16, conduction=law)
state = wind.initial(nH, temperature, ions=[0., 1.])
end = wind.advance(state, 10.*3.156e7)        # 10 yr
q = wind.profile(end)
through_contact = end.conducted[80]             # erg, positive outward
deposited = end.conducted[80]-end.conducted[90] # net heat into cells 80 through 89
```

See [halo accretion](halo-accretion.md) to substitute a cooling flow and wind for the two hydrogen reservoirs. Choose fixed-mass faces for a material budget. On a fixed spatial grid gas can enter or leave this interval. `electron_power` and `electron_limit` in `q` are instantaneous face powers in erg/s. Checkpoints preserve the net heat and require the same setup on restart.

## What heat is transported?

At each radial face let $b=|\hat{\mathbf{B}}\cdot\hat{\mathbf{r}}|$ and $f=b^2$. A simple projection of the [classical and saturated electron fluxes](https://articles.adsabs.harvard.edu/pdf/1977ApJ...211..135C#page=2) gives

$$
q_{\rm cl}=-f\frac{1.84\times10^{-5}}{\ln\Lambda_C}
  \frac{\Delta T^{7/2}}{(7/2)\Delta r},\qquad
Q_e=0.4\,n_e k_B T\sqrt{\frac{2k_B T}{\pi m_e}} .
$$

The first expression integrates the temperature dependence of the conductivity between cell centers. Use cgs units. We interpolate as $q=q_{\rm cl}/(1+|q_{\rm cl}|/Q)$, with $Q=b\,Q_e$ times `saturation`. Multiply by the face area of the flow tube open to diffuse gas. `coulomb` fixes $\ln\Lambda_C$ at 30 by default. For conduction on a fraction $a$ of the surface along radial field lines, set `f=a` and `saturation=a**0.5`. Then both limits scale as $a$.

The numerical ceiling uses the smaller of the two adjacent $Q_e$ values by default. A completely neutral cell then blocks heat. Repeat with `side="max"` to explore the opposite limit. These are **sensitivity tests**. Neither prescription resolves the path of hot electrons into cool gas. When their [penetration column](https://arxiv.org/pdf/1602.01843#page=3) exceeds the column of the shell, they can traverse the entire shell. Local flux limiting cannot predict the fraction of their energy absorbed there.

The one-temperature model assumes an ionized plasma and a prescribed field orientation. It omits magnetic evolution, microinstabilities and heat transfer directly into subgrid clouds. It uses thermal energy and the instantaneous free electron density of the diffuse phase. Confined clouds respond through pressure work. Eddy transport has a separate power supply and limiter. There is **no turbulent shock guard on electron heat**. Include the preshock gas if you want to test formation of a thermal precursor.

`left` and `right` are **face indices** (defaults 0 and the last face). They move with the grid and carry no electron heat. `start` is a time in seconds. Changing the region or start time changes which gas supplies heat. Enlarge the region and compare a launch with conduction to one with delayed conduction.

## Time integration

The radiation solver advances conduction between gas transport and the radiative source step. It recomputes the links and limits with a half-step estimate of the temperature. A tridiagonal solve gives **one heat transfer per face**. Each cell gains what the left face supplies minus what the right face takes. A gradient can grow during a step. In that case the solver fixes the transfers that exceed their saturation limit, then solves again for the remaining faces. A failed iteration rejects the whole step.

The update for conduction alone is centered in time when the step is short. A stiff link becomes more implicit. For a fixed gas state the explicit part then removes at most half a cell's heat capacity, and the implicit matrix has a nonnegative inverse. The resulting temperatures are weighted averages of the original ones. The whole wind uses split updates. Check temporal convergence by reducing `change` and `max_step`, including when the net change of temperature is small because heating balances cooling. **Energy conservation alone does not imply that a front is resolved.**
