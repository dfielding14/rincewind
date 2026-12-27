[Cloud dynamics](multiphase.md) · [Mass exchange laws](cloud-laws.md) · [Custom prescriptions](cloud-api.md)

# Stopping condensation at the cloud temperature

How much gas can condense if it is only slightly hotter than the clouds? The [Dutta inflow floor](cloud-laws.md#condensation-after-entrainment) allows growth even at zero slip. Condensation removes enthalpy from the gas, reducing its temperature. The two phases can then reach equal temperatures in much less than a timestep, even if only a tiny fraction of the gas condenses.

During **pure growth**, the [solver](../rincewind/multiphase.py) limits the mass transferred in each shell to the amount needed to reach the cloud temperature. For example, suppose the gas has 100 times the cloud mass and starts at $1.0002\,T_c$. Reaching $T_c$ takes only $0.030\%$ of the gas but increases the cloud mass by $3.00\%$.

## Mass and energy at the stopping point

During local exchange, the shell volume and potential are fixed. With no stripping or drag the gas keeps its velocity. Its thermal energy $E_h=M_h T_h/(\gamma-1)$ changes by $dE_h=h_h\,dM_h$, where $h_h=\gamma T_h/(\gamma-1)$ is the specific enthalpy carried out of the gas. Hence $T_h\propto M_h^{\gamma-1}$. Starting at $T_h>T_c$, the maximum mass that can condense is

$$
\Delta M_* = M_h \left[1-(T_c/T_h)^{1/(\gamma-1)}\right].
$$

The midpoint rate estimates the mass transferred during the step. If the predicted midpoint has already reached the temperature switch and growth vanishes there, the solver uses the initial rate for the estimate. It caps either estimate at $\Delta M_*$. For an actual transfer $\Delta M$ the corresponding thermal energy removed from the gas is

$$
E_h\left[1-(1-\Delta M/M_h)^\gamma\right].
$$

The clouds receive $h_c\,\Delta M$ and the excess is radiated. Momentum and wind tracer follow the usual donor rules. At nonzero slip, the mixing radiation also includes the kinetic energy lost as the incoming gas joins the clouds. These relations fix the temperature and energy for a given transfer. The time to reach $T_c$ still depends on the growth law and the timestep.

## What if clouds also experience stripping and drag?

The solver compares stripping and drag heating with the energy scale of condensation, using the initial and midpoint rates summed over all classes. Heating at or below a relative tolerance of $10^{-10}$ counts as negligible. This allows for roundoff in comoving velocities even with slow condensation. The solver still applies the stripping and drag. The limit works with any pure growth prescription, including a cloud moving through gas if stripping and drag are disabled. The mass and energy formulas use $\gamma=5/3$. The [one-shell tests](../tests/test_cloud_events.py) check the stopping mass, temperature, tracer and energy for a single step and eight smaller steps.

When several processes compete, estimate how soon the thermal energy above the cloud temperature, $A=M_h(T_h-T_c)/(\gamma-1)$, will run out. Predict the state halfway to that time if it is shorter than the substep. This keeps the midpoint on the active side of the temperature switch.

For the final update, let $G_i,L_i,D_i$ be the trial condensation, stripping and drag impulse of class $i$. Denote the [difference of donor velocities](cloud-sizes.md#how-the-shared-gas-responds) by $w_{i*}$. Subtract the change in hot kinetic and potential energy from the change in total hot energy. The decrease in $A$ is

$$
A-A'=\sum_i \left[G_i\left(h_h-\frac{T_c}{\gamma-1}\right)
    -L_i\left(T_c+\frac{w_{i*}^2}{2}\right)-D_iw_{i*}\right].
$$

If this would exhaust $A$, the solver shortens all three transfers by a common factor in that shell. It recomputes the donor velocities during bisection until $A'$ is zero to the temperature tolerance. This preserves the independent budgets of both phases. The [test with two opposing streams](../tests/test_cloud_events.py) reaches $T_c$ in one step and matches both gross transfers and the radiation in 32 shorter steps to within $0.005\%$.

These temperature limits apply only to local exchange. Cloud count sources still use the entire substep. Dissolution, diffuse cooling and gas expansion can change the temperature separately.

## A cooling table that ends above the cloud temperature

If the table ends at $T_{\rm cut}>T_c$, mixed gas at $\sqrt{T_h T_c}$ stops cooling when $T_h=T_{\rm cut}^2/T_c$. For built-in laws with stripping and drag disabled and no external rate fields, the solver uses this higher limit in the pure growth integral. The transferred mass still enters the cloud at its actual enthalpy $h_c$.

If stripping or drag continues across a table cutoff, the fixed-temperature solver uses the ordinary midpoint rates. Heating can restart growth. Near a cutoff or an abrupt change in a custom rate, reduce `step_fraction` and compare integrated transfers.

## Clouds at different temperatures

When [exchange_cells](cloud-api.md#use-local-exchange-on-another-grid) receives a cloud temperature for each bin, it advances to equality with the hottest growing population first. In the thermal cost above, replace the stripping coefficient $T_c$ by $h_i-T_*/(\gamma-1)$, where $h_i$ is the specific enthalpy of the shedding cloud and $T_*$ is the current equality threshold. Energy stored in hot eddies reduces the heat supplied to the gas. Escaping parcels can [partly cool](partial-cooling.md), reducing that heat further. When there is partial cooling the solver uses the mixed temperature limit even if there is no stripping or drag.

The remaining time is then available to cooler clouds. A trace population just below the hot temperature can otherwise quench the entire transfer. Different cells can cross different thresholds, so callbacks can receive one time per cell during this update. The [three-cell test](../tests/test_cloud_sources.py) checks the pure growth solution with two appreciably populated bins, with a negligible warm bin and with two crossings in one step.
