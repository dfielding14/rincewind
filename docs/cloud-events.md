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

## When does the limit apply?

The solver compares stripping and drag heating with the energy scale of condensation, using the initial and midpoint rates summed over all classes. Heating at or below a relative tolerance of $10^{-10}$ counts as negligible. This allows for roundoff in comoving velocities even with slow condensation. The solver still applies the stripping and drag. The limit works with any pure growth prescription, including a cloud moving through gas if stripping and drag are disabled. The mass and energy formulas use $\gamma=5/3$. The [one-shell tests](../tests/test_cloud_events.py) check the stopping mass, temperature, tracer and energy for a single step and eight smaller steps.

The default FB22 calculation and shells with appreciable stripping or drag retain the usual midpoint update. The solver also skips this limit if the cooling cutoff exceeds $T_c$ beyond the temperature tolerance. In that case the mixed layer can stop cooling before the two temperatures coincide. Near these switches or an abrupt change in a custom rate, reduce `step_fraction` and compare integrated transfers. The limit applies only during local exchange. Diffuse cooling and gas expansion can change the temperature separately.
