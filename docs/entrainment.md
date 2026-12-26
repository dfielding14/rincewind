[Rincewind](../README.md) · [Turbulence](turbulence.md) · [Moving budgets](outputs.md#follow-moving-boundaries)

# Radiative entrainment and turbulent heat transport

How much hot gas enthalpy can eddies carry into a cooling shell? The experimental [entrainment option](../rincewind/entrainment.py) changes two parts of the [turbulent heat flux](turbulence.md). In a shallow temperature gradient the eddies diffuse specific enthalpy $c_p T$. In a steep gradient rapid cooling can raise the upper bound on the energy flux. The calculation exchanges energy between neighboring cells. Only the ordinary cooling step removes energy from the gas.

Use `--turbulence --entrainment .4 --moving-budgets` on the command line or `turbulence=Turbulence(entrainment=.4), moving_budgets=True` in Python. The option works with either the inferred or the evolved eddy length. The default `entrainment=0` selects the original heat law. **Any positive value selects enthalpy diffusion**, even with cooling disabled.

## From a mixing layer to a face flux

[Fielding et al. (2020)](https://arxiv.org/abs/2003.08390) found that hot gas supplies enthalpy to a thin, corrugated radiating surface. [Tan, Oh & Gronke (2021), equations 18, 28 and 45](https://arxiv.org/pdf/2008.12302) give weak and strong cooling scalings for the inflow speed and the isobaric turbulent heat flux. These results describe a whole mixing layer. Applying them locally as a bound in a spherical calculation is a modeling choice.

At an eligible face let $u$ and $L$ be the eddy speed and length used for scalar transport. Set $P_f=\min(P_l,P_r)$ and $T_m=\sqrt{T_l T_r}$. The temperature estimate follows the pressure-balanced mixture in [Gronke & Oh (2018), equation 1](https://arxiv.org/pdf/1806.02728#page=2). The cooling time uses the mixed enthalpy density and the table's volumetric loss rate,

$$
c_p=\frac{\gamma}{\gamma-1}=\frac52,\qquad
\rho_m=\frac{P_f}{T_m},\qquad
t_{c,p}=\frac{c_p P_f}{\rho_m^2\Lambda(T_m)},\qquad
\mathrm{Da}=\frac{L/u}{t_{c,p}}.
$$

With $\eta$ set by `entrainment`, the radiative inflow estimate and the heat flux bound per unit area are

$$
u_e=\min\left(\sqrt{\gamma\max(T_l,T_r)},\,
  \eta u\,\mathrm{Da}^{1/2},\,\eta u\,\mathrm{Da}^{1/4}\right),
\qquad
q_{\max}=P_f\max(u,c_p u_e).
$$

The inflow scales as $\mathrm{Da}^{1/2}$ for weak cooling and $\mathrm{Da}^{1/4}$ for strong cooling, up to the hot-side sound speed. Taking the larger flux bound retains ordinary eddy exchange in nonradiating gas. The two bounds match at $\mathrm{Da}=1$ for $\eta=0.4$. This normalization has no calibration for a wind bubble. If $T_m$ is at or below the cooling cutoff or cooling is off, the code sets $\mathrm{Da}=u_e=0$. A cold neighbor at the cutoff can still have a radiating mixture with a hotter neighbor.

Use the same diffusivity $D_f$ and half-cell distances $d_l,d_r$ as for the variance. The instantaneous outward power through a face of area $A_f$ is

$$
Q=A_f\,{\rm sign}(T_l-T_r)
   \min\left(\frac{c_p D_f |T_l-T_r|}{d_l/\rho_l+d_r/\rho_r},q_{\max}\right).
$$

A uniform temperature gives zero power. At zero eddy speed or a face excluded by the shock guard, the conductance, bound and both entrainment diagnostics vanish. The scalar flux laws are unchanged. No wind mass crosses the contact through this heat channel.

## Interpret an experiment

Compare `entrainment=0`, `0.001` and `0.4` with the other parameters held fixed. Check that the small coefficient keeps $c_p u_e\le u$ before using it as a control for the conductivity change.

| Quantity | Meaning |
| --- | --- |
| `turbulent_damkohler` | $\mathrm{Da}$ at each face, set to zero for zero eddy speed |
| `turbulent_entrainment_speed` | Estimated $u_e$ before comparing with the ordinary bound |
| `turbulent_heat_cap` | Maximum absolute power $A_f q_{\max}$ |
| `turbulent_power` | Signed power $Q$ evaluated on the snapshot |
| `moving_ale[:, -1, 7]` | Net integrated outward heat at the moving contact, including any physical conduction |

The backward Euler step uses the updated temperature difference and limits the transfer by the bound and donor energy. **Use the budget integral to measure transfer.** A large $\mathrm{Da}$ or a large upper bound can coexist with little transported heat. A change in the total radiated energy can also come from changes in the compression or volume of the shell.

In a resolved front two neighbors may sample only a small part of the hot-to-cold temperature range. The estimate of $t_{c,p}$ can then depend on mesh spacing and the cooling curve. Check the temperature profile, open faces, timestep and resolution when interpreting changes in heat or cooling.

## One exchange step between two shocks

The [two-shock test](../tests/test_entrainment.py) brackets an isobaric temperature jump with two Mach 3 shocks. The upstream gas has nonzero turbulence and temperature gradients. To reproduce the comparison, use the initial state in `test_integrated_heat_between_shocks` and call `diagnostics` and `mix` with the listed coefficients. The columns give energies at face 40, where $\Delta t=0.03$ and $\mathrm{Da}=14.24$ when entrainment is enabled. The cooling curve supplies a cooling time for the bound. The test takes only a mixing step.

| `mixing` | `entrainment` | Bound × step | Initial power × step | Heat transferred |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0 | 3.800 | 0.529 | 0.504 |
| 0.01 | 0.001 | 3.800 | 1.323 | 1.183 |
| 0.01 | 0.4 | 7.381 | 1.323 | 1.183 |
| 0.102 | 0 | 3.800 | 3.800 | 2.969 |
| 0.102 | 0.001 | 3.800 | 3.800 | 3.102 |
| 0.102 | 0.4 | 7.381 | 7.381 | 5.136 |
| $10^8$ | 0 | 3.800 | 3.800 | 3.698 |
| $10^8$ | 0.001 | 3.800 | 3.800 | 3.698 |
| $10^8$ | 0.4 | 7.381 | 7.381 | 7.006 |

At `mixing=0.01`, nearly doubling the bound alone leaves the integrated heat unchanged. At `mixing=0.102`, even the conductivity of neighboring faces matters because it changes the temperature jump during the implicit step. All nine cases had exactly zero transfer at and beyond the shocks. The receiving side's energy gain matched the contact transfer to better than $10^{-13}$ relative accuracy.
