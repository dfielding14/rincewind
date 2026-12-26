[Rincewind](../README.md) · [Turbulent heat transport](turbulence.md)

# Evolving the eddy length

Use this experiment to test whether the history of the eddies matters. The default [one-equation model](turbulence.md#evolved-quantity) prescribes $L=r\sqrt X$, so its turnover time is always $r/c_s$. Here two shells with the same radius, sound speed and rms turbulent Mach number can have different lengths. A larger length gives faster diffusion and slower dissipation, but also a lower maximum instability frequency.

```python
from rincewind.bubble import bubble
from rincewind.turbulence import Turbulence

model = Turbulence(length_growth=1.)
a = bubble(10, 30, 8, n=128, end=2, frames=10, shell_cells=12,
           turbulence=model, moving_budgets=True)
```

Keep all other options fixed when comparing this run with `Turbulence()`. Test `decay=2.5` separately. It reproduces the drag coefficient in the 2008 study below for fixed sound speed. **Neither set of coefficients has been calibrated to radiative wind contacts.**

## What the two equations describe

[Dimonte & Tipton (2006)](https://doi.org/10.1063/1.2219768) modeled buoyancy and drag on eddies of size $L$ and specific kinetic energy $k=u^2/2$. [Scannapieco & Brüggen (2008), equations 5–10 and Table 1](https://arxiv.org/pdf/0806.3268#page=3) used eddy growth at speed $u$, a kinetic energy loss $C_D u^3/L$ with $C_D=1.25$, and a turbulent viscosity proportional to $\rho u L$. Their equations include mean-flow compression, local Atwood-number buoyancy, stress work and exchange with thermal energy.

Rincewind borrows the length growth and drag laws and keeps its [Duffell-type](https://arxiv.org/pdf/1504.02200#page=5) production law. **The transported scalars are Mach variance $X$ and physical length $L$.** Each shell of mass $M$ carries $MX$ and $ML$. Set

$$
c_s^2=\gamma T,\qquad u=c_s\sqrt X,\qquad
\ell=\min(f_{\max}r,\max(f_{\min}r,L)),\qquad D=C u\ell.
$$

Inside the [allowed layer](turbulence.md#keep-turbulent-heat-out-of-upstream-gas), the local sources, away from the length bounds, are

$$
\dot L=C_L u,\qquad
\dot X=(A+B X)(1-X/X_{\max})\min(\Gamma,c_s/\ell)
            -E\,u X/\ell.
$$

Here $\Gamma$ is the Rayleigh–Taylor frequency from the opposed pressure and density gradients. The usual wind contact and two-shock guard applies to production, length growth and all three turbulent fluxes. Outside this layer, $X$ still decays on the bounded turnover scale and both tracers still advect.

| Option | Default | Effect |
| --- | --- | --- |
| `length_growth` | 0 | A positive $C_L$ enables the second equation. Zero selects the one-equation model. |
| `length_min` | 0.003 | $f_{\min}>0$ supplies a starting size when turbulence appears. |
| `length_max` | 0.3 | $f_{\min}\le f_{\max}\le1$ caps the scale relative to the local radius. |
| `decay` | 1 | $E=2 C_D$ for frozen $c_s$. |

The length floor and ceiling are fractions of the local radius, independent of shell spacing. They do not measure the thickness of the cold shell. If $\ell$ exceeds that thickness, interpreting it as the size of an isotropic eddy is questionable. The guard blocks flux across identified shocks even for large $\ell$. Measure allowed face power and vary both length bounds as well as the grid spacing.

For zero initial fluctuations, $L$ starts at zero. A positive `initial_mach` starts it at the bounded value of $r\sqrt{X_0}$. Wind injection and reservoir inflow carry zero $MX$ and $ML$. Snapshots give the advected $L$ in `turbulent_length_state`, the bounded $\ell$ in `turbulent_length` and net cumulative boundary transport of $ML$ in `turbulent_length_outward`. A nonzero $\ell$ alone implies neither production nor heat exchange.

The relation $k=c_s^2 X/2$ is diagnostic only. Cooling at fixed $X$ reduces the inferred $k$ without any drag. The model omits compression of $L$, the Atwood-number source, turbulent stress, dissipation into heat and turbulent transport of species. It cannot predict the turbulent contribution to pressure or the fraction of gas entrained from either side. Only conservative heat exchange affects the Euler energy budget.

## Update and checks

The [source update](../rincewind/eddy.py) splits bounded production around coupled decay and length growth. In an active cell with $X>0$, growth starts from $\ell$. A quiet cell can retain $L=0$. With $c_s$ frozen, production off, $b=C_L+E/2$ and $F=1+b u_0 t/\ell_0$, the solution up to the length ceiling is

$$
L=\ell_0 F^{C_L/b},\qquad X=X_0 F^{-E/b}.
$$

At the ceiling, $L$ stops growing and $1/u$ increases at $E/(2\ell)$. Before the ceiling, $D\propto F^{(C_L-E/2)/b}$. **Diffusion can therefore strengthen as the speed decays** for $C_L=1$ and $E=1$. With $E=2.5$ it weakens. This difference is present even without new stirring.

The [transport solve](../rincewind/turbulence.py) averages neighboring bounded lengths and uses the usual face speed. Heat, $X$ and $L$ share the same nominal $D_f$ and have separate flux limits. The length flux per unit area is bounded by $u_f\min(\rho_l,\rho_r)\max(L_l,L_r)$. Each exchange conserves the corresponding inventory. Length growth and projection onto the allowed range are local sources of $ML$.

The [tests](../tests/test_eddy.py) check analytic decay through the cap, startup from zero variance, and convergence of the split sources against an independently integrated coupled ODE. A uniform source test verifies conservation of $ML$ during exchange. A two-shock test with $C=10^8$ and gradients in all three fields checks for finite contact heat and exactly zero upstream exchange. These tests exercise the closure and its guard. They do not validate a turbulent mixing rate in an astrophysical shell.
