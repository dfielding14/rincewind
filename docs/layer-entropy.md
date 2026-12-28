# Can the wind supply the random pressure of a cooling layer?

A cloud intercepts wind with tangential slip $w$. Random motions that transmit the shear also exert pressure and do work as the gas expands. An imposed velocity dispersion can require more power locally than the shear provides. The following model allows some turbulent energy to enter with the wind. It accounts for that energy at the boundary and gives **nonnegative dissipation everywhere**, including during startup at fixed total pressure.

[Solver](../rincewind/layer_entropy.py) · [Tests](../tests/test_layer_entropy.py) · [Steady shear layers](shear-layers.md) · [Tests of turbulent transport](shear-pressure.md)

## Using one surface

Give the solver a gas enthalpy table $h$, thermal pressure per density $\theta$, and a function that evaluates volumetric cooling at the actual density. Use the same abundance and ionization model throughout. The gas enthalpy includes binding energy $I=h-5\theta/2$. Supply the gas enthalpies and **one-dimensional velocity variances** $S_c,S_h$ at both boundaries. Use cgs or another consistent system of units. The example uses arbitrary units and a density-dependent loss.

~~~python
import numpy as np
from rincewind import layer_entropy

h = np.geomspace(1., 40., 100)
def cooling(h, rho):
    return h*rho**2 / (1. + rho/.1)

p = layer_entropy.table(h, .4*h, cooling, cold=1.5, hot=7., pressure=.7,
                        cold_variance=1., hot_variance=2., logT=np.log10(h))
slip = 2.
energy = p.hot + .5*slip**2
paths = p.layers(slip, to_cloud=.03, refine=1)
state = p.state(paths[0].enthalpy)
~~~

Use the fields as follows.

- `p.enthalpy` is the **total specific excess** $b=h-h_c+5(S-S_c)/2$. It starts at `p.cold = 0`, includes the wind at `p.hot` and continues to the upper end of the gas table. `p.imported` is $5(S_h-S_c)/2$, already included in `p.hot`.
- `p.state(b)` returns gas enthalpy, density, velocity variance, loss per volume and temperature in kelvin. Temperature requires `logT`. The closure solves exactly along each linear interval of $\theta(h)$. To include collisional quenching, pass the [density-dependent line calculation](../rincewind/radhydro/line_cooling.py) as `cooling`. The supplied function is evaluated afresh on every call.
- `p.layers` uses the [steady solver](shear-layers.md) with its quadratic taper and density exponent one. The layer mass uses the exact supported density. Its cooling function and optional stability test use linear interpolation on the supported table. To check cooling interpolation, insert extra knots with `table(..., refine=1)`. Refine the path quadrature independently with `p.layers(..., refine=1)`. Each path radiates $1-\texttt{to_cloud}$ of the revised incident power.
- `p.properties(energy)` returns a function of tangential velocity fraction and $b/\texttt{energy}$ for time evolution. It returns temperature, density, variance and volumetric loss in that order. The local state depends only on $b$.

## Paying for the pressure

Write $P_h,\rho_h$ for thermal wind pressure and density, $P_{\rm conf}$ for available normal confining pressure and $\sigma_h^2$ for one component of the isotropic wind velocity variance. A finite turbulent kinetic reservoir supplies $K_h=3\sigma_h^2/2$ per gram. Supported gas carries the random enthalpy $5S_h/2$, including normal pressure work. Without a second source of work choose
$$
S_h=\min\!\left[\frac{P_{\rm conf}-P_h}{\rho_h},\frac35\sigma_h^2\right],
\qquad P=P_h+\rho_h S_h.
$$
The confining pressure must cover at least $P_h$. When using a three-dimensional rms $v_{\rm rms}$, replace $\sigma_h^2$ by $v_{\rm rms}^2/3$. A specified support fraction in $[0,1]$ can further reduce $S_h$. After an oblique shock use the thermal pressure and density on its downstream side when forming $P$. If displacement of the wind explicitly funds an additional $S_h$ of pressure work per gram, the kinetic limit becomes $S_h\le\sigma_h^2$. Full wind support uses the entire available normal stress when both limits allow it. A partial support model must explain how any remaining incident normal stress is redirected or balanced.

At a cloud of density $\rho_c$, thermal pressure per mass $\theta_c$ and available variance $\sigma_c^2$, matching the density would take $S_c=P/\rho_c-\theta_c$. If the surface can compress, use $S_c=\min(S_h,\sigma_c^2,P/\rho_c-\theta_c)$. This caps the cloud support by the wind variance and permits a nonnegative net import. If the required variance is negative, a lower surface density or a different boundary state is needed. The solver returns $P/(\theta+S)$ at both ends. Compare these densities with the actual donors, especially when their binding energies differ from those in equilibrium.

The net specific energy available to radiate or conduct into the cloud is
$$
A=h_h-h_c+\frac52(S_h-S_c)+\frac12 w^2 .
$$
For uptake $j$ per area the incident excess power is $jA$. Debit the wind for its assigned turbulent energy, credit the deposited gas for its retained motions, and account separately for any displacement work. The supplied table cannot add a missing wind energy source. To preserve a previously specified surface power $F$, use `to_cloud=F/(j*A)`. A fraction `p.share` of that current is carried by random motion. The complete steady layer has zero diffusive heat current at the wind edge.

## Why the dissipation stays positive

Take the total pressure $P$ constant. Write $\Theta=P/\rho=\theta+S$, $p=S/\Theta=P_t/P$, and $q=5(S-S_c)/2$. Choose a constant $0\le\lambda<1$ for which both donors satisfy
$$
dq-\Theta\,dp=\tfrac32 dS+S\,d\ln\Theta=\lambda\,db.
$$
The left side is the change in random enthalpy after subtracting reversible pressure work. Diffusion along this heat gradient transports exactly $\lambda$ of the total diffusive heat current. The gas transports the remaining fraction.

In column mass $m$ let $\mathcal K=\rho^2D$, $Y$ denote the mean velocity divided by $w$, and $\Pi=\mathcal K w^2 Y_m^2$ be the power per mass liberated by shear. For nonnegative net radiative loss $R$ per mass, the material derivative obeys $D_t b=(\mathcal K b_m)_m+\Pi-R$. If shear initially supplies the random motions and $d$ is their dissipation into gas heat, the separate balance reads
$$
D_t q-\Theta D_t p=(\lambda\mathcal K b_m)_m+\Pi-d .
$$
Subtract $\lambda$ times the total balance to obtain
$$
\boxed{d=(1-\lambda)\Pi+\lambda R\ge0.}
$$
This holds during expansion or cooling, even through a temperature reversal. The model requires random motions to dissipate at least $\lambda R$ in a radiating zone. Whether they can do so on the available eddy timescale is a separate test. The identity assumes a common scalar diffusivity and transport along each component's entropy gradient.

## Solving the thermal table

For an ideal monatomic gas with constant binding the exact solution is
$$
S=\lambda\Theta+(S_c-\lambda\Theta_c)(\rho/\rho_c)^{2/3}.
$$
The second term follows adiabatic compression. This formula works even at varying total pressure if both heat gradients include their pressure work. Varying atomic binding generally requires evolving a separate random energy when the total pressure changes.

For a linear bin of the thermal table let $x=d\theta/dh$ and suppose $0<x\le 2/5$. Thus thermal pressure per mass rises and binding energy is nondecreasing. At fixed total pressure
$$
\frac{dS}{dh}=\frac{\lambda-px}{3/2+p-(5/2)\lambda}.
$$
Starting with $S_i,\Theta_i$ at the left knot, set
$$
p_\infty=\frac{\lambda}{\lambda+(5/2)(1-\lambda)x},
\qquad n=\frac{x}{(3/2)x+\lambda(1-(5/2)x)} .
$$
Then $S=p_\infty\Theta+(S_i-p_\infty\Theta_i)(\Theta_i/\Theta)^n$. Solve $\Theta-S=\theta$ to advance to the next knot. Invert the same expression using $b$ to recover any interior state. A scalar root in $\lambda$ matches the wind variance.

Since $p_\infty\ge\lambda$, the pressure fraction stays above $\min(p_c,\lambda)$, also beyond the wind temperature. The regular rising branch requires $\lambda<3/5+2p_c/5$. On this branch $b$ and $\Theta$ increase with $h$, and the right side of the equation for $dS/dh$ increases strictly with $\lambda$ at fixed state. Thus there is at most one matching share. The solver rejects incompatible boundary dispersions, including incoming support below the adiabatically expanded cold value. It does not extrapolate beyond the gas table. A large slip can require a table extending above the wind enthalpy.

## Stress limits before computing a steady profile

Let $\Delta$ indicate wind minus cloud. Assume $\Delta S\ge0$. Integration gives $\lambda b_h=3\Delta S/2+\int_c^h p\,d\Theta$. If $p_c\ge\lambda$, the integral is at least $\lambda\Delta\Theta$. Otherwise $p_c$ itself bounds $p$ below. Consequently
$$
p\ \ge\ \min\left(p_c,\frac{(3/2)\Delta S}{b_h-\Delta\Theta}\right).
$$
For uncertain thermal endpoints, suppose $0\le I_c$ and the binding increase is at most $I_{\max}$. An estimate using only specific energies is
$$
p_*=\min\left(\frac{S_c}{S_c+(2/5)h_c},
 \frac{(3/2)\Delta S}{\Delta h+(3/2)\Delta S
                    -(2/5)\max(0,\Delta h-I_{\max})}\right).
$$
Setting $I_{\max}=\infty$ is conservative. A zero bound need not imply zero support. For example, when $\Delta S=0$ and $S_c>0$, matching equal boundary variances during expansion typically requires a positive share. Use the actual $\lambda$ once available.

In a full steady layer put $k=w^2/(2A)$, let $f$ be the wind fraction at the cloud and $r=(1-f)/f$. The wind fraction at $Y$ is $z=f+(1-f)Y$. Positive losses give $0\le b\le A(Y-kY^2)$. Hence $\Theta\le\Theta_c+(2/5)AY$. A sufficient upper limit on $j/P$ is the smallest of
$$
\frac{C p_*}{|w|},\qquad
\sqrt{\frac{p_*}{\max(r\Theta_c,\,2A/5)}},\qquad
\sqrt{\frac{p_*}{4[\Theta_c+(2A/5)(256/3125)]}} .
$$
The first keeps the required shear correlation below $C$ for equal diagonal variances. Omit it for zero slip. The second ensures the wind fraction can carry its turbulent mass current since $(1-z)/z=r(1-Y)/(1+rY)$. The third keeps $D/\sqrt S$ below the full depth $\delta$. It uses $D=2\delta j(1-Y)^2/\rho$ and $\max Y(1-Y)^4=256/3125$. One may replace $\Theta_c$ by $S_c+2h_c/5$ in these limits.

These tests leave the geometric depth, shared gas inventory and age to be checked. In an evolving layer the local velocity and composition gradients determine the required stresses. The wind can enter a slowly moving surface well before the incoming speed and temperature occur inside it. At such a feed the unresolved slowdown releases additional kinetic energy and can do pressure work. It must be included in the energy and momentum budgets.
