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

If pressure rises faster than cloud eddies can decay, test [reversible compression of the cloud face](eddy-compression.md). This option increases the variance at a compressed surface and rejects uptake if the wind cannot supply the required random enthalpy.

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

## Use in a wind

In the [two-surface experiment](shear-drive.md#check-two-cloud-surfaces)
change one line to `shear_drive=rh.EntropyDrive()`. Compare the estimates
with the resolved profiles from `rh.driven_layer`.

| Cloud temperature | Turbulent heat fraction | Depth / head radius | Fraction of cloud required | Time to supply the wind material |
|---:|---:|---:|---:|---:|
| 10,000 K | 1.05% | 0.062 | 0.104 | 251,000 yr |
| 15,000 K | 1.04% | 0.068 | 0.009 | 7,630 yr |

The allowed capture rate falls. The small turbulent share still costs energy.
Random pressure becomes especially important as the gas cools.
Check `p.checks["correlation"]` and `p.checks["ram"]` for the momentum
fluxes. The latter measures the fractional pressure error from neglecting
normal acceleration. `share_error` compares the estimate in the wind with
the independent calculation of $\lambda$.

Use `rh.driven_limits` to set a lower bound on what **any** steady solution
would require, then compare the full profiles with `rh.forming_layer`.
The [startup calculation](forming-layer.md) and its delivery bound apply to
this pressure law too. The layer keeps its initial mass. Its light and
wind delivery take different times to reach the steady values.

Both `ShearDrive` and `EntropyDrive` use `CloudTail(thin_front=1.)`
with pressure support in the wind and the clouds. `layer_support` specifies
how much of the available variance to assign. For `EntropyDrive` with
`postshock=True, shock_pressure=True` the shock Mach number uses thermal
plus assigned random stress. The compression ratio is that of a monatomic
gas. The assigned velocity variance is unchanged across the shock, so the
gas receives the full decrease in directed kinetic energy as thermal
enthalpy. This conserves the normal momentum flux of the upstream model.
With `shock_pressure=False` the cooling layer returns to the ambient
thermal pressure without modeling the relaxation behind the shock.

By default a single pressure applies to the entire surface. With
`EntropyDrive` and `postshock=True`, set `annuli=5` to separate
the [shocked face from the sides and wake](windward-cloud.md).
Inspect each surface separately with `rh.driven_layer(..., path=i)`.

### Approximations in the wind solver

To estimate the pressure curve for all the clouds in one pass, write
$Z=(\Theta/\Theta_h)^{2/3}$. The first law above gives
$$
d[(S-\lambda\Theta)Z]=\tfrac23\lambda Z\,dI .
$$
Given a trial curve, integrate $Z\,dI$ along the temperature grid.
Obtain $\lambda$ by matching $S_h$, then update $S$ with a Newton step
at each knot. Check sensitivity to `EntropyDrive(iterations=6)` and
resolution of the cooling table. The default is three passes. In
particular, check the density in rapidly ionizing gas. The wind uses
the [thin front estimate](thin-front.md) on this grid for the time and
spectrum. It also checks that the estimated cooling is strong enough
to overcome shear heating near the surface.

The momentum limit uses a **lower bound** independent of the iterative
solution. Integrate the last equation from the cloud to the wind.
Since $I$ is nondecreasing and $Z_c\le Z\le 1$ between the edges,
$$
L=\frac{S_h-S_c Z_c}{\Theta_h-\Theta_c Z_c+(2/3)\Delta I}
\le \lambda \le
\frac{S_h-S_c Z_c}{\Theta_h-\Theta_c Z_c+(2/3)Z_c\Delta I}.
$$
Use $p_*=\min(p_c,L)$ in the three transport tests above. Reject an
unsupported thermal path or one where the upper bound on
$\lambda$ reaches $3/5+2p_c/5$. Require positive support in both
phases. The upper bound can reject a regular solution if binding
energy changes rapidly. The independent surface solver can test this.

Also limit the current of resident gas returning from the cloud.
As in [the shear model](shear-drive.md), require
$(4+f)(1-f)(j\Theta_c/(fP))^2\le S_c$. Repeat this test using
the density and velocity variance of the participating cloud gas
before compression. In a layered cloud with surface exchange, use
the variance in the outermost layer. Use a separate
[upper bound on the depth](layer-depth.md) for all steady solutions
on the estimated cooling table. Check `depth_bound` using an
independent, finer table. Set `correlation=.15`, `width=.5` and `ram=.03`
to recover the defaults. The last constraint bounds $j^2
|\Theta-\Theta_h|/P^2$ using $d\Theta/db\le 2/5$ even if shear heats
the layer above the incident enthalpy.

Try [`inventory=True`](layer-budget.md) to restrict the combined uptake
of all the supported layers by the participating cloud mass, diffuse
wind mass and open volume. Dense layers can require substantial mass
even when their depth is small.

### Where does the energy go?

The energy actually lost by the wind sets the budget. Preserve up to
$5 S_c/2$ of random enthalpy per newly captured gram. Add the rest of
the assigned eddy energy to the released gas enthalpy and recoil.
The cloud receives `skin_heat` of this sum. Send a fraction $\lambda$
to its internal motions. Send the rest to the outer layer as heat. Charge states keep
their binding energy during capture. Charge populations in the wind
can evolve even though this surface spectrum assumes equilibrium.

The cooling gas can do work on the motions even at negligible slip.
Let $A$ be the available energy per gram, $B$ the tangential recoil
energy and $N=5(S_h-S_c)/2$ the net random enthalpy carried in.
The pressure work on the eddies along the isobar is
$-\int_c^h\Theta\,dp=\lambda(A-B)-N$. Thus shear, eddies and work
together supply $(1-\lambda)B+\lambda A$. After dissipation the
energy per incident gram left for stirring is $\lambda\beta A$,
where $\beta$ is `skin_heat`. In the wind calculation use the
actual available energy for $A$. This assumes the same turbulent
share when the charge states depart from equilibrium.

Unused eddy power leaves promptly with the rest of the interface light.
Dissolving remnants cannot retain heat. Use `wind.transfers(state)`
to compare `skin_heat`, `internal_capture`, `mixing_loss` and
`dropout`. The latter is the kinetic energy removed from diffuse
eddies. It is already accounted for in the other transfers.
Wind carried by the cloud transports random enthalpy, including
pressure work. Follow that energy through the same layers as the
captured ions. An enthalpy of $5S_c/2$ raises the kinetic inventory
by $3S_c/2$ per gram. The additional stirring acts on existing gas.

In a resolved profile, `hot_density_ratio` and `cold_density_ratio`
compare the modeled densities with the incoming wind after any
shock and the actual surface of the cloud. The estimated available
energy divided by the local release without exchanging binding
energy is `energy_ratio`. Large deviations from unity can signal
an ionization or pressure adjustment at an edge.

`surface_rms` is another important check. In a steady layer the
inward flux of gas heat at the surface is $j(1-\lambda)\beta A$,
where $\beta$ is `skin_heat`. Suppose moving parcels alone supply
this heat. Divide by $\rho_c\sqrt{S_c}\,h_c$ to obtain
$r=\operatorname{Cov}(v_n,h)/(\sigma_n\bar h)$. The covariance
and mean use mass weights. Cauchy–Schwarz requires $\sigma_h/\bar h
\ge r$. For $h\ge0$, there must be parcels with $h\ge(1+r^2)\bar h$
and parcels with inward velocity at least $r\,\sigma_n$ above the mean.
This follows from $\langle h^2\rangle\le h_{\max}\bar h$ and
$\langle(v_n-\bar v_n)h\rangle\le(v_{\max}-\bar v_n)\bar h$.
For example, $r=3$ requires enthalpies at least ten times the mean.
A narrow, nearly isothermal population cannot carry this heat.
Count any contribution from relative motion of resolved streams only once.

`surface_rms` uses the supported pressure of the layer and enthalpies
including binding. `face_rms` makes the same test in the outer cloud
before compression. It excludes binding because ions keep that energy
in the wind solver. A large difference can signal a need to model
how long the compressed cloud stays hot and dense.

There is no universal calibration. Local dissipation is nonnegative
along the stated isobar. The entering gas, circulating cloud material
and equilibrium mixture can have different charge states. This model
does not guarantee that every element can carry its required flux.
Use the [ion tests](layer-reactions.md) or let
[stripped material](stripped-gas.md) keep its chemistry as it travels.

[Wind implementation](../rincewind/radhydro/entropy_drive.py) · [Working examples and conservation tests](../tests/test_entropy_drive.py)
