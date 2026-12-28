[Shear layers](shear-layers.md) · [Supply limits](layer-limits.md) · [Tests](../tests/test_shear_stability.py)

# Can a heated cloud sustain a temperature reversal?

Yes, in the planar model. The answer depends on where the heat goes. When the steady cloud takes up no heat, a temperature peak inside the layer implies growth at fixed uptake and fixed cloud temperature. Change just the thermal boundary condition and this criterion no longer works.

```python
import numpy as np
from rincewind import shear

front, = shear.layers([0., .3], 1., 1., cold=0., hot=.03,
                      slip=np.sqrt(1.94), to_cloud=.3, stability=True)
test = front.stability
print(front.maximum, test.critical)    # 0.08333..., -1
print(test.thermal_count())            # 0 with fixed temperature
print(test.real_growth(0.))            # False with fixed heat flux
```

Here the enthalpy is $0.3Y-0.27Y^2$ and peaks at almost three times the wind enthalpy. The loss per volume and density are constant, so perturbations obey diffusion equations with no growing modes. For simulated clouds, use `radhydro.shear_layers(wind, state, cell, stability=True)`. Test each returned solution.

## Read the result

`test.thermal_count(slope)` counts growing modes with the flow of material through the layer held fixed. `test.real_growth(slope)` lets this flow change, while fixing the capture rate at the cloud. It gives `True` if there must be a growing **real** mode, `False` if real growth is excluded, or `None` if the test is inconclusive. Growing oscillations are possible even when the result is `False`. The test gives no growth time.

The default `slope=np.inf` holds the cloud temperature fixed. For a finite heat capacity $M_c$ in units of mass, let $P_c(h_c)$ be the net power lost by the surface that accepts the heat. Use a nonnegative incremental loss slope $\chi=P_c'(h_c)/\dot M_w$ per unit wind uptake. With `slope=0.` the surface has no incremental loss. Its heat flux stays fixed only if it also has negligible heat capacity.

## Count growing modes with one static solution

Use the [linearized equations](shear-layers.md#can-a-temperature-disturbance-grow). Keep the reference $h_c$, excess energy $A$, time $\tau$ and uptake fixed when scaling a disturbance. The cloud can move in temperature. Conservation of surface enthalpy gives
$$
 f'(0)=(\chi+m_c\lambda)f(0),\qquad m_c=M_c/(\dot M_w\tau).
$$
Let $L=-\partial_Y^2+R_e$. Integrate $Lz=0$ from the wind with $z(1)=0$, $z'(1)=-1$. The slope $R_e$ of the weighted loss is constant on each segment of the enthalpy table, so the propagator there is analytic. Count interior zeros of $z$ to get `fixed`, the number $n_D$ of negative eigenvalues with both temperatures fixed. Then

$$
 \chi_*=\frac{z'(0)}{z(0)},\qquad
 n(\chi)=n_D+\mathbf 1[\chi<\chi_*].
$$

To see why, write $f=v+f(0)z/z(0)$. Then $v$ vanishes at both ends. Integration by parts gives
$$
 \int_0^1 (|f'|^2+R_e |f|^2)\,dY+\chi|f(0)|^2
 =\langle v,Lv\rangle+(\chi-\chi_*)|f(0)|^2.
$$
A negative direction is a growing thermal mode. The heat capacity changes the positive weight $\int C|f|^2\,dY+m_c|f(0)|^2$ and hence the **rates**, leaving the count unchanged. Equality at `critical` gives a neutral mode. If $z(0)=0$ the fixed-temperature problem is neutral. Any finite slope adds one growing mode by coupling this zero mode to the boundary value. Repeat with a finer table near either degeneracy.

An insulated steady layer starts at $E'(0)=0$. Since $E'$ solves the
same equation as $z$, their Wronskian gives $z(0)=E'(1)/E''(0)$.
The number of interior turns of $E$ then gives $n_D$. Both identities
remain useful when heating and cooling nearly balance over a long
interval. For other layers `marginal` flags $|\chi_*|>10^{12}$,
where the sign of the small static response at the cloud is suspect.
Treat counts near neutrality as provisional.

With live transport there are two sufficient tests.

- **Odd count without a neutral mode.** There is a positive real growth rate. The determinant for matching the two cold boundary conditions is negative at zero frequency. There the equation for material decouples. At large positive frequency the determinant is positive by the [same maximum principle](shear-layers.md#can-a-temperature-disturbance-grow) as for a fixed temperature. The nonnegative surface slope $\chi+m_c\lambda$ preserves this principle.
- **Zero count and $C_e\le0$.** A growing real mode is impossible. For $\lambda>0$ the shifted thermal form is positive. On each interval of constant sign of $f$, test its equation against $f$ restricted to that interval. The flux disturbance $B$ must have the same sign somewhere inside. Testing the material equation in turn requires $f$ to have the opposite sign somewhere on each sign interval of $B$. Thus each function needs at least as many sign changes as the other. Equal counts would require their initial signs to both agree and oppose, which is impossible.

These arguments assume positive density, nonnegative loss, bounded piecewise smooth coefficients and fixed wind conditions. Growing shear or pressure waves along the surface and reactions that change the cooling law during the disturbance are outside the test. Check the [mass and time required to build the layer](layer-limits.md) even when no growing mode is found.
