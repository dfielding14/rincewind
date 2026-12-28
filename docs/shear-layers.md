[Select a model](models.md) · [A single cooling parcel](cooling-bounds.md) · [Solver](../rincewind/shear.py) · [Analytic tests](../tests/test_shear.py)

# Can a steady mixing layer fit around a cloud?

Once you have a profile, [follow a trace element](layer-reactions.md) to test how much each donor has to supply for a line to form.

A wind flowing past a cold cloud can transfer momentum, heat and material across its surface. Consider a layer in which turbulence dies away at the edge facing the undisturbed wind. Can the layer radiate the incident energy? **How much gas and how much time would it need?**

This is a diagnostic for a single interface. The wind solver and its cloud growth law are unchanged. A steady solution may require many times the mass present in the cell, or longer to assemble than the age of the wind.

Try the [minimum mass and volume test](layer-limits.md) before solving for a layer. To evolve a wind with an approximate interface spectrum and uptake, see the [thin front](thin-front.md).

## Try a constant radiative loss

~~~python
import numpy as np
from rincewind.shear import layers

h = np.geomspace(1., 4., 129)  # specific enthalpy
density = 4. / h                # ideal gas at constant pressure
loss = 2.                       # power per volume
front, = layers(h, density, loss, cold=1., hot=4., slip=2.)
print(front.time, front.speed(.2), front.width(.2))   # 5, 0.2, 0.5
print(front.light @ front.fraction)                    # 1/3
print(front.wind_ratio, front.time / front.thin_time)  # 1, 2.4
~~~

In the cloud frame the diffuse gas delivers 3 units of excess enthalpy and 2 units of kinetic energy per unit mass. The cloud receives the tangential impulse. All 5 units of energy become light in the steady layer. Its temperature rises quadratically with the local wind mass fraction $Y$. Material near the cloud velocity produces most of the light.

The argument of `speed` and `width` is the positive transport amplitude $D_0$, in units of length squared per time. The local turbulent diffusivity of the undisturbed wind in this model is zero.

## Use the gas in one radial cell

This hydrogen example has two [shock angles](cloud-mixtures.md). Use the projected area fractions to divide the exposed surface between them. Their shares of the **captured mass** can differ from their shares of the area.

~~~python
from rincewind import cloud_ratios, radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds

law = CloudTail(postshock=True, annuli=2, shock_pressure=True, cooling_fraction=.98)
cl = Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1., law=law)
cfg = rh.Medium(clouds=cl, slip_heat=1.)
net = rh.hydrogen([13.6, 54.4, 500.])
wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=cfg)
state = wind.initial(1., 1.e6, 5.e7, ions=[0., 1.],
                     clouds=rh.CloudSeed(1.e-25, temperature=1.e4))

j, i = 0, 0                             # stream and radial cell
gas, rates = rh.cloud_rates(wind, state)
phase = wind.phases(state)
area = phase["interface_area"][j, i] * cloud_ratios.weights(gas, law)[0][:, j, i]
uptake = rates.grow[j, i] * law.shares(gas)[:, j, i]
for path in range(law.n_paths):
    S, G = float(area[path]), float(uptake[path])   # cm², g/s
    if G == 0.:
        continue
    for front in rh.shear_layers(wind, state, i, stream=j, path=path):
        v = G / (S * front.hot_density)
        D0 = front.time * v**2
        print("Path", path, "peak h [erg/g]", front.maximum, "required D0 [cm²/s]", D0)
        print("Fraction of wind mass", G * front.wind_time / phase["mass"][i, 0])
        print("Fraction of cloud mass", G * front.cloud_time / gas.M[j, i])
        print("Fraction of cell volume", G * front.volume.sum() / gas.volume[i])
        print("Width / head radius", front.width(D0) / phase["cloud_head_radius"][j, i])
        print("Light below 30,000 K", front.light[front.temperature < 3.e4].sum())
~~~

Each solution for a given path is an alternative. **Choose one per path** before adding up the required wind mass and volume across paths and streams. Sum the cloud mass separately for each stream. A fraction above 1 rules out that combination. Compare `wind_time`, the time to supply the layer's wind material, with the cloud age and local wind travel time. `cloud_time` gives resident mass per unit uptake rate even when there is zero net flux of cloud material.

Here the two patches need only 0.76% of the cell volume. Together they need **1.36 times the wind mass and 47 times the cloud mass**. Both layers are also wider than the cloud head radius. This steady model cannot sustain the prescribed capture in this cell.

For a measured or assumed patch area $S$ and capture rate $G$, the required speed is $v_{\rm in}=G/(S\rho_h)$. The width equals `G * front.volume.sum() / S`. Increasing $S$ reduces the width and required $D_0$. At fixed $G$ the masses and volume are unchanged. If the model discounts sheltered surfaces, use `phase["capture_area"]`. With one path use `G = float(rates.grow[j, i])`. These instantaneous gross rates precede donor limits.

The selected path sets pressure and shock heating. We treat the entire remaining slip as tangential. Set `composition` from 0 (cloud, the default) to 1 (wind) to blend gas-phase elemental abundances. They stay fixed throughout the layer. Paths differing only in donor mass ratio give identical profiles at fixed composition. We use the cloud's temperature and the incident wind's specific enthalpy, including stored ionization energy if ions evolve, plus shock heat. In collisional equilibrium the hot temperature and density can then differ from the wind's.

## How do heat and shear move?

Impose a constant thermal pressure and a normal mass flux $j=\rho_h v_{\rm in}$ toward the surface. Take the same diffusivity for enthalpy, momentum and material. The tangential velocity then changes from zero at the surface to $w$ in the wind as $u=wY$. Our **trial** transport law with `exponent` $p$ is
$$
\rho D=\rho_h D_0 (1-Y)^2 g(h),\qquad
g=(\rho/\rho_h)^{1-p}.
$$

Conservation of wind material gives the outward distance $ds=(D_0/v_{\rm in})(1-Y)g\,dY$. The width is finite. At fixed $Y$, $p=0$ gives constant kinematic diffusivity and $p=1$ constant dynamic diffusivity. For the default $p=1$ the width is $D_0/(2v_{\rm in})$. This law is independent of transport through the [resolved gas](turbulence.md).

Put $K=w^2/2$, $A=h_h-h_c+K$, and $H=h+KY^2$. In excess of $jh_c$, the energy flux into the layer is $jF$, where $F=H-h_c+(1-Y)dH/dY$. With net radiative loss $\mathcal L$ per volume and $\tau=D_0/v_{\rm in}^2$, energy conservation gives
$$
\frac{d^2H}{dY^2}=\frac{\tau}{\rho_h} g\mathcal L,\qquad
\left(\frac{dh}{dY}\right)^2=
\frac{2\tau}{\rho_h}\int_{h_c}^h g(e)\mathcal L(e)\,de-4K(h-h_c).
$$
At the cold edge take $h=h_c$ and $dh/dY=0$. The other boundary requires $h(1)=h_h$. The [integrator](../rincewind/_shear.py) varies $\tau$ until the path spans one unit of $Y$. It interpolates $\rho$, $g$ and $g\mathcal L$ linearly in $h$ and integrates each interval analytically. To check the light against the volume, divide the interpolated $g\mathcal L$ by the interpolated $g$ at each node. Interpolating $\mathcal L$ alone can give a different answer when $p\ne1$.

`fraction` and `enthalpy` are quadrature nodes. `light` weights each node by $dF/A$, `volume` by $\tau (1-Y)g\,dY/\rho_h$ and `mass` by $\rho$ times the same factor. These weights include the mesh spacing. For a line with local fraction `f` of the radiative loss at each node, its luminosity is `G * front.available * (front.light @ f)`. Adding this light to the simulated interface emission would count the same energy twice.

## Does the temperature turn over?

`time` gives $\tau$. Compare it with `thin_time`, the estimate $\tau_{\rm thin}=\rho_h A^2/(2\int_{h_c}^{h_h}g\mathcal L\,dh)$. Let $k=K/A$. The mean $r$ of $Y/(1-Y)$ weighted by light is `front.wind_ratio`. Since $dF=(1-Y)H''dY$, we have $Ar=\int_0^1 YH''dY=H'(1)-A$. The hot-edge slope and the first integral give

$$
\frac{h'(1)}{A}=1-2k+r,\qquad
\frac{\tau}{\tau_{\rm thin}}=1+2(1-2k)r+r^2.
$$

A negative slope means the layer peaked above $h_h$. The thin estimate works when $r\ll1$. Even a faint tail of emission close to $Y=1$ can make $r$ large.

Try changing the `CloudSeed` temperature to 11,800 K. Path 0 at the rim now gives three profiles with $r=0.748$, $0.240$ and $0.058$. Here $2k-1=0.494$, so the last two turn over. The first two widths agree to one part in a million, yet their wind masses differ by a factor of 4.3. All three widths are still comparable to the head radius.

## What if the surface absorbs some heat?

Pass `to_cloud=0.03` to `shear.layers` or `rh.shear_layers` to conduct 3% of the incident power into the cloud. In each solution `front.light.sum() + front.to_cloud` is 1. Multiply either by `G * front.available` to get the power in erg/s. This changes the temperature profile. Simply reducing the normalization of the original spectrum can miss the effect.

For heat fraction $\beta$, $h'(0)=A\beta$. Add $A^2\beta^2$ to the first integral above. In particular a steady front with time $\tau$ requires
$$
\beta^2 \ \ge\ \max_{0\le e\le 1-k}
 \left[4ke-\frac{2\tau}{\rho_h A^2}\int_{h_c}^{h_c+Ae}g(h)\mathcal L(h)\,dh\right].
$$

A positive right-hand side rules out an insulated cloud at that rate. If losses vanish all the way up to $h=h_b$, the boundary flux per unit incident mass must exceed $|w|\sqrt{2(h_b-h_c)}$ to cross the gap. The code needs positive integrated loss between cloud and wind. When $\beta>0$ the loss can vanish at the surface.

With $r=$ `front.wind_ratio` and $q=(1-\beta)r$, the wind slope becomes $h'(1)/A=1-2k+q$ and
$$
\frac{\tau}{\tau_{\rm thin}(\beta)}
 = 1+\frac{2(1-2k)q+q^2}{1-\beta^2},\qquad
\tau_{\rm thin}(\beta)=(1-\beta^2)\tau_{\rm thin}(0).
$$
Use the same `to_cloud` in the [fast tests of material supply](layer-limits.md). Compare the bounds with `front.cloud_time`, `wind_time` and `volume` on each solution. The stability criterion below assumes $\beta=0$.

## Can a temperature disturbance grow?

The simple sign test here applies to `to_cloud=0.` only. When heat flows into the cloud, use the [mode count and surface response](layer-stability.md) with `stability=True`. Even a temperature reversal can occur in a stable layer.

If $1-2k+r<0$, the temperature has passed through a maximum. **That layer has a growing thermal mode if the cloud maintains its temperature and wind capture rate.** This result is for the isobaric model above. Compare the growth time with the cloud age. The sign alone gives no estimate of the rate. An insulated cloud whose temperature can change has a different response.

To see why, use $e=(h-h_c)/A$, $C=\rho g/\rho_h$ and $R=\tau g\mathcal L/(\rho_h A)$. Hold the thermal pressure, $D_0$, the slip and the two reservoir temperatures fixed. With mass per area $m$ increasing toward the wind, the inward diffusive flux of wind material in units of $j$ is $Q=\rho^2 D\,\partial_m Y/j$. On the steady solution $Q=1-Y$ and $e''+2k=R(e)$, where primes denote derivatives in $Y$.

Allow heat flux into the cloud during a disturbance. Write $f=\delta e$, $B=\delta Q$ with time dependence $\exp(\lambda t/\tau)$ and zero values of both at the endpoints. The mass per $dY$ in units of $j\tau$ is $C(1-Y)^2/Q$. Its evolution and heat diffusion at fixed $Y$ give
$$
(-\partial_Y^2 + R_e + \lambda C)f = 2RB/(1-Y),\qquad
(-\partial_Y^2 + \lambda C)B = \lambda(1-Y)C_e f .
$$

Subscripts denote derivatives in $e$. With constant $C$, the material disturbance decays independently. The function $e'$ solves the undriven thermal equation at $\lambda=0$ and vanishes at the cloud. By the Sturm oscillation theorem, each internal zero of $e'$ gives one growing mode. For example, if $C=1$, $R_e=-\omega^2$ and $e\propto1-\cos(\omega Y)$, the largest thermal growth rate is $(\omega^2-\pi^2)/\tau$. [The analytic test](../tests/test_shear.py) crosses this threshold.

For positive variable $C$ and bounded piecewise smooth coefficients, shoot the two equations from $Y=0$ with unit initial slopes in turn. These values at the wind are finite even if $f'$ diverges there for a trial slope. The determinant of their endpoint values is negative at $\lambda=0$ if $e'(1)<0$, since it equals $e'(1)/e''(0)$. At large positive $\lambda$ it is positive. Indeed a zero would require $\|B/(1-Y)\|_\infty\le\|C_e/C\|_\infty\|f\|_\infty$ by the maximum principle. At the largest $|f|$ the thermal equation then gives $\lambda\min C\le 2\max R\,\|C_e/C\|_\infty-\min R_e$. This bound holds as the coupling is turned off, when the large-$\lambda$ determinant is positive. Hence there is a zero at a positive growth rate. **A rising layer may still have other instabilities.**

## When should I distrust a steady layer?

- The gases must be near pressure balance. Require $j/\rho$ well below the sound speed throughout the layer, especially where the density is lowest. Check that the surface can accept stress $jw$ and that the width is small compared with the local radius of curvature.
- This diagnostic uses full shear heating and ignores eddy heating, external radiation and chemical evolution along the path. Thermal balance at the cold edge may violate the requirement of a positive one-sided loss there. A surface that takes up heat has different boundary conditions.
- A cooling minimum can support several profiles with nearly the same inward speed and very different spectra. The calculation tests rising profiles and searches for one temperature reversal. It can miss nearly coincident solutions. **The order of the results says nothing about their stability.**
- Nonnegative losses make $H$ convex, so $h\le h_c+AY-KY^2$. If $K>h_h-h_c$, extend the table to at least $h_c+A^2/(4K)$, the maximum of this bound.
- Check the atomic rates and pressure. Repeat at finer spacing in enthalpy, especially when a line is narrow or a cooling minimum lies close to a boundary.

For related models see [Chen, Fielding & Bryan](https://arxiv.org/abs/2211.01395) for shear and heat transport in radiative mixing layers and [Fielding & Bryan](https://doi.org/10.3847/1538-4357/ac2f41) for cloud exchange in galactic winds. Here the steady stress on the cloud and the quadratic decay of turbulence toward the wind are additional assumptions.
