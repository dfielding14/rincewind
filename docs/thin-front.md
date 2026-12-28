[Choose a model](models.md) · [Cooling parcels](parcel-cooling.md) · [Full steady layers](shear-layers.md)

# Where does a cloud radiate the energy it gains from the wind?

A parcel cooling at constant pressure releases the same energy per unit decrease of its specific enthalpy. A cloud surface can conduct energy across a poor radiator and release it in cooler, denser gas. This changes the spectrum that heats the rest of the wind. It can also change how fast the cloud grows.

Try both hypotheses on the same wind. `CloudTail()` uses a parcel. **`CloudTail(thin_front=1.)`** approximates an interface with most of its radiative loss concentrated near its cold edge. You can also use `thin_front` with [`StirredTail`](inward-mixing.md). This experimental option leaves the default Fielding & Bryan law and the transport of heat across resolved cells unchanged.

## Change one cloud law

~~~python
from dataclasses import replace
from rincewind import radhydro as rh
from rincewind.clouds import Clouds
from rincewind.cloud_laws import CloudTail

clouds = Clouds(0., 0., 1.e28, 8.e11, f_cool=1., f_mix=1., law=CloudTail())
net = rh.hydrogen([13.6, 54.4, 500.])
for exponent in (None, 1.):
    cl = replace(clouds, law=CloudTail(thin_front=exponent))
    model = rh.Medium(clouds=cl, slip_heat=1., interface_light="path")
    w = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, medium=model)
    state = w.initial(1., 1.e6, 5.e7, ions=[0., 1.],
                      clouds=rh.CloudSeed(1.e-25, temperature=1.e4))
    s, rates = rh.cloud_rates(w, state)
    print(exponent, "growth rate [g/s]", float(rates.grow.sum()))
~~~

Compare `wind.transfers(state)` and the photon and energy budgets as the wind evolves. Set `interface_light=False` in a separate trial to let the lost energy escape without reabsorption. In [`bubble`](running.md), supply the changed law in the same way. The calculation there uses code units and has no ion populations or radiation field.

## One integral sets both the time and the spectrum

Let $h_h,h_c$ be the specific enthalpies of the wind and cloud, $K=w^2/2$ the remaining shear energy per gram of wind, and $A=h_h-h_c+K$. Write $\rho$ for density and $\mathcal L$ for loss per volume along an isobar. Set the diffusivity proportional to $\rho^{-p}$ where the light is produced. The inward conductive energy flux is $F=\rho D\,\partial_z h$, with $z$ increasing toward the wind. If energy advection and local shear work in the bright region are small, $\partial_z F=\mathcal L$. Insulate the cold edge. Then $F^2(h)=2\int_{h_c}^h \rho D\mathcal L\,dh$. Equating the incident flux to $\rho_h v_{\rm in}A$ gives
$$
I(h)=\int_{h_c}^h(\rho/\rho_h)^{1-p}\mathcal L\,dh,\qquad
\tau_*=\frac{D_h}{v_{\rm in}^2}=\frac{\rho_h A^2}{2I(h_h)},\qquad
\frac{Q(<h)}{Q}=\sqrt{\frac{I(h)}{I(h_h)}}.
$$

The wind calculation uses $\tau_*$ in the [growth and escape rates](cloud-growth.md). The incident area and available stirring still limit the uptake. The exchange calculation determines how much power to radiate after paying for acceleration, stirring and any heat retained by the cloud. Distribute **that power** according to $Q(<h)/Q$. This assumes those mechanical costs change the total light without changing its spectrum.

At $p=1$ the dynamic coefficient $\rho D$ is constant. Try $p=0.5$ for an eddy length independent of temperature and a speed proportional to the isobaric sound speed. The [integrator](../rincewind/cooling_front.py) accepts $0\le p\le 2$. It integrates a piecewise power law exactly in code units. With atomic data it interpolates density and weighted loss linearly in $h$ and photon yield per erg linearly in $I$. A knot with zero loss receives no light. A gap with zero loss has constant $I$. Uptake stops if the energy interval is empty, outside the supported range or has zero integrated loss.

## Check the approximation

- Leave `supply="unlimited"`. The [parcel supply options](cloud-growth.md) need a residence time for wind material. A front's width and speed alone do not give that time. Use the material checks below instead.
- In a radiating wind the incident enthalpy includes stored ionization energy in time-dependent mode, any energy lost from the slip in a [bow shock](cloud-mixtures.md), and any `capture_eddy_heat`. Evaluate $\rho_h$ at that enthalpy and the pressure of the patch. The path uses the mixture's gas-phase elemental abundances at both boundaries. The cloud boundary uses its kinetic temperature. Each encounter has its own pressure, composition and uptake.
- This model assumes collisional ionization equilibrium along the interface. The rest of the wind and the dust can evolve with nonequilibrium charges and radiation. Keep `capture_dust`, `capture_nei`, `selective_capture` and `molecular` off. The surface model has no clock for the transit of an individual ion or grain. Take `cooling_fraction=1.` and `slip_heat=1.`.
- Compare `1/s.inv_capture` with `layer.time` from [`rh.shear_layers`](shear-layers.md) using the same mixture and exponent. For this comparison set `capture_eddy_heat=0.`. An extended cooling minimum can force a slower front. A reversal of the temperature gradient can let some gas radiate **above** the wind temperature, which this approximation misses.
- Check how much wind material, cloud material and volume a steady layer needs. Use [`rh.shear_limits`](layer-limits.md) with `composition=None` to screen a cell without solving for the full profile. Also compare `rh.capture_times`, which always evaluates a *parcel*. A large predicted uptake by either model does not show that the wind can sustain it.

The large-contrast limit illustrates why the spectrum matters. For constant cooling coefficient, $\mathcal L\propto T^{-2}$ at fixed pressure and particle mass. Take $p=1$. The front radiates $1/\sqrt 2$ of its power below $2T_c$ as $T_h/T_c$ grows. A parcel starting at $\sqrt{T_c T_h}$ radiates a vanishing fraction there. With no shear the front and this parcel have **identical cooling times** for any contrast. Check both temperature distributions even if the mass exchange agrees.

See the [analytic tests](../tests/test_thin_front.py) and related [transport solutions](https://arxiv.org/abs/2211.01395).
