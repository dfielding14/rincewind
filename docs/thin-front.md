[Choose a model](models.md) · [Cooling parcels](parcel-cooling.md) · [Full steady layers](shear-layers.md)

# Where does a cloud radiate the energy it gains from the wind?

A parcel cooling at constant pressure releases the same energy per unit decrease of its specific enthalpy. A cloud surface can conduct energy across a poor radiator and release it in cooler, denser gas. This changes the spectrum that heats the rest of the wind. It can also change how fast the cloud grows.

Try both hypotheses on the same wind. `CloudTail()` uses a parcel. **`CloudTail(thin_front=1.)`** approximates an interface with most of its radiative loss concentrated near its cold edge. You can also use `thin_front` with [`StirredTail`](inward-mixing.md). This experimental option leaves the default Fielding & Bryan law and the transport of heat across resolved cells unchanged.

The wind need not be able to remove tangential momentum at the rate
suggested by cooling alone. To test the available stress and the size
of the layer, see [uptake limited by stirring](shear-drive.md).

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

## Let the cloud absorb heat

In a radiating wind try `skin_heat=.03, implicit=True`. Use a single cloud layer or select a [surface layer](cloud-skin.md) with `exchange_depth`. If a fraction $b$ of the incident flux passes through the cold boundary, $F_c=b F_h$. Subtract $F_c^2$ before equating the flux integral to the cooling. The new time and fraction of radiated energy below $h$ are

$$
\tau_*(b)=(1-b^2)\tau_*(0),\qquad
\frac{Q(<h)}{Q}=\frac{\sqrt{b^2+(1-b^2)I(h)/I(h_h)}-b}{1-b}.
$$

Choose $0\le b<1$. The rate calculation treats the full incident energy as available. In the energy update the surviving cloud gets a fraction $b$ of the thermal and slip energy left after stirring. This amount is withheld from the interface light. Check `wind.transfers(state)["skin_heat"]`. Stored ionization energy travels with the transferred ions. Absorption of photons by clouds is a separate source of heat.

## Can turbulence support the cooling gas?

The default is constant thermal pressure. A cloud supported by random motions can have a much lower gas density than this assumption predicts. With both `turbulence` and `internal` turned on, try `layer_support=1.` in `Medium`. The trial pressure along the front is $P+\rho u^2$ with the same one-dimensional velocity variance $u^2$ throughout. To match both donors we would need

$$
u^2=\frac{P_h-P_c}{\rho_c-\rho_h},\qquad
\rho(T)=\frac{P_h+\rho_h u^2}{\theta(T)+u^2}.
$$

Here $\theta$ is the thermal pressure per unit density at equilibrium. Use the thermal cloud surface and the wind after any assumed shock on this patch. Set $u^2$ to zero if the contrast or pressure difference is nonpositive. Cap it at the smaller of the available cloud and wind variances, then multiply by `layer_support`, a number between zero and one. This changes the density used for collisional quenching and volumetric cooling. The contribution to specific enthalpy from common motions cancels between the two boundaries.

The caps use the mean cloud motions and total diffuse turbulent pressure. Only eddies small enough to span the cooling zone should enter, so using the maximum everywhere may overestimate the support. Smaller values bracket that uncertainty. This approximation supplies no additional energy or momentum. The caps, different ion fractions and composition can all prevent a density match. Check the endpoints of the full profile.

## Check the approximation

Both `rh.shear_layers` and `rh.shear_limits` inherit `skin_heat`, `layer_support` and the exponent of the thin front. Set `composition=None` to use the abundances of the chosen mixture. To try an insulated interface on this same solution, pass `to_cloud=0.` to both diagnostics. Choose `refine=2` or more in `rh.shear_layers` before [tracking rapidly reacting ions or grains](layer-reactions.md).

- Leave `supply="unlimited"`. The [parcel supply options](cloud-growth.md) need a residence time for wind material. A front's width and speed alone do not give that time. Use the material checks below instead.
- In a radiating wind the incident enthalpy includes stored ionization energy in time-dependent mode, any energy lost from the slip in a [bow shock](cloud-mixtures.md), and any `capture_eddy_heat`. In the integral, evaluate the wind density at that enthalpy and the adopted pressure. The path uses the mixture's gas-phase elemental abundances at both boundaries. The cloud boundary uses its kinetic temperature. Each encounter has its own pressure, composition and uptake.
- This model assumes collisional ionization equilibrium along the interface. The rest of the wind and the dust can evolve with nonequilibrium charges and radiation. Keep `capture_dust`, `capture_nei`, `selective_capture` and `molecular` off. The surface model has no clock for the transit of an individual ion or grain. Take `cooling_fraction=1.` and `slip_heat=1.`.
- Compare `1/s.inv_capture` with `layer.time` from [`rh.shear_layers`](shear-layers.md) using the same mixture and exponent. For this comparison set `capture_eddy_heat=0.`. An extended cooling minimum can force a slower front. A reversal of the temperature gradient can let some gas radiate **above** the wind temperature, which this approximation misses.
- Check how much wind material, cloud material and volume a steady layer needs. Use [`rh.shear_limits`](layer-limits.md) with `composition=None` to screen a cell without solving for the full profile. Also compare `rh.capture_times`, which always evaluates a *parcel*. A large predicted uptake by either model does not show that the wind can sustain it.

The large-contrast limit illustrates why the spectrum matters. For constant cooling coefficient, $\mathcal L\propto T^{-2}$ at fixed pressure and particle mass. Take $p=1$. The front radiates $1/\sqrt 2$ of its power below $2T_c$ as $T_h/T_c$ grows. A parcel starting at $\sqrt{T_c T_h}$ radiates a vanishing fraction there. With no shear the front and this parcel have **identical cooling times** for any contrast. Check both temperature distributions even if the mass exchange agrees.

See the [analytic tests](../tests/test_thin_front.py) and related [transport solutions](https://arxiv.org/abs/2211.01395).
