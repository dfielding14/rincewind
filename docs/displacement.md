# When clouds take up space

Try moving some wind gas into a separate stream without changing its velocity, entropy or composition. The pressure in a closed cell should stay the same. The dilute approximation in the [coupled wind solver](radiating-clouds.md) assigns the full cell volume to diffuse gas and stores cloud enthalpy separately. As the cloud filling fraction grows from $f_1$ to $f_2$, that approximation gives $P_2/P_1=(1+\gamma f_1)/(1+\gamma f_2)$ in this experiment. The error persists even with arbitrarily short timesteps.

`Displacement` is an **experimental** option that gives the streams and the wind complementary volumes. It also requires an effective viscosity for all phases. Without such a stress the equations can amplify short waves arbitrarily fast when the phases drift. The viscosity is an uncalibrated input with units of cm²/s. Try several values at fixed resolution, then refine the grid at fixed viscosity.

## Try a moving wind

```python
import numpy as np
from rincewind import radhydro as rh
from rincewind.clouds import Clouds, Sizes

R = 3.e18
size = Sizes([1.e23, 3.e22], [1., 0.])  # parent and detached parcel masses [g]
gas = rh.Medium(clouds=Clouds(0., 0., size, 8.e11), implicit=True,
                stripped=rh.StrippedGas(capture=.5),
                displacement=rh.Displacement(viscosity=1.e25))
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(),
               medium=gas, material_face=4, photons=1.e43)
v = 1.e7*wind.inputs.grid.center/R
seed = rh.CloudSeed([[2.5e-24], [0.]], velocity=.8*v, temperature=1.e4)
start = wind.initial(.1, 1.e6, v, ions=[0., 1.], clouds=seed)
s = wind.advance(start, 1.e9)

a = wind.phases(s)
volume = (a["mass"]/a["density"]).sum(1)
np.testing.assert_allclose(volume, wind.grid(s).volume)
print("Largest filling fraction", s.medium.peak_filling)
print("Viscous heat per stream [erg]", wind.transfers(s)["viscous_heat"])
speeds = wind.pressure_modes(s, wavelength=R)
growth = max(0., max(z.imag.max() for z in speeds)) * 2*np.pi/R
print("Fastest local growth rate at that wavelength [1/s]", growth)
check = rh.cloud_checks(wind, s, previous=start)
print("Pressure-driven surface Mach number", np.nanmax(abs(check["adiabatic_motion"])))
```

The example uses very small parcels to allow fast pressure equilibration. Repeat with both masses multiplied by a million. At a given density the sound-crossing time of a cloud then increases by a factor of 100. Its optical depth and interaction rates also change.

The initial hydrogen density is **intrinsic to the diffuse gas**. The cloud seed gives mass per full shell volume. With the same initial densities, temperatures and rms speeds, displacement preserves the common pressure and reduces the diffuse mass. To match the masses instead, multiply the initial diffuse hydrogen density in each shell by $1+f$, where $f$ is that shell's initial dilute filling fraction. The common pressure rises by the same factor and the new filling fraction is $f/(1+f)$. Start each run with the desired volume assumption.

This option supports independent streams or [sectional populations](cloud-collisions.md) with FB22, [CloudTail](cloud-growth.md) or [MixingParcel](interface-law.md), including surface exchange, internal motions, isotropic eddies, grains, and fixed or moving cells. [Multiple stripped mixtures](stripped-gas.md) use a separate whole-cloud exchange model. [Line trapping](line-trapping.md) works within uniform and layered spheres. The separate `capture_lines` option requires a [cooling path](parcel-cooling.md) and a fine-structure table.

For independent streams you can add `response=1./3.` to [let expanding clouds compress the wind](cloud-compression.md). The pressures can then differ. The examples and equations below use instantaneous pressure balance. Detached streams and colliding populations require that balance when using displacement.

Displacement requires isotropic pressure support. Turbulent flux memory also needs a [positive response time for changes of open volume](porosity.md). Setting `displacement=None` retains the dilute model. The solver stops and reports the nearly full shell if less than $10^{-8}$ of its volume is left for diffuse gas.

## Follow a growing cloud

Try two layers of hydrogen in each cloud. Material enters and leaves through the outer 20% by mass. Let that layer keep 10% of the available heat from capture. Transport the [prompt light](parcel-cooling.md#which-photons-does-the-layer-emit) from gas cooling along the interface.

```python
import numpy as np
from rincewind import radhydro as rh
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds

R = 3.e18                          # source radius [cm]
clouds = Clouds(0., 0., 1.e28, 8.e11, law=CloudTail(cooling_fraction=.98))
medium = rh.Medium(clouds=clouds, displacement=rh.Displacement(1.e25),
                   implicit=True, layers=2, exchange_depth=.2, skin_heat=.1,
                   slip_heat=1., interface_light="path")
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=medium,
               material_face=4, photons=1.e43)
seed = rh.CloudSeed(3.e-23, velocity=1.e6, temperature=1.e4)
s0 = wind.initial(1., 1.e6, 3.e7, ions=[0., 1.], clouds=seed)
s = wind.advance(s0, 1.e9)          # 31.7 years
a = wind.phases(s)
print("Peak filling", float(s.medium.peak_filling))
print("Fraction of cloud mass from surviving heads",
      a["cloud_retained_mass"].sum()/a["mass"][:, 1:].sum())
print("Largest volume error", np.max(abs((a["mass"]/a["density"]).sum(1)/wind.grid(s).volume-1)))
print("Energy error", wind.residuals(s)["energy"]/s.initial[2])
```

Expect a peak filling fraction near 0.090, a surviving fraction near 0.9992 and both errors below $10^{-12}$ with 64-bit arithmetic. These are checks on a short integration. Repeat with a smaller step and different viscosities.

The radius comes from the cloud volume at the **total** confining pressure. Cooling uses the diffuse **thermal** pressure. The ram force acts on the surviving head. The tail can enlarge the cooling area without adding extra volume. Viscosity changes velocities and heats each phase. It leaves the surviving mass and the ratio of the stretched area to the sphere area unchanged. The physical area still varies as the cloud expands or contracts. Stripping removes launch material in proportion to its share of the **whole** cloud, even when the chemical composition of the shed gas comes from the skin.

When the open volume shrinks, the intrinsic wind density can stay finite even as its mass approaches zero. Capture by a large population of long tails can then drain the wind faster than stripping and inflow replenish it. Compare `CloudTail(stretch=0.)` with [obstruction by neighboring clouds](cloud-growth.md#do-other-clouds-block-the-supply). Obstruction uses cloud counts per full volume and reduces the accessible tail area without shortening the tails.

With `CloudTail(overlap="chord")` the mean free length taken by a tail also shrinks with the open volume. The head keeps its full area. To test [competition for wind material during cooling](cloud-growth.md#how-much-wind-can-cool-at-once), try `supply="reserve"` or `supply="interrupt"`. These options use the actual diffuse mass in each shell and restrict uptake by both head and tail. Neither ensures that pressure balance or the assumed cloud shapes remain valid at high filling.

For an alternative that allows escaping gas to radiate, import `MixingParcel` and use `law=MixingParcel(partial_cooling=True)`. Omit the printout of surviving heads, which this law does not track. Neither model resolves the spatial distribution of emission along a tail. Cloud optics use isolated spheres. Check whether the tail length exceeds the pressure scale height and whether the implied surface motion is subsonic before interpreting a long tail in a region of rapidly falling pressure.

## Which energy is conserved?

Let $E_h$ be the physical diffuse energy including gravity and bulk kinetic energy. Write $H=\sum_i H_i$ for cloud enthalpy, $\beta=(\gamma-1)/\gamma$, and $K_h=M_h u_h^2/2$. With displacement, the diffuse energy column in `s.U` stores $B=E_h-PV_c$. For a cell of volume $V$,

$$
P=\frac{\gamma-1}{V}(B-K_h-M_h\Phi+H), \qquad
V_c=\frac{\beta H}{P}, \qquad
E_h=B+\beta H, \qquad \rho_h=\frac{M_h}{V-V_c}.
$$

Adding the stream energies to $B$ counts each phase's **internal** energy exactly once. The pressure-supporting part sums to $PV/(\gamma-1)$. In the dilute model this sum is $PV(1+\gamma f)/(\gamma-1)$, which gives the pressure error in the opening example. Charge populations still account for ionization energy separately. Reactions use intrinsic densities. Opacity on the wind grid uses the absorbing area per full cell volume.

This pressure formula assumes balance. With independent cloud pressures $P_i$ and volumes $V_i$, multiplying the total internal energy by $(\gamma-1)/V$ would give the volume average $(1-f)P_h+\sum_i P_i V_i/V$. The pressure acting on the cloud surfaces is $P_h$. Using $B$ alone to recover $P_h$ would require division by $V-\gamma V_c$, which vanishes at $f=0.6$. The [finite response](cloud-compression.md#where-does-the-work-go) uses the individual cloud energies and volumes to recover $P_h$ even at this filling.

Consider comoving thermal gas condensing onto a colder stream at a rate $\dot M$. If the diffuse and cold specific enthalpies are $h_h$ and $h_c$, prompt cooling removes $(h_h-h_c)\dot M$. At fixed volume, this gives $\dot P=-(\gamma-1)(h_h-h_c)\dot M/V$. Once $h_h=h_c$, the net cooling vanishes and exchange alone leaves the pressure unchanged. A detached stream can also retain and radiate its own heat.

With no other sources, both donor and receiving skin keep their entropy during pure condensation. Their specific enthalpies scale as $P^\beta$. Capturing mass $G$ therefore gives

$$
\frac{P_2}{P_1}
=\left[1-\frac{\beta (h_{h,1}-h_{c,1})G}{P_1 V}\right]^\gamma.
$$

For example, start at $f_1=h_{c,1}/h_{h,1}=0.001$ and prescribe capture of 99.9% of the diffuse mass. Then $P_2/P_1=(1-0.999^3)^\gamma=6.23\times10^{-5}$ and $f_2\simeq2/3$. The relative pressure errors in the [closed-cell test](../tests/test_displacement.py) are $3.0\times10^{-4}$ after 256 steps and $7.4\times10^{-5}$ after 512. Even with accurate volume accounting, cooling can remove almost all pressure support. Whether a wind can actually capture this much gas depends on the supply and the cooling area.

Conversely, comoving stripping at the donor's actual enthalpy leaves the common pressure unchanged. The midpoint predictor carries the stripped layer's heat into the wind, compresses the surviving layers, and updates the diffuse volume. It uses the entire shell for the spatial distribution of clouds. If peeling exposes a layer close to the wind temperature, reduce `Clouds.step_fraction` to check the abrupt switch in the rates. The occupied-volume step samples that switch at the midpoint.

The energy flux per unit area of the diffuse gas through a face moving at $w$ is $(B/V)(u_h-w)+Pu_h$. Each stream transports its own enthalpy plus mechanical energy. Its pressure force is $-V_i\nabla P$, and the change in its energy from pressure at a fixed radius is $V_i\,\partial_tP$. The gas receives the opposite transfers. The code solves the ordinary Euler flux problem with pressure calculated from $B+H$, then subtracts the displaced enthalpy flux. Clouds use first-order spatial transport. Check `stream_loss` and `gravity_error`, especially at stream crossings.

A pressure change scales an adiabatic stream's enthalpy by $z=(P_2/P_1)^\beta$. In a fixed-mass heat update, let $p=P_2/P_1$ and $Q_i$ be the heat deposited into phase $i$. Integrating $dH_i=dQ_i+\beta H_i\,dP/P$ for constant heating rates gives

$$
H_{i,2}=zH_{i,1}+\gamma\frac{p-z}{p-1}Q_i .
$$

The heat coefficient tends to one at $p=1$. This preserves the adiabat of every unheated phase. If a temperature floor is active, the solver finds the extra heat required at the **final** common pressure and includes it in `s.floor_heat`.

With `implicit=True`, the reaction solver updates all intrinsic densities and cloud radii in every iteration. The pressure is proportional to the sum of the enthalpies of **all** phases, including diffuse gas. Trial temperatures and ion populations determine the thermal part. Internal motions contribute additional pressure and evolve adiabatically. Inverting the equation above gives the heat required to reach the trial state, which the solver balances against the rates of absorption, emission and change in ionization energy. Hydrodynamics and local reactions remain separate steps. Reduce the step targets to check sensitivity during rapid heating or cooling.

## What happens in a merger?

Run the [collision example](cloud-collisions.md) with occupied volumes.

```sh
python examples/cloud_collisions.py --efficiency 0.6 --viscosity 1e25
```

At $10^8$ s the merger products have a one-dimensional rms speed near 11.95 km/s. Physical mergers release $1.91\times10^{42}$ erg. Viscous heating of the wind and cloud streams totals $4.82\times10^{41}$ erg. Try a smaller viscosity to see how these two energy budgets change.

A split or merger redistributes cloud volume among mass and velocity bins. When all the lost kinetic energy escapes, the common pressure stays unchanged. Energy discarded by averaging different velocities in a bin is recorded as `projection_loss`. This numerical loss never supplies heat.

Let `CloudTurbulence(collision=.6)` send 60% of the resolved kinetic energy lost in each physical merger into cloud motions. During either population half step, denote that input by $Q_i$ for each product layer $i$. At fixed shell volume the pressure rises by $(\gamma-1)\sum_i Q_i/V$. The unheated wind and its eddies compress adiabatically. For the [test of colliding streams](../tests/test_displaced_events.py), the amount of compression follows from the cloud encounter count and initial velocities.

The solver stirs each product at the initial pressure before averaging it with other clouds in the bin. It carries $Q_i$ with the material through subsequent bin changes. If the resulting enthalpy of a layer is $H_*$, its final value is $z(H_*-Q_i)+\gamma(p-z)Q_i/(p-1)$, using the heat formula above. The correction preserves the thermal adiabat of the **averaged** layer. Adjusting that layer and freezing the surrounding pressure during the encounter count are approximations. The pressure rise limits the timestep. Check convergence with smaller `Clouds.step_fraction` and more bins.

Encounter rates use cloud counts per **full shell volume**. The geometrical kernel still assumes isolated pairs with no spatial correlations. A crowded wind can violate this assumption even while the volumes sum correctly. Viscosity also dissipates relative motion across cells. Its calibration should account for the energy already dissipated by resolved collisions.

## Include turbulent pressure

To try isotropic [eddies and wakes](cascade.md), import `Cascade` from `rincewind.cascade` and add `turbulence=Cascade(mixing=.2, separate_wakes=True)` to `rh.Medium`. Give `wind.initial` an initial rms speed and size with `eddies=(1.e6, R/5)` in cm/s and cm. Set `stirring=.2` in `StrippedGas` to send a fifth of the relative kinetic energy lost at parcel birth into the diffuse wake.

The wind profile distinguishes thermal `pressure` from `total_pressure`, which includes $(\gamma-1)K/V_h$ from eddies of energy $K$ in the remaining volume $V_h=V-V_c$. Under adiabatic compression each population has $K/M_h\propto\rho_h^{2/3}$ and $L\propto\rho_h^{-1/3}$. The same volume enters advection, both temperature floors and the implicit radiation solve. Check `wind.residuals(s)["turbulent_energy"]` alongside total energy.

Entrained wind gas carries its actual $K/M_h$ into a detached stream. This becomes internal motion if [cloud turbulence](cloud-internal.md) is enabled and heat otherwise. Prompt condensation radiates the donor's eddy enthalpy $\gamma K/M_h$ per gram at the midpoint. The `dropout` budget counts the kinetic energy removed from the wind eddies. Even with full skin heating, both the eddy enthalpy and the partial cooling of escaping parcels are prompt losses. Only the excess thermal enthalpy and dissipated slip energy of captured material can feed cloud stirring or skin heat. The surviving wind eddies expand or contract from the volume left after withdrawal. Spreading them over the remaining wind volume is a mixing assumption.

For radial diffusion, assume the fraction of open face area equals the smaller of the two neighboring diffuse volume fractions. The same energy crosses the face for both shells. In each shell let $I_h=PV_h/(\gamma-1)$, $\eta=(V_{h,1}/V_{h,2})^{\gamma-1}$, and $Q$ be the net energy received. If $Q_K$ enters one eddy population, constant transfer rates give

$$
K_2=\eta K_1+\frac{Q_K}{Q}\,(I_{h,2}-\eta I_{h,1}).
$$

The coefficient of $Q_K$ tends to one as $Q\to0$. This shares the work during transfer and keeps the thermal gas on its own adiabat when only eddy energy crosses a face.

## Check an expanding sphere

Let the wind and clouds expand together with $u=r/(t+t_0)$, uniform pressure and no sources, cooling or exchange. For $a=1+t/t_0$ the intrinsic densities fall as $a^{-3}$ and the pressure as $a^{-3\gamma}$. The filling fraction should stay constant. This is a [test of the coupled solver](../tests/test_displacement.py).

The dilute model predicts a different result even with exact integration. Its gas pressure obeys $[1+(\gamma-1)f]\,d\ln P=-3\gamma\,d\ln a$, since the expanding clouds also give reversible work to diffuse gas occupying the full volume. Setting $y=a^3(P/P_0)^{1/\gamma}$ gives $f=f_0/y$ and

$$
y+b\ln y=1+3b\ln a, \qquad b=(\gamma-1)f_0.
$$

For $f_0=0.20$ and $a=1.18$, the dilute pressure exceeds the common adiabatic pressure by $y^\gamma-1=9.96\%$. The stress below vanishes in this analytic flow, so the test isolates the pressure and volume terms.

## Why require viscosity?

Write $\alpha_i=V_i/V$ and $a_i^2=\gamma P\alpha_i/\rho_i$, including the diffuse phase. Linearize a uniform, adiabatic flow without exchange. At equal speeds the pressure wave travels at $c=(\sum_i a_i^2)^{1/2}$ relative to the flow. At unequal speeds its inviscid phase speeds $\lambda$ satisfy

$$
1=\sum_i\frac{a_i^2}{(\lambda-u_i)^2}.
$$

For two phases, two roots become complex when
$0<|u_1-u_2|<(a_1^{2/3}+a_2^{2/3})^{3/2}$.
Growth then increases without bound with wavenumber. Finite cells can hide this instability.

Here a radial stress smooths the *mean velocities* of each phase. With tube area $A$ the strain is $D_i=\sqrt{A}\,\partial_r(u_i/\sqrt{A})$. It vanishes for uniform motion in a cylinder and for $u_i\propto r$ in a sphere. The stress is $\nu (M_i/V)D_i$. The backward Euler step has insulated ends, includes the geometric impulse from this stress, and returns dissipated kinetic energy as heat. `viscous_heat` starts with the diffuse phase, followed by one value per cloud stream.

For disturbances proportional to $\exp[ik(r-\lambda t)]$, the local uniform-flow equation becomes

$$
1=\sum_i\frac{a_i^2}{(\lambda-u_i)(\lambda-u_i+i\nu k)}.
$$

`wind.pressure_modes` gives local complex phase speeds for $k=2\pi/\text{wavelength}$. Positive $k\,\mathrm{Im}\,\lambda$ means growth. **With common pressure and no heat transport**, the local growth rate is bounded by $c^2/(4\nu)$, independently of $k$. To see the bound, write the linear velocity and mass perturbations in variables where the pressure coupling is the projection $aa^\mathsf{T}/c^2$. With $x_i=(\alpha_i/a_i)\,\delta M_i/M_i$ and $y_i=(\alpha_i/a_i)\,\delta u_i/c$, the quadratic norm $Y=\|x\|^2+\|y\|^2$ obeys

$$
\frac12\dot Y\le |k|c\|x\|\|y\|-\nu k^2\|y\|^2
\le\frac{c^2}{4\nu}Y .
$$

This is a linear bound about uniform states. Some wavelengths can still grow. The mode calculation omits gravity, cooling, radiation, sources and drag. Compare $\nu/c$ with the cell width and check growth over a range of resolved wavelengths. First-order stream transport can substantially damp even waves spanning dozens of cells. A single coarse wind calculation cannot validate an assumed cloud stress.

The equations are related to [compressible two-fluid models with one pressure](https://www.sciencedirect.com/science/article/pii/S1007570411002553). [Buist and collaborators](https://ir.cwi.nl/pub/33617/33617.pdf) discuss diffusion, energy and instability in stratified incompressible flows. Neither reference calibrates $\nu$ for galactic winds.

Instantaneous pressure equilibrium, isolated spherical cloud optics and the prescribed interaction laws still require independent checks, especially at large filling or long sound-crossing times. Use `rh.cloud_checks(wind, s, previous=start)` to compare the required pressure-driven surface speed with the cloud sound speed. Achieving volume and energy balance does not establish the accuracy of these other assumptions.

## Why must the eddies respond gradually?

With positive turbulent diffusivity $D$, the diagnostic includes one more mode for the wind entropy perturbation $b=\delta\ln(h_h/P^\beta)$. Here $h_h$ includes eddies. Define $q=\delta P/(\gamma P)=\sum_i\alpha_i\delta M_i/M_i+\alpha_h b$ and $X=b/\gamma+\beta q$. The uniform, unsaturated diffusion law gives

$$
(\lambda-u_h)b=-ikD X.
$$

In variables $(\delta M_i,\delta u_i,X)$ the diffusion coefficient for $X$ is $(1/\gamma+\beta\alpha_h)D>0$. Every first-derivative coupling between different variables involves $X$ or a velocity. Their damping is proportional to $k^2$, so the same quadratic-norm argument gives a finite bound on growth, with a different constant. This analysis freezes the local coefficients and omits eddy decay, flux caps and shock guards.

Extending [flux memory](flux-memory.md) to these volumes about a state of zero heat flux would give

$$
(\lambda-u_h)\left(\lambda-u_h+\frac{i}{k\tau}\right)b=\sigma^2 X
$$

with relaxation time $\tau$ and radial rms speed $\sigma$. Divide the expression for $q$ by $q$ and substitute for the mass and entropy perturbations to get

$$
1=\sum_i\frac{a_i^2}{(\lambda-u_i)(\lambda-u_i+i\nu k)}
+\frac{\beta\alpha_h\sigma^2}{(\lambda-u_h)(\lambda-u_h+i/(k\tau))-\sigma^2/\gamma}.
$$

A heat wave can travel with a cloud stream. For one stream at $u_c-u_h=s=\sigma\sqrt{1-\beta(1-\alpha_h)}$, the last term approaches one when $\lambda$ approaches $u_c$ at large $k$. Expanding there gives $(\lambda-u_c)^2\simeq\beta\alpha_h\sigma^2 a_c^2/(2s\,i\nu k)$. One root grows at a rate proportional to $\sqrt{k}$ despite the velocity viscosity.

For example, use units with diffuse sound speed 1, density contrast 10, $\alpha_h=0.8$, $\sigma=0.5$, $\tau=0.4$, $\nu=0.02$ and slip $s=0.47958\ldots$. The largest linear growth rates at $k=10^4,10^5,10^6$ are $16.2,60.1,199.7$ with unmodified flux memory. With ordinary diffusion at $D=\sigma^2\tau=0.1$, the fastest pressure mode decays at rate $0.652$ at all three wavenumbers. With a [delayed response to the changing wind volume](porosity.md) of one flux response time, the decay rates are $0.999,1.000,1.000$. The solver requires this additional closure whenever `flux_memory=True` is combined with displacement.
