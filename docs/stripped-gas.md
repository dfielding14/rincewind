# What happens to material stripped from a cloud?

Stripped gas can keep moving near the speed of its parent, absorb ionizing light, lose grains and cool. The hot wind may already be moving much faster. If we put all stripped material into the diffuse phase immediately, it shares the velocity and composition of that fast wind in the next step.

`StrippedGas` is an experimental alternative in the [coupled wind solver](radhydro.md). Follow an extra stream for each population of clouds. Each stream has its own velocity, mass, wind tracer, number of objects and enthalpy. All its layers carry ions and optional grains. The stream feels gravity and pressure, intercepts stellar and cooling photons and can feed material back to the parent or wind. The flow tube may expand or contract.

## Try one pair

Start with ionized hydrogen and a few neutral clouds. The second class has no external source. It fills as the first class loses material.

~~~python
import numpy as np
from rincewind import radhydro as rh
from rincewind.clouds import Clouds, Sizes

R = 3.e18                                    # cm
size = Sizes((1.e30, 3.e29), (1., 0.))        # g per object, injection weights
clouds = Clouds(0., 0., size, 8.e10, f_mix=.6, f_cool=.45, c_drag=1.)
gas = rh.Medium(clouds=clouds, implicit=True, cloud_floor=200.,
                internal=rh.CloudTurbulence(drag=.05),
                stripped=rh.StrippedGas(support=.25, dispersal=.03,
                                        capture=.85, breakup=2.))
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(),
               photons=1.e41, medium=gas)
seed = rh.CloudSeed([[1.e-25], [0.]], velocity=5.e6, temperature=1.e3)
start = wind.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=seed)
end = wind.advance(start, 1.e9)
print("Mass in each phase [g]", wind.phases(end)["mass"].sum(0))
print("Mass stripped [g]", wind.transfers(end)["parcel_stripped"])
~~~

## What moves between the streams?

For two cloud populations the order is `[parent 1, parent 2, stripped 1, stripped 2]`. Give only the parents nonzero injection weights. A seed may fill either stream. The last two launch masses set the initial mass per detached object. Choose them explicitly. Those masses set the projected area, drag time and column density of newly stripped gas.

Let $M$, $N$, $R$ and $\chi=\rho_c/\rho_h$ be the parent's mass in a shell, count, radius per object and density contrast. We infer $\chi=h_h/h_c$ at common pressure, including random motions in both specific enthalpies $h$. For a denser parent, the rates feeding the detached stream are

\[
 C=f_{\rm mix}\sqrt{\chi}\,Q,\qquad H=f_{\rm cool}Q,\qquad
 Q=4\pi NR^2\rho_h v_{\rm turb}.
\]

Here $C$ comes from the parent and $H$ from diffuse gas. `f_turb` times the slip speed sets $v_{\rm turb}$. A [wake](cascade.md) can also contribute. These area factors have a different meaning from those in the instantaneous [Fielding & Bryan law](https://doi.org/10.3847/1538-4357/ac2f41). In particular, raising `f_cool` supplies more diffuse mass **and heat**. It need not increase the surviving cold mass.

New gas enters at $(C u_c + H u_h)/(C+H)$. The power lost from bulk motion at birth is $C H (u_h-u_c)^2/[2(C+H)]$. `support` puts part of this power into the turbulent enthalpy of the new objects. `stirring` goes to diffuse turbulence at the parent radius. The rest heats the gas. If the wind has two eddy populations, stirring feeds the wake. Preexisting turbulent enthalpy carried out of the wind becomes internal support if available, otherwise heat. Thermalization upon joining a stream with another velocity conserves total energy.

## Will the gas come back?

Use subscript $s$ for stripped gas. The proposed return law tolerates some excess enthalpy and velocity offset. Define $e = [h_s + (u_s-u_c)^2/2]/h_c$. Take $a=1$ for $e\le 1$, falling linearly to zero at `contrast`. In a cell without parents, $a=0$. Material can

- return to its parent class at `recovery` times $a\min(M,M_s)c_c/R$, where $c_c^2=(\gamma-1)h_c$.
- disperse into the wind at `dispersal` times $(1-a)M_s |u_s-u_h|/(R_s\sqrt{\chi_s})$.

Thus cooling alone cannot guarantee return. Co-moving gas with no parent can remain detached indefinitely. Gas can interact again wherever both streams occupy the same radial cell. Actual overlap in angle and parent identity are unresolved.

## Optional direct capture and breakup

`capture` uses a fraction $p$ of the usual ram force $F$ to accrete gas directly onto either stream. Set $p$ to `capture` times $t_{\rm mix}/(t_{\rm cool}+t_{\rm mix})$, using the local cooling rate at the mixed temperature. The added mass rate is $G=p|F|/|u_h-u_c|$. The residual drag $(1-p)F$ plus the force $G(u_h-u_c)$ equals $F$. This avoids using the same ram impulse twice. Captured gas radiates its excess enthalpy and slip energy through the existing interface prescription. With `capture=0` all mass supplied from the wind goes through the evolving stripped stream.

`breakup` adds that many parents per initial parent mass peeled away. The number of detached objects born per second is $(C+H)/m_s$. Recovery and dispersal remove whole objects in the mean. When a parent's mass per object reaches `Clouds.destroy_fraction` times its launch mass, its last piece joins the detached stream. This avoids suddenly thermalizing its full slip against the diffuse gas. The breakup rule is phenomenological. For explicit collision and coagulation between sizes, use the [population model](population.md) separately.

## What to check

- `wind.phases` puts diffuse gas first, then the layers of each stream in order. Use the temperature and density separately. Detached gas may be cold, warm or hot. Counting all cloud-stream mass as cold can be very misleading.
- `wind.transfers` gives cumulative `parcel_stripped`, `parcel_entrained`, `parcel_returned` and `parcel_dispersed` in grams per pair. `parcel_terminal` is already included in `parcel_stripped`. `parcel_born` and `parcel_removed` count detached objects. `parcel_splits` and `parcel_extinct` count parents.
- `growth` includes diffuse entrainment and direct capture. `shedding` includes dispersal. `dissolved` counts cloud remnants delivered directly to diffuse gas. Exclude stripping and return from the net mass change of **all** streams. Transfers between streams can count the same gas many times.
- Inspect `end.medium.peak_filling`. In the dilute approximation the diffuse gas occupies the full cell volume. Its pressure can be wrong by order $\gamma$ times the cloud volume fraction even when the energy ledger closes. Require a filling fraction small compared with the accuracy you need or test the experimental [volume displacement model](displacement.md).
- The model uses whole-cloud exchange, fixed classes and spherical parcels. It replaces the default mass exchange in `rh.Medium`. Two conservative stages give second-order accuracy for smooth isolated transfer. Splitting from drag and chemistry and the discrete destruction threshold can reduce the order. Halve the time step, double the number of radial cells and vary the birth masses and destruction threshold before drawing conclusions.

The constants in the example are experimental. In particular, they have no universal calibration for starbursts, evolving shocks or arbitrary cooling curves.
