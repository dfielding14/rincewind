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

## Can two pieces of the same cloud have different fates?

Weakly mixed gas might cool and fall back into the parent while a more strongly heated piece escapes. Try dividing the two donor rates among independently evolving streams. Start with the imports and radius in the first example.

~~~python
ratio = rh.MixingRatios(cold=(.5, .5), hot=(.05, .95))
size = Sizes((1.e30, 3.e29, 3.e29), (1., 0., 0.))
clouds = Clouds(0., 0., size, 8.e10, f_mix=.6, f_cool=.45)
gas = rh.Medium(clouds=clouds, implicit=True, stripped=rh.StrippedGas(ratios=ratio))
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=gas)
seed = rh.CloudSeed([[1.e-25], [0.], [0.]], velocity=5.e6, temperature=1.e3)
start = wind.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=seed)
print(wind.transfers(wind.advance(start, 1.e9))["parcel_entrained"])
~~~

The second mixture receives 19 times as much hot gas per gram stripped as the first. Their masses, enthalpies, ions, grains and velocities evolve independently after birth. With two parents use the order `[parent 1, parent 2, mixture A1, mixture A2, mixture B1, mixture B2]`. The `parcel_*` budgets follow this same order starting at A1. Diffuse capture by ram drag is accounted separately. Extra streams cost more chemistry and radiation solves. Start with two mixtures.

Let $C_i$ and $H_i$ be the donor mass rates in mixture $i$, $u_i$ its birth velocity and $\bar u$ the mean velocity of all newly mixed gas. The kinetic energy budget requires

$$
\frac{CH}{2(C+H)}(u_h-u_c)^2 =
\sum_i \frac{C_i H_i}{2(C_i+H_i)}(u_h-u_c)^2 +
\frac12\sum_i (C_i+H_i)(u_i-\bar u)^2 .
$$

Only the first sum can heat or stir the gas at birth. The second remains in relative motion between the streams. When two streams return at different speeds, include the kinetic energy they lose in joining the parent. This matters even when their impulses cancel.

For more groups, `rh.MixingRatios.lognormal(sigma=1.3, groups=4)` samples a continuous hot-to-stripped mass ratio $(H/C)\exp(\sigma z-\sigma^2/2)$. Per gram of stripped material, $z$ is standard normal. Between two cuts the fractions drawn from the donors are $\Delta\Phi(z)$ and $\Delta\Phi(z-\sigma)$ respectively, where $\Phi$ is the normal cumulative distribution. The cuts are quantiles of a normal centered halfway between 0 and $\sigma$. This gives exact donor mass fractions at any group count. Vary the width and double the group count to test sensitivity. Neither the distribution nor its width has been established for actual interfaces.

## How fast can the mixtures form?

The default rates above can demand more momentum transfer than either donor can support. To test this, keep both mixtures from the last example. Supply both phases with random motions and enable `SurfaceFeed`.

~~~python
from rincewind.cascade import Cascade

exchange = rh.StrippedGas(ratios=ratio, stirring=.2, support=.2,
                         surface=rh.SurfaceFeed(correlation=.15, annuli=5))
gas = rh.Medium(clouds=clouds, stripped=exchange, implicit=True,
                turbulence=Cascade(.1, R/10), internal=rh.CloudTurbulence(3.e5))
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=gas,
               photons=1.e41, self_light=True)
start = wind.initial(.1, 1.e6, 5.e7, ions=[0., 1.], eddies=(3.e6, R/10), clouds=seed)
rates = rh.stripped_rates(wind, start)
for name in ("entrained", "direct", "stripped", "slip_energy", "drift_energy"):
    print(name, rates[name].sum(1))
print(wind.transfers(wind.advance(start, 1.e9))["parcel_returned"])
~~~

`stripped_rates` gives rates per stream and shell, before donor and timestep limits. `direct` is the part of `entrained` coming through the supersonic head (g/s). `slip_energy` and `drift_energy` are the two sums above (erg/s). The tangential part of `slip_energy`, `shear_energy`, can stir either phase. Normal braking heats the mixture. Set `surface=None` to recover the original rates or `annuli=1` to treat the whole cloud as sheltered. Try 5, 9 and 17 annuli to test angular resolution. Set `capture=0` and use `c_drag` between 0 and 2.

### Momentum shared inside a moving mixture

Write $f=H/(C+H)$, $f_i=H_i/(C_i+H_i)$ and $w=|u_h-u_c|$. The new gas in stream $i$ moves at $u_c+f_i(u_h-u_c)$. Measure the variance of $f_i$ with weights $(C_i+H_i)/(C+H)$. The fraction of wind momentum transferred to peeled cloud material at birth, in the parent frame, is
$$
\psi=\sum_i\frac{H_i}{H}(1-f_i)=1-f-\frac{\mathrm{Var}(f_i)}{f}.
$$
Heat and stirring together can receive $H\psi w^2/2$. More variation in composition lets the wind keep more of its kinetic energy in moving streams. One consequence is **faster admission with less heating per gram** when shear limits the supply. A cold stream that keeps nearly all its original material can move much slower than the wind-rich one.

### Surface forces

Take a [spherical cloud head](windward-cloud.md) of radius $R$, with a subsonic and sheltered part drawing unshocked wind from the sides. On its directly exposed supersonic cap let $\mu$ be the direction cosine. For offered wind flux $j$ per unit area per second, the shared momentum per unit area per second is $F=\psi jw$. Two contributors can support this transfer.

* An oblique shock can supply normal pressure up to $D=2\rho_h [w^2\mu^2-c_s^2]_+/(\gamma+1)$. For all sheltered patches put $\mu=D=0$.
* Eddies can supply stress up to $\tau=$ `correlation` $\times\min(\rho_h\sigma_h^2,\rho_c\sigma_c^2)$. Here $\sigma$ is a one-dimensional dispersion. For a directional wake use only the variance present along every direction and the greatest compressive wave speed. This is a conservative approximation to the shock.


Require the stress to cover all tangential momentum and any normal momentum that pressure cannot carry,
$$
F^2(1-\mu^2)+[F\mu-D]_+^2\le\tau^2.
$$
The largest allowed $F$ is $\tau/\sqrt{1-\mu^2}$ if pressure suffices for its normal component. Otherwise it is $D\mu+\sqrt{\tau^2-D^2(1-\mu^2)}$. Limit the resident supply by $\rho_c \sigma_c$ and the sheltered wind supply by $\rho_h\sigma_h$. On the direct cap, reserve $c_{\rm drag}/2$ of the incident wind flux $\rho_h w \mu$ for drag. Thus capture through the head and drag together cannot exceed the incident momentum flux through the projected disk. Transfer of momentum within a new mixture gives **no additional impulse** to the wind or cloud left behind.

At each angle reduce both offered mass rates by the same factor. Integrate over the true surface and assign the fraction $1-\mu^2$ of the local loss of bulk kinetic energy to shear. The ratio $C_i/H_i$ is independent of angle, so combining angles within one mixture dissipates no further bulk energy.

These are assumed transport capacities. A resolved stress depends on the actual correlation of normal and tangential velocities. An undisturbed isotropic gas has zero mean shear. This model assumes the interface can develop shear up to the prescribed bound. Cooling, radiation and grain processing occur **after** the new gas enters its streams. Gas arriving at different times but with the same mixture label in a shell shares one velocity and chemical state. This pooling can itself produce heat. Compare several daughter masses and mixture widths. With no turbulent support one or both donors may stop contributing.

[Surface calculation](../rincewind/radhydro/surface_feed.py) · [Tests including a dusty flared wind and restart](../tests/test_surface_feed.py)

### An upper limit independent of the mixtures

At fixed stress the shared momentum never exceeds $\tau/\sqrt{1-\mu^2}$ per unit area. Thus for supersonic slip, with rim $\mu_0=c_s/w$ and total cloud area $A$, the total kinetic power released is bounded by
$$
\dot E_{\rm slip}\ \le\ \frac{A\tau w}{2}\,
\frac{1+\mu_0+\arccos\mu_0}{2}.
$$
The angle factor is at most $1/2+\pi/4\simeq1.285$. Even arbitrarily strong normal pressure can raise the bound for a fully sheltered sphere by at most 29%. For the **shear power** the factor is at most one, since each patch contributes another $1-\mu^2$. The same shear bound holds for other shapes of equal area. These limits hold for fixed turbulent stress and exclude all power transported as enthalpy. They do not bound the total cooling light.

### Can the new streams sustain the eddies?

Let $K>0$ be the eddy energy in a wind volume $V_h$, $\epsilon$ the
stirring fraction and $c$ the stress correlation. A stress available
in all directions is at most $2cK/(3V_h)$. For spherical parents of
total area $A_j$ in class $j$, a point flowing with the wind crosses
their projected disks at a mean rate $\dot{\mathcal C}=\sum_j A_j
w_j/(4 V_h)$. The shear limit above now gives
$$
\left.\frac{d\ln K}{dt}\right|_{\rm shear}
\le\frac{4\epsilon c}{3}\dot{\mathcal C}.
$$
At the values in our example it would take at least **25 cloud
encounters** to amplify the eddy energy by a factor $e$ through this
source. Count encounters using the *relative* speed. With no turbulent
support, this shear term cannot start the eddies by itself. Ram drag,
compression and stellar stirring are separate sources.

To test the bound, multiply the summed shear power from the example by
the stirring fraction. Compare it with the energy lost to decay. With
[cascade delay](cascade-delay.md), use the last stage of the cascade
for that loss. The integral length alone does not determine the rate.

### Choosing the mixtures by their velocities

Many grains, ions and radiation groups make each new layer expensive. If the quantity
of interest is kinetic energy, choose layers that preserve the first few moments of
the speed at birth. Set the expected hot fraction by **mass**, $f=H/(C+H)$.

```python
fine = rh.MixingRatios.lognormal(sigma=1.5, groups=512, stretch=2.5)
ratio = fine.compress(3, hot_fraction=.013)
exchange = rh.StrippedGas(ratios=ratio, stirring=.2, support=.2,
                         surface=rh.SurfaceFeed())
```

This is [Gaussian quadrature](https://dlmf.nist.gov/3.5#v) in the mixture speed
measured relative to the cloud, in units of the signed slip. This speed is
$x=f_i$, with mass weight $p_i=(C_i+H_i)/(C+H)$. The new weights and speeds
match mass-weighted moments through order $2n-1$ for $n$ layers. Two or more
therefore preserve $\psi$ and the spread in velocity at the specified $f$.

The error when the donor ratio changes has a useful sign. Multiply $H/C$ by $s>0$.
Each speed changes to $sx/[1+(s-1)x]$ and each unnormalized weight gains a factor
$1+(s-1)x$. Hence the new shared momentum factor is

$$
\psi(s)=\frac{1}{f}\sum_i p_i\,g(x_i),
\qquad g(x)=\frac{x(1-x)}{1+(s-1)x}.
$$

Even derivatives of $g$ of order $2n$ are
$-(2n)!\,s(s-1)^{2n-2}/[1+(s-1)x]^{2n+1}$.
The quadrature error (fine minus reduced) thus has nonpositive sign.
Compression **overestimates the prompt loss of bulk kinetic energy per unit
wind mass** and underestimates energy retained in differences between streams.
This bound holds for fixed offered donor fractions and velocities.

For the example above at $H/C=0.003,\,0.04,\,0.30$, three layers retain
99.6%, 99.6% and 83.5% of the kinetic energy in differences between streams
in the 512-layer distribution. Six retain 100%, 100% and 98.8% to the
precision shown. Inspect the fastest and slowest mixtures separately.
A weak line can come almost entirely from one of them, and its strength
has no such bound. If you know the line yields, try
[choosing the mixture speeds for their light](mixture-spectra.md).

### What if the donor ratio changes a lot?

Give `compress` several target hot fractions. The same $n$ streams
then match the velocity variance **and** third moment at up to $n-1$
fractions. For example,

```python
ratio = fine.compress(6, hot_fraction=(.013, .20975, .4065, .60325, .8))
```

Why trade the higher moments at a single speed for this? As the density
contrast and supply change, the mixture speeds change nonlinearly. Even
on a single surface the hot end of the distribution can accelerate
differently from the cloud end. For the `fine` distribution above, six
streams chosen at $f=.013$ preserve only 37% of the velocity variance
in the worst case over $10^{-3}\le H/C\le30$. With these five targets
they retain about 96% or more (400 test points uniform in log ratio).

The construction is a [Gaussian rule for rational functions](https://arxiv.org/abs/math/9307223).
Use the first fraction for $x,p_i$ and form $Q(x)$ from the product of
$1+(s_j-1)x$ for the remaining targets. Project multiplication by $x$
on polynomials of degree less than $n$ divided by $Q$. This integrates
$P(x)/Q(x)^2$ exactly for polynomials $P$ through degree $2n-1$.
At each new ratio the mass-weighted third speed moment contains
$x^3/[1+(s_j-1)x]^2$. The two powers in the denominator explain
why the variance and third moment are both preserved.

The kinetic bound above still holds at every other ratio. For $s\ne1$
divide $Q^2g$ by its linear denominator. The polynomial part integrates
exactly. The remainder has the sign of
$Q(z)^2 z(1-z)\le0$, with $z=-1/(s-1)$ outside the speed interval.
A Gaussian rule underestimates the integral of the positive reciprocal
of a linear denominator. Multiplying that error by the nonpositive
remainder gives the same bound as before.

## Does freshly mixed gas cool into a stream of its own?

At a fixed birth speed, newly heated gas can share a radial cell with
material stripped a cooling time ago. When both go into the same stream,
a single temperature and set of charge populations determine the radiation
loss. Separate the ages if you need to see how long a line stays bright.
This example uses one parent, one birth speed and three age classes.

~~~python
year = 3.15576e7
rule = rh.StrippedGas(residence=(10*year, 10*year))
size = Sizes((1.e30,) + (3.e29,)*3, (1., 0., 0., 0.))
clouds = Clouds(0., 0., size, 8.e10, f_mix=.6, f_cool=.45)
gas = rh.Medium(clouds=clouds, implicit=True, stripped=rule)
wind = rh.Wind(np.linspace(0., 2*R, 7), R, rh.hydrogen(), medium=gas)
seed = rh.CloudSeed([[1.e-25], [0.], [0.], [0.]], velocity=5.e6, temperature=1.e3)
start = wind.initial(.1, 1.e6, 2.e7, ions=[0., 1.], clouds=seed)
end = wind.advance(start, 30*year)
print("Mass in each stream [g]", end.medium.cold[:, :, 0].sum(axis=1))
print("Advancing to the next age [g/s]", rh.stripped_rates(wind, end)["aging"].sum(axis=1))
~~~

The array order is all parents first, then all mixtures at age zero, then
the same mixtures in each later stage. Within each mixture, parent index
varies fastest. Use zero launch weight for each detached stream.
For $p$ parents, $q$ mixtures and $k$ entries in `residence` there are
$p[1+q(k+1)]$ classes in total. By default, material of every age
joins the same stream of each composition.

The approximation here is advection along a new coordinate, time since
stripping. Bin $i$ of width $\tau_i$ passes mass to the next bin at rate
$M_i/\tau_i$. This gives each parcel an exponential residence time of
mean $\tau_i$, so ages overlap. No material leaves the oldest bin due to
its age. It can still disperse or rejoin its parent. To sharpen the
transition at a fixed total age $a$, use $k$ bins of width $a/k$.
With constant rates the rms spread of the time to reach the last bin
is $a/\sqrt{k}$.

Each transfer carries the same fraction of mass, momentum, energy,
grain inventories, charges and number of objects. When gas from two
ages meets, the energy in their relative motion becomes heat. In a cell
with a common pressure, a merger can contract the diffuse volume even at
fixed wind mass. Each increment of new heat receives only the compression
from the time it is deposited. With independent stream pressures, the
volumes simply add and the heat raises the pressure of the receiving gas.
[Tests](../tests/test_mixture_ages.py) use two opposing velocities, an
impulse of known age and a restart with both ages populated.
Splitting and recombining classes can also change the area exposed to
photons and drag. Compare total losses and covering fractions together.
Use the per-class birth, return and dispersal ledgers for exchanges with
the two donors. The internal transfer from one age to the next cancels
only **after** summing those classes.

### Keep successive generations apart

While most detached gas is already cool, a very small supply of fresh
gas can dominate the light in a line. Mixing new and old gas as they
advance in age can erase that signal. To test this, change the rule in
the preceding example and omit the print of the continuous `aging` rate.

~~~python
rule = rh.StrippedGas(cohorts=rh.BirthIntervals(count=2, width=10*year))
~~~

Now the entire group moves at once. At 25 years the three groups
contain gas stripped during years 20–25, 10–20 and 0–10. At 30 years
the youngest group is empty, the middle holds years 20–30 and the
oldest holds years 0–20. Only the oldest two groups merge. The solver
closes an interval after accepting a step, even when you stop and
save at the boundary.

With `count` $=k$ and `width` $=\Delta t$ there are again $k+1$
age groups per mixture. Repeat each mixture's birth mass in every
age group to keep the threshold for remnant removal the same.
Boundaries are at `origin` $+j\Delta t$
for integer $j$. Pass times in seconds. Changing `origin` shifts
every boundary, including in a run started at nonzero time.
`residence` and `cohorts` are mutually exclusive. The cumulative
transfers and viscous losses record the age group in which each
exchange occurred. These counters stay in place when material moves.

At fixed volume the merger preserves the total random kinetic energy
and heats the gas. At fixed pressure that heat expands the merged
gas. Its random motions do adiabatic work as it expands. Include
[displacement](displacement.md) to also compute the change in
ambient pressure. The continuous residence model transfers the
random energy directly and does not include this sudden expansion.

Halve the width and double the count to improve age resolution. Then
double the count alone to follow older gas. Shift the origin by half
an interval to check for artificial pulses in the light. Gas born
during one interval still shares one state per layer in each cell.
After $(k-1)\Delta t$ to $k\Delta t$ it joins the pool of old gas.
To keep gas younger than $a$ out of this pool at every time,
choose $(k-1)\Delta t\ge a$. In particular, one interval emptied
into a single old group can cause a large jump in the spectrum.
The [tests](../tests/test_birth_intervals.py) check energy, pressure
work and the restart at a boundary.

If the oldest groups have very different temperatures, combining them
can erase cool material. Try [choosing a merger by its entropy
production](cohort-mergers.md). This experimental option for dilute
gas keeps the same number of groups. Their ordering gives the relative
ages of the gas, but older groups no longer span equal times.

## Does each speed represent the same gas everywhere?

The wind-to-cloud supply ratio can change greatly along the wind. For a
lognormal distribution, try [grouping new mixtures by their birth
enthalpy](birth-enthalpy.md). This option changes how much each stream
receives while preserving the histories of previously stripped gas.

## Will the gas come back?

Use subscript $s$ for stripped gas. The proposed return law tolerates some excess enthalpy and velocity offset. Define $e = [h_s + (u_s-u_c)^2/2]/h_c$. Take $a=1$ for $e\le 1$, falling linearly to zero at `contrast`. In a cell without parents, $a=0$. Material can

- return to its parent class at `recovery` times $a\min(M,M_s)c_c/R$, where $c_c^2=(\gamma-1)h_c$.
- disperse into the wind at `dispersal` times $(1-a)M_s |u_s-u_h|/(R_s\sqrt{\chi_s})$.

Thus cooling alone cannot guarantee return. Co-moving gas with no parent can remain detached indefinitely. Gas can interact again wherever both streams occupy the same radial cell. Actual overlap in angle and parent identity are unresolved.

With several mixtures use the sum of their masses for $M_s$ in the return rate. Apportion $\min(M,M_s)$ by the individual mass fractions, then apply each mixture's own $a$. This bounds total return per crossing independently of the number of mixtures. All gas of the same class in a radial cell shares one velocity and one thermal history per layer. Increasing the number of ratios still leaves the distribution of stripping times unresolved.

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
