[Choose a model](models.md) · [Exchange laws](cloud-laws.md) · [Radiating clouds](radiating-clouds.md)

# Does fast cold gas come from the cloud or from the wind?

Accelerating a dense cloud by pressure takes time. Diffuse gas that joins the cold phase brings its own momentum. A small amount of surviving cloud material can therefore accompany much faster gas. The optional `CloudTail` law asks how much material remains in the cloud, how much surface the tail presents to the wind and how long a heated blend takes to cool.

~~~python
from rincewind.bubble import bubble
from rincewind.cloud_laws import CloudTail
from rincewind.clouds import Clouds

model = Clouds(.001, .3, 1.e-5, .02, f_cool=1., f_mix=1.,
               law=CloudTail())
run = bubble(sonic=.1, energy=50., speed=5., n=64,
             end=.5, frames=10, clouds=model)
cold = run["cold_U"][-1, :, 0].sum()
original = run["cloud_retained_mass"][-1].sum()
print("Launched material that stayed in clouds", original)
print("Material acquired from the surrounding gas", cold - original)
~~~

At this resolution the wind receives $5.0\times10^{-4}$ mass units in clouds. At $t=0.5$, about $4.60\times10^{-4}$ of that supply has stayed in clouds and an additional $1.86\times10^{-4}$ has joined them.

Give each seed and each newly injected cloud a label equal to its mass. Losses remove that label in proportion to the current labeled mass fraction $Z=M_o/M$. Gas that returns after stripping has lost the label. The ordinary wind tracer is independent of this bookkeeping. It tracks injection by the stars. Ambient halo gas and recycled cloud gas can also condense. The cold mass includes everything in the cloud streams, regardless of its instantaneous temperature.

## A head and a tail

For $N$ clouds with density $\rho_c$ and total mass $M$, use the equal-volume radius $R=(3M/4\pi N\rho_c)^{1/3}$ and head radius $R_h=R\,Z^{1/3}$. Let $w=v_h-v_c$ be the signed slip. A parcel with roughly the same momentum deficit **per gram of original material** as the mean but with $Z=1$ would lag the mean by $(1/Z-1)|w|$. Use that speed, bounded by the slip, to lengthen the tail. `stretch=0.` turns off the extra area.

The transported [surface inventory](cloud-area.md) $B$ specifies $L/(2R)=B/(N m^{2/3})-1$ where $m=M/N$. This dimensionless length has source `stretch` $\times\min(1,1/Z-1)|w|/(2R)$ and damps at $(G/3+D)/M$ for gross growth and loss rates $G,D$. Compression also changes the physical length $L$. Hot gas condenses over area

$$ S=4\pi N R_h^2 + 2\pi N R_h L.$$

The law uses $A=\pi N R_h^2$ for the pressure force and $4A$ for stripping. `wind.phases(state)["interface_area"]` in the radiating solver gives $S$. In a moving-grid archive the array `cloud_surface` is the raw inventory $B$. In populated cells take `shape = model.law.active_shape(Z, B / sphere_measure(C))`, then multiply the spherical area by `model.law.mixing_area(Z, shape)` to get $S$. The [capsule option](#how-much-of-a-stretched-tail-can-the-cloud-fill) limits the active length. The projected area used for radiation is still $\pi N R^2$. These effective cross sections need not describe one physical surface.

## What sets the rates?

Take $\chi=\rho_c/\rho_h$. The turbulent speed $v$ at the cloud scale includes `f_turb` times the mean slip and optional [wake motions](feedback.md). Compare the turnover time $R_h/v$ to the time $\tau$ for a blend to cool at constant pressure. The Damköhler number is $\mathrm{Da}=R_h/(v\tau)$. The proposal is

\[
\begin{aligned}
G &= f_{\rm cool}\,\rho_h S \,\min\left[c_h,\,v\min(\sqrt{\mathrm{Da}},\mathrm{Da}^{1/4})\right],\\
D &= f_{\rm mix}\,\rho_h (4A)\sqrt{\chi}\,v\,\frac{\tau}{\tau+t_D},\qquad
t_D=\frac{\chi R_h}{\max(|w|,v)},\\
F &= C_{\rm drag}\,A\,(P_{\rm stag}-P_h)\,{\rm sign}(w).
\end{aligned}
\]

Here $c_h$ is the thermal sound speed of the diffuse gas. For supersonic slip the stagnation pressure $P_{\rm stag}$ includes a normal shock followed by isentropic deceleration. A cosine-squared distribution of excess pressure over a hemisphere gives `c_drag=.5`. $t_D$ estimates the time to sweep up an incident column comparable to the head. Part of the sheared gas cools before it escapes. Only the escaping part contributes to $D$.

The powers of the cooling time draw on [Fielding et al.](https://arxiv.org/abs/2003.08390) and [Tan et al.](https://arxiv.org/abs/2008.12302). [Nikolis & Gronke](https://arxiv.org/abs/2404.19380) also used a growing tail in a galactic wind. The area, escape time and relative normalization here are hypotheses. Set both area factors to 1 for this test. The solver default remains [Fielding & Bryan](https://doi.org/10.3847/1538-4357/ac2f41).

## Which cooling time?

Start with one mixture. To test a distribution of hot fractions or an
unresolved shock, see [Mixtures in a fast wind](cloud-mixtures.md).
That example also shows how to inspect instantaneous rates in a snapshot.

Let $\theta=P/\rho$ be the thermal pressure per unit density and $x=f_{\rm cool}/(f_{\rm cool}+f_{\rm mix}\sqrt{\theta_h/\theta_c})$ the hot mass fraction in a trial blend. With $c_p=\gamma/(\gamma-1)$, use starting enthalpy
\[
h_i=c_p[x\theta_h+(1-x)\theta_c]+\tfrac12 x(1-x)w^2.
\]
The moving-grid solver integrates the isobaric cooling time from $h_i$ to $h_c=c_p\theta_c$. With no cooling, or an inaccessible endpoint, growth vanishes and the full stripping rate applies. The law adds no turbulent pressure to $h_i$. Random motions can still change $R$, $\chi$ and $v$.

In a radiating wind, set `Medium(clouds=clouds, slip_heat=1.)` to count all shear heat. The same law then uses the [tabulated path](parcel-cooling.md) with the local composition. `slip_heat=0.`, the default in `Medium`, omits the last term. The independent fluids can have time-dependent ionization while the **unresolved cooling path** assumes collisional equilibrium. With time-dependent ionization, add the donors' actual ionization energies to the starting point and equilibrium ionization energy to the endpoint. This path omits external and local photoheating. The [stripped stream](stripped-gas.md) can instead follow the chemistry and light of material in transit.

The complete cooling time diverges if the loss rate approaches zero linearly at the cloud temperature. Try `CloudTail(cooling_fraction=.98)` to use the time to lose 98% of the excess energy. The default is `1.`. An intervening interval with zero rate still stalls cooling. The algorithm changes only the **timescale**. It assumes fully cooled material joins the cloud, transfers hot momentum with it and charges the full radiated energy to the [exchange budget](multiphase.md). A shorter path changes the inferred rate and can change whether any capture occurs. Test the endpoint carefully, particularly for a cloud colder than the available table.

## What should I check?

1. Run with and without tail growth. Plot $M_o$ and $M-M_o$ separately. A cloud can gain fresh material at the same rate it loses original material.
2. Compare the time and mass of first growth under small changes in `cooling_fraction`, the cloud temperature floor, the cooling law and radiation field. Look for heat supplied by any numerical temperature floor.
3. Check [pressure balance](cloud-response.md), filling and whether the inferred length is small enough for a **local** exchange rate. Tails may share a supply of hot gas. The law ignores shielding of one head by its neighbor.
4. A stream still has one bulk velocity per cell. Original material can lag the rest of the cloud even if its bulk speed prediction is accurate. Try [predicting separate line widths and centroids](cloud-moments.md) for the two sources of material.

For a user law, set `retained_mass=True` to obtain the instantaneous fraction `s.retained`. In the [local kernel](cloud-api.md), initialize `retained_mass=C[..., 0]` and pass `ledger.retained_mass` to the next exchange. Uniform stripping is an assumption about the surviving label, even when the model strips an irradiated skin. Wind and chemical tracers continue to follow the selected layers.

The [sectional model](cloud-bins.md) splits this surviving material with the parent mass. Mergers conserve the sum of the surviving masses. [Sorting by velocity and mass](velocity-bins.md) can pool several histories. A pooled bin has the mass-weighted mean $Z$, which approximates a distribution of head radii by a single head. The raw area moment has at least the value for the new spherical inventory. Vary the bin count before interpreting any enhancement of growth. [Radiating clouds](cloud-collisions.md) can also carry internal turbulence and independent layer volumes through these events.

## How much of a stretched tail can the cloud fill?

The regular law treats the tail as an effective mixing surface. It can assign a large area even when very little of the cloud mass came from condensation. Try `CloudTail(capsule=True)` to test a solid shape with the same width as the head. Think of two hemispherical ends joined by a cylinder. Together the ends have the same volume and area as the spherical head. If original and acquired material have the **same average density**, the available volume for the cylinder on one cloud is $V_t=(1-Z)4\pi R^3/3$. The active length is then

$$
 L_{\rm active}=\min\left(L,\frac{V_t}{\pi R_h^2}\right).
$$

With no surviving head or no acquired mass there is no lateral area. Shortening acts before [obstruction](#can-a-long-tail-keep-capturing-gas) and bow shielding. Stripping and the projected head area stay the same. The [windward shock](windward-cloud.md) still sees only the incident face. A change in uptake can change the momentum carried in by the wind or the allowance for it in the drag law.

For example, when $Z=0.8$, the unsheltered lateral area can increase the head area by at most $2(1-Z)/(3Z)=1/6$, even at a large imposed stretch.

~~~python
from rincewind.cloud_laws import CloudTail

law = CloudTail(capsule=True)
z = .8
shape = law.active_shape(z, 50.)
area = law.mixing_area(z, shape)
print(float(area / z**(2./3.)))  # 1.166667, relative to the whole head
~~~

In `wind.phases(state)`, compare `cloud_stretch_length` from the transported inventory to `cloud_tail_length`, the active length. The inventory still evolves under stretching, dilution and dispersal. `interface_area` uses the active length. If you select bow shielding or obstruction, `capture_area` includes its effect. For a planar [radiating layer](layer-depth.md) with depth at most $\epsilon R_h$ on each patch, the implied layer volume on one cloud is at most $\epsilon(3ZV+2V_t)$, where $V=4\pi R^3/3$. Test the available mass [separately](layer-inventory.md).

The launch label alone does not determine the density of the head or tail. It also cannot track disconnected or folded surfaces. When the cylinder uses less than $V_t$, some acquired material has no assigned mixing surface. Splitting a cloud into $n$ similar fragments at fixed density preserves $Z$ and the fractional reduction in active length. Both unsheltered areas increase by $n^{1/3}$. Neighbors can change the exposure. The assumption of common density and the same local pressure along the active surface deserves a check in an expanding wind.

There is a useful limit if the gas expands along the wake. Keep the cylinder within the stretched length $L$. Suppose its density drops to a fraction $q(s)\le1$ of the cloud density at distance $s$ along the cylinder. If the incident uptake per area falls at least as fast, $j(s)\le q(s)j(0)$, the total lateral uptake cannot exceed that of the short capsule. Indeed $\int q(s)\,ds\le V_t/(\pi R_h^2)$ by the mass budget. This also holds with a common shielding factor that decreases with distance. At fixed temperatures and velocities a falling pressure can cause both densities and the incident wind flux to fall together. Shocks, large changes in temperature or a mismatch between cloud and wind pressure can invalidate this argument. For a [supported radiating layer](layer-budget.md), you can also restrict how much of each donor the layer requires.

## Does the interface still fit in the local flow?

Even when the clouds occupy little volume, a long tail can run into another cloud or cross a large pressure gradient. The exchange law assigns its entire surface to the conditions at the cloud's position. In the coupled solver, `wind.phases(state)` reports `cloud_head_radius` and `cloud_tail_length` in cm. Try

~~~python
import numpy as np
from rincewind.radhydro import cloud_checks

checks = cloud_checks(wind, state)
poor = ((checks["tail_pressure_change"] > 1.) |
        (checks["tail_encounters"] > 1.) |
        (checks["tail_radius_ratio"] > 1.))
mass = np.asarray(state.medium.cold[..., 0])
print("Cloud mass to inspect [g]", mass[poor].sum())
~~~

Each check is an array indexed by stream and shell. The first estimates $L|\partial_r\ln P|$ from the **local** gradient of total diffuse pressure. It can miss a shock farther along the tail. The second estimates the number of intersections with other clouds, assuming uncorrelated positions at the local number densities $n_j$. A tail of radius $R_h$ sweeps out $\pi L\sum_j n_j(R_h+R_j)^2$ expected encounters, where $R_j$ is the equal-volume radius from class $j$. The third is $L/r$, with height above the midplane for a disk. The ratios are undefined without a head.

Values near one warrant inspection. Check tail lengths against the scale of variation of the radiation field and tube area as well. Compare results with `stretch=0.` and vary the cloud masses. Good energy conservation and spatial convergence alone cannot validate a local source acting over a very long distance.

## Can a long tail keep capturing gas?

Compare two optional changes to the model. Leave both off for the equations above.

~~~python
from dataclasses import replace
from rincewind import radhydro as rh
from rincewind.cloud_internal import CloudTurbulence
from rincewind.cloud_laws import CloudTail

def test_exposure(clouds_in_cgs):
    law = CloudTail(bow_shock=True, dispersal=1.)
    return rh.Medium(clouds=replace(clouds_in_cgs, law=law),
                     internal=CloudTurbulence(capture=1.))
~~~

For `bow_shock=True`, the head sees the undisturbed flow. Multiply just the tail's contribution to $S$ by $(1+3/\max(1,\mathcal M^2))/4$, with $\mathcal M=|w|/c_h$. This is the ratio of downstream to upstream speeds for a normal shock. Here **we assume** that it approximates the fraction of the tail exposed to new gas. A normal shock alone conserves mass flux. There is no jump condition that determines this area. Compare `capture_area` with `interface_area` in `wind.phases(state)` to see the size of the correction.

Condensation already delivers a momentum flux $G|w|$ relative to the cloud. The bow-shock option reduces the magnitude of the pressure force by $\min[G|w|,\max(0,|F|-P_h A)]$. It leaves weak pressure forces unchanged. This allowance for overlap between pressure and capture is also empirical. Stripping is unchanged.

A tail loses coherence when internal motions displace gas laterally by a head radius. Assume two independent Gaussian transverse velocities with [1D cloud dispersion](cloud-internal.md) $\sigma_c$. The probability of that displacement during $L/|w|$ is $\exp[-(R_h w/(\sigma_c L))^2/2]$. For `dispersal` $=d>0$, multiply this probability by $d\,\sigma_c/R_h$ and add the result to the damping rate of $L/(2R)$. The rate vanishes if the tail, the surviving head or the internal dispersion vanishes. The damping removes excess **area**. It leaves mass, momentum and energy in the cloud.

With constant radii and slip and ignoring dilution and stripping, $\ell=L\sigma_c/(R_h |w|)$ settles at $\ell\,e^{-1/(2\ell^2)}=$ `stretch` $\times\min(1,1/Z-1)/d$. The left side increases with length. For unit coefficients $\ell\leq 1.33$. Stronger internal motions can therefore shorten a tail even as they increase the cloud volume. Check crowding and the local pressure gradient in each run.

### Do other clouds block the supply?

Use `overlap="ray"` for independent patches on a tail. Use `overlap="head"` if any encounter with another cloud interrupts mixing across the whole tail. The default `"none"` lets all tails grow independently. This comparison is meaningful for a **population** of randomly placed clouds. Leave overlap off for a single isolated cloud.

For uniform independent positions, the fraction of paths free of other clouds at distance $s$ is $e^{-\kappa s}$. A patch has $\kappa=\pi\sum_j n_jR_j^2$. Using the width of the entire head instead gives $\kappa=\pi\sum_j n_j(R_h+R_j)^2$. The corresponding values of $\kappa L$ are `tail_covering` and `tail_encounters` in the checks above. The sums include other clouds of the same class at their mean density in the **full** shell volume.

Replace just the tail length in the capture area by $(1-e^{-\kappa L})/\kappa$, the expected distance to the first obstacle, truncated at $L$. Keep the full head area and apply the bow-shock factor separately. A tail many mean free paths long uses about $1/\kappa$ for entrainment. `interface_area` still shows its full surface. Compare this with `capture_area`. Obstruction alone leaves the underlying length unchanged. This assumes random neighbors and a locally uniform supply. Correlated wakes, changing ambient conditions along a tail and the dynamics of actual [cloud mergers](pair-law.md) may each give different results.

For **disjoint spherical obstacles**, try `overlap="chord"`. A fraction $1-f$ of the total length of parallel rays is free when clouds occupy volume fraction $f$. There are $\kappa=\pi\sum_j n_jR_j^2$ cloud crossings per unit length. Thus the mean free interval counted per crossing is $\ell=(1-f)/\kappa$. Assume the intervals are exponentially distributed with this mean. The expected exposed length becomes $\ell(1-e^{-L/\ell})$. The change relative to independent rays at fixed cloud properties is bounded by $f$ as a fraction of the ray estimate. The tail loses exposure as the shell fills. The head remains accessible.

See [Torquato and Lu (1993)](https://doi.org/10.1103/PhysRevE.47.2950) for chord statistics. The mean above assumes a homogeneous population with negligible edge effects. It does not fix the distribution of intervals or the length accessible from a particular cloud. Spatial correlations, wake alignment and distorted clouds can change that distribution. At high filling, a disjoint packing of the inferred spheres may even be impossible.

### How much wind can cool at once?

Let $G_i$ be the potential gross capture rate on each [cooling path](cloud-mixtures.md) of each stream in a shell, after allowing for obstructed area. Write $t_i$ for the adopted cooling time. A **steady** supply at rate $G_i$ would require $G_i t_i$ of wind material on that path at once. Compare the sum with the local diffuse mass $M_h$.

$$
\Lambda=\frac{\sum_i G_i t_i}{M_h},\qquad A=\frac{\sum_i G_i}{M_h}.
$$

The default `supply="unlimited"` leaves the rates unchanged. The numerical donor limit still protects the available mass in a timestep. If $\Lambda$ is large, try two hypotheses about the material involved in cooling.

| Option | Assumption | Adjusted gross rate $G_i'$ |
|---|---|---|
| `supply="reserve"` | Only free gas can start an episode. A parcel remains committed for $t_i$ on average. | $G_i/(1+\Lambda)$ |
| `supply="interrupt"` | A new contact can interrupt cooling and reassign the parcel. Contact and completion compete at rates $A$ and $1/t_i$. | $G_i/(1+A t_i)$ |

In the first case the free fraction is $1-\sum_i G_i't_i/M_h$. Multiplying every potential rate by this fraction and solving gives the table entry. In the second case the probability of completion before the next contact is $1/(1+A t_i)$ for independent exponential waiting times. $G_i't_i$ then includes material in episodes that will be interrupted. Both rules keep $\sum_i G_i't_i\le M_h$. They agree for identical cooling times. Interruptions favor the faster paths. At fixed conditions their summed uptake is at least as fast as with reservation because $1/(1+x)$ is convex.

**Check for cooling paths close to a stall.** With reservation a rare, slowly cooling path can suppress uptake by all the other clouds. When $G_i\propto t_i^{-1/2}$ the required inventory grows as $t_i^{1/2}$. A path that stalls completely has zero capture and reserves no gas. The reservation prescription is discontinuous at this limit. The interruption prescription varies continuously there.

Inspect the estimated cooling inventory in a radiating wind. Use a cloud model with `law=CloudTail(overlap="chord", supply="interrupt")` to try both geometric obstruction and a finite supply.

~~~python
import numpy as np
from rincewind.radhydro import cloud_rates

s, rate = cloud_rates(wind, state)
law = wind.options.medium.clouds.law
growth = np.asarray(rate.grow * law.shares(s))
clock = np.asarray(s.inv_capture)
cooling = np.divide(growth, clock, out=np.zeros_like(growth), where=clock > 0.)
fraction = cooling.reshape(-1, len(s.hot_mass)).sum(0) / s.hot_mass
print("Largest fraction of wind undergoing cooling", fraction.max())
~~~

This diagnostic uses current rates before timestep limits. To recover $\Lambda$, evaluate the same conditions with the unlimited law. In stand-alone rate calculations supply `hot_mass` or a volume. The fallback wind mass is `s.rho*s.volume`. [Displacement](displacement.md) supplies the actual wind mass at each stage.

Only successful captures transfer donor matter and momentum, fund cooling and reduce the bow impulse. The path weights for emission and grain processing follow those same captures. The [returning ion flux](interface-cx.md) subtracts the accepted condensation rate from the incident flux. Pressure forces and independent stripping still act on the head. A blocked or interrupted contact has no additional mass, heating or radiation term in this model.

Both choices assume replenished material and steady statistics. No new mass reservoir evolves in time. The estimated time can differ from the actual duration of mixing, and the unrestricted speed already depends on cooling. These closures need calibration. A long path, repeated heating or substantial radiation during failed contacts may require explicit evolution of the mixed gas.
