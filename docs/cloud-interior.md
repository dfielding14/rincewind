[Surface exchange](cloud-skin.md) · [Internal motions](cloud-internal.md) · [Molecules](molecular-wind.md)

# Does turbulence carry ionized gas into the core of a cloud?

An opaque cloud can have a hot, ionized surface and a neutral interior. Try `CloudTurbulence(mixing=1., mixing_length=.1)` in a [radiating wind](radiating-clouds.md) with at least two layers per cloud. Turbulent motions exchange equal masses across each internal boundary. This moves heat, ions, molecules and grains together. How much can they change the state of the core even when it sees very little starlight?

This option is experimental. By default `mixing=0.`. The option requires internal motions and acts only within each cloud. Diffuse gas has its own [heat transport](cascade.md) and [protection against mixing ahead of a shock](flux-memory.md).

## Try an illuminated cloud

Use hydrogen alone and turn off mass exchange with the wind. Divide the inner 80% of the cloud into two shells of equal radial thickness at launch. Stellar radiation ionizes the surface.

~~~python
import numpy as np
from rincewind import radhydro as rh
from rincewind.clouds import Clouds

R = 3.e18                     # source radius [cm]
clouds = Clouds(0., 0., 1.e30, 8.e11, f_mix=0., f_cool=0., c_drag=0.)
core = .8*np.diff(np.linspace(0., 1., 3)**3)
for efficiency in (0., 1.):
    law = rh.CloudTurbulence(dispersion=2.e5, mixing=efficiency)
    gas = rh.Medium(clouds, layers=(*core, .2), exchange_depth=.2,
                    internal=law, implicit=True)
    wind = rh.Wind([0., R, 2*R], R, rh.hydrogen([15., 20.]),
                   photons=1.e46, medium=gas, max_step=1.e9)
    state = wind.initial(1., 1.e6, ions=[0., 1.],
                         clouds=rh.CloudSeed(1.e-25, temperature=500.))
    for age in (1.e10, 5.e10, 1.e11, 2.e11):   # seconds
        state = wind.advance(state, age)
    q = wind.phases(state)
    print(efficiency, q["temperature"][0, 1:], q["fractions"][0, 1:, 1])
    if efficiency:
        print(q["cloud_mixing_rate"][0, 0])      # stream 0, radial cell 0
~~~

The symmetric rate matrix is in g/s for all the clouds in the selected stream and radial cell. Sum `rate[:k, k:]` to get the one-way flow into the innermost `k` layers. For a species with abundance `x` per gram, multiply each entry `[i,j]` by `x[j]-x[i]` before summing to get the net inward flux.

At 6,340 years the surface is about 60% ionized in both runs. The central layer is effectively neutral without mixing. With mixing it is 0.26% ionized and its temperature rises from 790 to 967 K. The middle layer changes more, from 804 to 1,156 K.

## A limit imposed by the speed of the gas

Let a cloud layer have density $\rho$ and radial velocity $v$ relative to the mean flow. At zero mean mass flux, $\langle [v]_+\rangle=\langle |v|\rangle/2\le\sigma/2$, where the average is weighted by mass and $\sigma$ is the one-dimensional rms speed. At radius $a$ the exchange rate in either direction therefore cannot exceed $4\pi a^2\rho\sigma/2$ per spherical cloud. We assume isotropic motions and take $\sigma$ from the [energy in the layer](cloud-internal.md). Set `mixing` to the fraction $0\le f\le1$ of this upper limit available to stir the cloud. Use the smaller capacity $g$ of the two sides at each internal boundary. Motionless gas blocks transport even if a neighboring layer moves rapidly.

## Which layers trade material?

An eddy can take a parcel across several layers. We use an exponential distribution of distances before it mixes with its surroundings, with mean $\ell=R$ times `mixing_length`. $R$ is the radius of a sphere with the volume of one cloud. For an inner point $a$ and an outer point $b$, set the exchanged mass per unit time to
$$
dG=\frac{e^{-(b-a)/\ell}}{\ell^2}\min_{a\le r\le b}g(r)\,da\,db .
$$
Integrate over each pair of layers. This gives a symmetric exchange matrix, similar in purpose to [Stull's finite-distance mixing matrices](https://journals.ametsoc.org/doi/pdf/10.1175/1520-0469%281984%29041%3C3351%3ATTTPIT%3E2.0.CO%3B2). The choice of kernel and its efficiency need tests on resolved clouds.

The sum crossing any internal face at $r$ is at most
$$
g(r)(1-e^{-r/\ell})(1-e^{-(R-r)/\ell}).
$$
To see this, replace the minimum in each path by $g(r)$ and integrate over $0<a<r<b<R$. Paths ending outside the cloud contribute nothing. The bound holds on the discrete grid too. A pair of layers of thicknesses $s_i,s_j$ separated by a gap $d$ gets a factor
$$
(1-e^{-s_i/\ell})(1-e^{-s_j/\ell})e^{-d/\ell}
$$
times their path capacity. We also test the smaller area at the starting point $a$ using two Gauss nodes in cumulative path probability. This matters near the center.

In uniform planar gas without boundaries, a perturbation with wavenumber $k$ decays at rate
$$
\lambda_k=\frac{f\sigma\ell k^2}{1+(k\ell)^2}.
$$
At long wavelengths the diffusivity is $f\sigma\ell$. At short wavelengths the rate stays below $f\sigma/\ell$. On a uniform grid of spacing $h$ the uncorrected flux for a linear profile would be too large by $z/\tanh z$, where $z=h/(2\ell)$. Multiply each face capacity by $\tanh(z)/z$, using the distance between the two volume centroids for $h$.

The limit on total flux does **not** impose a minimum travel time. A jump across a cloud has an exponentially small probability even in a short step. The model omits gravity inside a cloud and uses a spherical interior even if the drag and surface exchange see a stretched tail.

## What is conserved?

Let $X_i$ be any inventory in layer $i$. For layer mass $m_i$,
$$
\dot X_i=\sum_j G_{ij}\left(\frac{X_j}{m_j}-\frac{X_i}{m_i}\right).
$$
The layers keep their masses. Their inventories remain nonnegative and sum to the same total. Ion populations carry their binding energy. Transport includes thermal plus turbulent enthalpy, the turbulent subset of that energy, and the independently evolving volume if [pressure response](cloud-response.md) is enabled. Uniform pressure stays uniform. This step assigns no extra luminosity to internal mixing. Irradiation and chemical reactions respond to the new density and charges.

Advance mixing for half a step before the wind update and half a step after it. The first transfer matrix also predicts the final volumes and random kinetic energies for computing the second set of rates. With frozen rates the two-layer solution is exact. For more layers let $Q$ be the matrix of the equation above and $\nu=2\max_i|Q_{ii}|$. In a time $\delta t$ draw a Poisson count with mean $\nu\delta t$ and do at most two jumps with matrix $I+Q/\nu$. The [solver](../rincewind/radhydro/interior.py) takes the expectation analytically. It preserves positivity and has error $O(\delta t^3)$ per step with frozen rates. Other processes can reduce the accuracy of the coupled calculation. `Clouds.step_fraction` limits how much mass leaves a layer in a step. A nonzero `cloud_trace` relaxes this condition in sparsely populated cells.

## Check the interior resolution

Replace `3` in `linspace` by `5` and then `9`. Average the ion fractions with mass weights over the original inner 10% before comparing them. Also try a smaller `max_step`. Accurate early uptake can hide errors in the time it takes material near the center to see the surface. If the heated 20% occupies a large fraction of the radius, refine that region too. With surface exchange enabled, changing the last layer's mass also changes the prescribed donor depth.

**Check short-lived species in the skin separately.** Suppose molecules
arrive from the core at a net rate $J$ and starlight destroys them much
faster than the wind step $\Delta t$. The last half step of mixing can
leave about $J\Delta t/2$ of freshly transported H₂ in the skin. The
reported molecular reaction rates come from the preceding chemistry
update. A short final step to reach a requested output age can therefore
change both the skin abundance and the apparent destruction rate.

Repeat a short interval from the same state, calling
`wind.advance(state, stop)` at evenly spaced times. Halve the spacing
until the skin inventory and the observable of interest stabilize at
the same final age. In a two-layer wind test, reducing the last steps
from 128 to 0.03125 yr lowered the skin H₂ mass from 2.93 to
0.023 solar masses. Total H₂ changed by less than 0.003%. Conservation
and an accurate total mass alone cannot resolve a short chemical lifetime.

### A check for a nearly steady molecular skin

In one radial cell and cloud class, estimate the number of molecules $N$
from `nH2 * mass / density` in the skin. Use `nH2 / density` in the
exchange sum above to get $J$ in molecules per second, positive **into**
the skin. Let $F$ be `h2_formed` and $D$ the sum of `h2_lw`, `h2_euv`
and `h2_collisional`. These are counts per second in the same skin.
Its molecule count when the chemistry was last updated was roughly
$N_c=N-J\Delta t/2$. At a fixed dissociation rate per molecule $D/N_c$,
equilibrium with the same supply gives

$$
N_{\rm eq}\simeq (F+J)\frac{N_c}{D}.
$$

Use the actual duration of the last solver step in seconds. Require
$N_c>0$, $D>0$ and $F+J>0$. Check that $D$ nearly balances $F+J$ in
individual cells. This is a diagnostic. Leave the transported abundances
and energy unchanged.

Try ending a run with steps of $h/2,h/4,h/4$, where $h$ is short
enough to fit in one ordinary step. Repeat from the same checkpoint with
$h/2$ followed by four steps of $h/8$. In the two-layer test with
$h=128$ yr, both sequences estimated the skin inventory and loss rate
to within 1%. The stored inventory still included the fresh arrivals.
One 127 yr step followed by 1 yr overestimated even the equilibrium
inventory nearly tenfold. A transient excess of molecules can shield
the skin from the light that destroys them. Test the duration of the
final interval as well as its spacing.

The [tests](../tests/test_cloud_interior.py) cover the exchange limit, transport through a sphere, timestep accuracy and budgets in a flared, irradiated wind with grains and H₂. They do not establish a universal physical value of the efficiency or mixing length.
