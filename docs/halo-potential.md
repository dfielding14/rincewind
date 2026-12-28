[Halo scales](halo-scales.md) · [Cooling-flow equations](halo-accretion.md#what-does-the-initializer-solve) · [Composite mass profile](../study/halo_potential.py)

# Cooling through a central galaxy

The default spherical cooling flow takes the circular speed to be constant. A central galaxy changes both the force on the gas and the energy it can radiate before reaching the sink. Recompute the initial inflow and pass the **same** potential to the evolution.

## A Milky Way mass example

Allocate 3 percent of $M_{200c}$ to spherical [Hernquist stars](https://articles.adsabs.harvard.edu/pdf/1990ApJ...356..359H) and assign the remaining gravitating mass to an extended [NFW profile](https://arxiv.org/abs/astro-ph/9611107). This second component includes the gas. Give neither component any source of light, mass or momentum. The stellar mass describes gravity only.

To let this gas absorb its own radiation, run the [halo study](halo-cooling.md)
with the following options.

```sh
python -m study.halo_flow allpaper.npz halo-galaxy self --nfw 8.36 \
    --stellar-fraction .03 --stellar-radius .015 --clocks 0 .1 1
```

`--nfw` takes the concentration. Used alone it gives a pure NFW profile.
The stellar radius is the three-dimensional half-mass radius divided by
$R_{200c}$. The snapshots and [evolution table](halo-observing.md) record
`concentration`, `stellar_fraction` and `half_mass_ratio`. In Python, pass
`gravity=model` to `study.halo_flow.build`. To set up the initial gas and
evolution separately, run this example with the
[ten-element archive](sarkar.md#specify-the-wind).

```python
import numpy as np
from rincewind import radhydro
from study.halo_flow import halo_grid
from study.halo_potential import NFWStars
from study.halo_scales import FB, MSUN, YEAR, Halo, scaled_plasma

h = Halo(1.e12, redshift=0.)
model = NFWStars(h, concentration=8.36, stellar_fraction=.03, half_mass_ratio=.015)
with np.load("allpaper.npz") as data:
    net = scaled_plasma(data, metallicity=.3)

R, V = h.r200, h.v200
rs = .01*R
edge = halo_grid(.05*rs, rs, R, 256)
flow, rate = radhydro.cooling_flow(edge[0], R, V, rs, net, gravity=model)
print(np.sqrt(model.speed2(rs))/1.e5, rate*YEAR/MSUN)
w = radhydro.Wind(edge, rs, net, potential=model.potential, reservoir=flow,
                  mode="cie", temperature_floor=1.e3)
state = w.initial_flow(flow)
```

The circular speed at $R_s$ is 166.49 km s⁻¹ and the supply is 8.51 solar masses per year. For a flat rotation curve they are 142.59 km s⁻¹ and 4.50 solar masses per year. Both halos have the same total mass and speed at $R_{200c}$. Use the dark equilibrium evolution to check discretization drift before introducing ionization lag or light.

The [concentration fit of Dutton & Macciò (2014), eq. 8](https://arxiv.org/pdf/1402.7073#page=8) and [stellar sizes of Kravtsov (2013)](https://arxiv.org/abs/1212.2980) motivate the chosen concentration and 3D stellar half-mass radius. The stellar fraction is of the order inferred from [abundance matching by Moster et al. (2013)](https://arxiv.org/pdf/1205.5807#page=8). The parameters are illustrative. The code does not change them automatically with halo mass or redshift.

### Check that the gas fits

Compute the residual collisionless mass **after** assigning gas to the extended component. In the flat-potential example the total mass gradient is $M/R$. Here the stellar and extended mass gradients both vary with radius.

```python
from study.halo_budget import halo_budget

r = np.geomspace(edge[0], R, 4097)
budget = halo_budget(h, r, flow(r), gravity=model)
print(budget["extended_shell_fraction"].max())
print(budget["gas_plus_stars_fraction"][-1])
```

The largest ratio of gas density to extended density is 0.191. Stars and modeled gas use 53.2 percent of the reference baryon allotment. A ratio above one in the first test would require negative density in the remaining gravitating matter. The second test leaves out central gas and any unmodeled baryons. The sink removes gas without updating the potential. Check the integrated sink flux against the enclosed mass there before treating it as stored gas.

Keep the two components fixed during an evolution. Adding a separate gas potential would count the gas twice. A self-gravitating, growing halo or live stellar system would evolve differently.

## Enclosed mass and potential

Write $x=r/R$, $f=M_\star/M$, $c$ for concentration, $h$ for the stellar half-mass radius in units of $R$ and $b=h(\sqrt{2}-1)/(1-\sqrt{2}h)$. Set $F(y)=\ln(1+y)-y/(1+y)$. Inside $R$,

$$
\frac{M(<r)}{M}=(1-f)\frac{F(cx)}{F(c)}+
 f\left[\frac{x(1+b)}{x+b}\right]^2,
$$

$$
\frac{\Phi}{V^2}=-1-\frac{1-f}{F(c)}
 \left[\frac{\ln(1+cx)}{x}-\ln(1+c)\right]
 -f\frac{(1+b)(1-x)}{x+b}.
$$

Both profiles truncate at $R$, where the potential and acceleration match those of an exterior point mass. The zero of potential is at infinity. Keeping the normalization of an infinite Hernquist sphere with the same scale length would give a different stellar mass inside $R$.

## Regular sonic inflow in a spherical potential

Supply a gravity model with three methods. They must accept scalars and arrays of radii in cm. All three methods return cm² s⁻².

| Method | Definition |
|---|---|
| `potential(r)` | $\Phi(r)$ |
| `speed2(r)` | $v_c^2(r)=d\Phi/d\ln r$ |
| `speed2_slope(r)` | $d v_c^2/d\ln r$ |

The model must be smooth at $R_s$. The solver expects attractive gravity, $\Phi<0$ and a circular speed at `rout` matching the input `vc`. Verify the derivatives of any new model. This option applies to spherical geometry. The outer condition stays $B=0$ with $B=u^2/2+c_s^2/(\gamma-1)+\Phi$, $u=-v_r>0$ and $\gamma=5/3$.

Use $V_s=v_c(R_s)$ and $a=c_s^2(R_s)/V_s^2$. At the sonic point the velocity derivative must stay finite. With loss per volume $\rho^2\Lambda_\rho(T)$ the regularity and binding conditions give

$$
\dot M=\frac{4\pi R_s V_s^4 a(2a-1)}{(\gamma-1)\Lambda_\rho(T_s)},
\qquad
\frac12<a<-\frac{\Phi(R_s)}{2V_s^2}.
$$

The lower limit follows from positive cooling. The upper one follows from $B(R_s)<0$. For a pure point mass with $\Phi(R_s)=-V_s^2$ these limits exclude a radiating transonic solution with $B(\text{rout})=0$. They are necessary conditions. Solving for the subsonic exterior also determines $a$.

The initial guess for $a$ is 0.82. With a rising rotation curve the solution may have $c_s(R_s)>V_s$. If the boundary solver fails to converge with a supplied gravity model, it retries from $a=1$ when this guess is bound and above the temperature floor. Both attempts use the same conditions on the solution.

The force slope enters the regular derivative $y=(d\ln u/d\ln r)_s$. Define $m=(d\ln v_c^2/d\ln r)_s$, $\alpha=d\ln\Lambda_\rho/d\ln(P/\rho)$ at the sonic point, $\delta=2-1/a$, $b_1=\gamma\delta-2(\gamma-1)$ and $d=2-\alpha\delta$. Differentiating the singular velocity equation using the energy equation gives

$$
(\gamma+1)y^2+\left[(\gamma-1)d-b_1-2\delta\right]y
 -b_1d-\delta+m/a=0 .
$$

The solver selects the smaller root and requires the Mach number to decrease outward through one. The familiar flat-potential case has $m=0$. If the initializer reaches the floor, it continues with constant $\theta=P/\rho$ and $d\ln u/d\ln r=(2\theta-v_c^2)/(u^2-\theta)$. Check the floor heat in a numerical evolution. A failed boundary solve or integration does not exclude all other branches.
