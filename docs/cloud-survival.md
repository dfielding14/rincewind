[Parcel cooling and escape](parcel-cooling.md) · [Pressure balance checks](radiating-clouds.md#could-these-clouds-maintain-pressure-balance)

# Can a growing cloud support itself?

Slow cooling favors large clouds, but massive clouds need support against their own gravity. For a fixed local pressure $P$, cold density $\rho_c$ and mass per hydrogen nucleus $\mu_H=\rho_c/n_{\rm H,c}$, compare the modeled mass with the [critical mass of a confined isothermal sphere](https://doi.org/10.1093/mnras/116.3.351),

$$
M_{\rm BE}=\frac{1.182\,c_T^4}{G^{3/2}P^{1/2}},
\qquad c_T^2=\frac{P}{\rho_c}.
$$

Here $P$ is the total stress confining the cloud. All support inside a cloud is assumed thermal. For a uniform sphere define $N=n_{\rm H,c}a$. Then

$$
\frac{m}{M_{\rm BE}}=\left(\frac{N}{N_{\rm BE}}\right)^3,
\qquad N_{\rm BE}=\left(\frac{3\times 1.182}{4\pi}\right)^{1/3}
\frac{\sqrt{P/G}}{\mu_H}.
$$

This is the column of the **uniform model having the critical mass**. The critical isothermal sphere itself is stratified. For an attached parcel with a fixed cooling trajectory and mean escape time $\tau=\zeta a/v_t$, the two conditions on the same model cloud are

$$
N_{\rm grow}=
\frac{n_{\rm H,c}\,v_t\, t_*}{-\zeta\ln(1-f)}
<N<N_{\rm BE}.
$$

Hold the illumination, donor state, hot supply fraction $f$ and stirring speed fixed while varying $a$. In the dark, with low-density two-body cooling and fixed ratio of confining to diffuse thermal pressure, $N_{\rm grow}$ is independent of pressure. Higher pressure then **opens** this interval through $N_{\rm BE}\propto P^{1/2}$. This scaling can fail when the density changes the cooling, illumination, turbulent support or donor ions.

When only a fraction $s$ of incoming material is protected, use $p=s\,p_{\rm shade}+(1-s)p_{\rm lit}$. Even with perfect return in the shade and zero return in the light, growth requires $s>1-f$. This is a bound on the **mass flux entering mixing layers**. A single opaque core cannot be assumed to shield all its exposed surfaces.

## When can compression prevent growth?

For fixed donors, stirring speed and ratio of confining to thermal pressure,

$$
\frac{N_{\rm grow}}{N_{\rm BE}}\ \propto\ P^{1/2}t_*(P).
$$

Compression helps if the travel time falls faster than $P^{-1/2}$. In the [single-line example](parcel-cooling.md#a-lower-limit-on-the-cooling-time), write $t_*=t_0(1+P_d/P)$, where $t_0$ is the delay from collisional de-excitation and $P_d$ is the pressure at which it equals the dilute cooling time. The column ratio has its minimum at $P_d$. Calling the minimum $b$ and setting $x=P/P_d$, the interval of allowed cloud masses exists only if

$$
\frac b2\left(\sqrt{x}+\frac{1}{\sqrt{x}}\right)<1.
$$

If $b\ge1$, no pressure allows growth with thermal support. If $b<1$, pressure can be **too low or too high**. For a cloud of specified mass, $a\propto P^{-1/3}$, so $t_*/\tau\propto P^{1/3}t_*$. Its return probability peaks at $2P_d$. These pressure scales assume a single optically thin coolant, constant composition and a growth condition local in time. With many lines, evaluate $t_*(P)$ first.

## Try the hydrogen example

Start with the neutral and ionized donors in [the parcel example](parcel-cooling.md#follow-evolving-charge-states). Give the cloud a stirring speed of 100 km/s and set `residence=5`. Supply no external radiation or shear heating. The reacting mixture and the equilibrium path require different columns.

| Return model | $N_{\rm grow}$ in cm$^{-2}$ | Minimum $P/k_B$ in K cm$^{-3}$ |
|---|---:|---:|
| Time-dependent ionization | $6.85\times10^{20}$ | $1.48\times10^3$ |
| Collisional equilibrium | $4.70\times10^{21}$ | $6.95\times10^4$ |

Compute the last column by equating $N_{\rm grow}$ and $N_{\rm BE}$. To check the pressure scaling, append this calculation to the hydrogen example.

```python
G = 6.6743e-8                     # cm³ g⁻¹ s⁻²
mu = 1./net.nuclei[0]             # grams per H nucleus
for Pk in [1.e4, 1.e7]:
    P = Pk*K_B
    h = parcel.follow(net, P, mixture, target=cold.temperature, limit=1.e18/Pk)
    assert h["hit"]
    nH = Pk/cold.temperature      # neutral hydrogen in the cloud
    t = h["time"][-1]
    lower = nH*1.e7*t/(-5.*np.log1p(-f))
    upper = (3.*1.182/(4.*np.pi))**(1./3.)*np.sqrt(P/G)/mu
    print(Pk, lower, upper, Pk*(lower/upper)**2)
```

An overlap permits growth under these assumptions. Also compare the acoustic crossing time to the changing ambient pressure and the required column to the sizes of clouds actually present. For layered clouds check the gravity of their mass distribution with `radhydro.cloud_checks`. The solver does not include the individual cloud's self-gravity.
