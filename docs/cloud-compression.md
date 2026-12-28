# Can expanding clouds compress the wind?

Yes. Combine [volume displacement](displacement.md) with a [finite cloud response](cloud-response.md). Each cloud retains its own pressure and adjusts its volume over roughly a sound crossing. The wind occupies the remaining space. Its pressure determines the force on the clouds and the cost of changing their volumes.

This is a model of **clouds immersed in a wind**. A pressure imbalance changes a cloud's size. The model does not propagate a separate bulk pressure wave from one cloud center to the next. Use it for independent cloud streams with isotropic pressure support. Collisions between bins, detached streams, selective capture and anisotropic stresses are excluded. Turbulent transport can use ordinary diffusion or [flux memory with a delayed response to the changing open volume](porosity.md). Both require `entropy_mixing=False`.

## A closed shell

Both phases start ionized. The wind has $0.1$ hydrogen nuclei per cm³ of open volume. Clouds contain 3 hydrogen nuclei per cm³ of full shell volume. They start at twice the wind pressure and occupy 60% of each shell. Turn off cooling and exchange so that the changes come from pressure work alone.

```python
from rincewind import radhydro as rh
from rincewind.clouds import Clouds

net = rh.hydrogen()
clouds = Clouds(0., 0., 1.e24, 1.e12, f_mix=0., f_cool=0., c_drag=0.)
medium = rh.Medium(clouds=clouds, cloud_ions=(0., 1.), response=1./3.,
                   displacement=rh.Displacement(1.e23))
wind = rh.Wind([0., 1.e18, 2.e18], 1.e18, net, mode="cie", medium=medium,
               cie_curve=([10., 1.e8], [0., 0.]))
seed = rh.CloudSeed(3./net.nuclei[0], temperature=4.e4, pressure_ratio=2.)
start = wind.initial(.1, 1.e6, ions=[0., 1.], clouds=seed)
tau = rh.cloud_checks(wind, start)["response_time"][0, 0]
end = wind.advance(start, .01*tau)

print(wind.phases(end)["filling"][0])
print(wind.profile(end)["pressure"][0] / wind.profile(start)["pressure"][0])
print(wind.transfers(end)["compression_bias"] / start.initial[2])
print(wind.residuals(end)["energy"] / start.initial[2])
```

The filling increases to 0.60346 and the wind pressure rises by 1.46%. The energy budget closes to rounding error. There is also a numerical contribution of $1.06\times10^{-5}$ of the initial energy to the wind's heat, as discussed below.

## Where does the work go?

Let $P$ be the total wind pressure, including isotropic eddies. Denote the physical internal energies by $I$ and the volumes by $V$. After removing bulk kinetic and gravitational energy, the cloud totals store $B_i=I_i+P V_i$. The wind stores $B_h=I_h-P\sum_i V_i$. The layer records transport $\gamma I_i$ and $V_i$ independently, so we can recover the wind pressure from

$$
V_h=V-\sum_i V_i,\qquad
I_h=B_h+\sum_i(B_i-I_i),\qquad
P=(\gamma-1)I_h/V_h .
$$

In the example, $B_h$ starts at zero because the filling equals $1/\gamma$. The wind still has positive thermal energy and pressure. Matching $P V_i$ between the wind and cloud records changes neither physical energy. When there is very little wind left, subtracting large bulk kinetic energies can obscure its internal energy in rounding error.

Inspect `wind.phases(state)["pressure_work_error"]`, the per-shell discrepancy $\sum_i|B_i-I_i-PV_i|/I_h$. This can grow large in a nearly full shell even as the global energy budget closes precisely. Stop interpreting the local pressure when the discrepancy exceeds the fractional accuracy you need. The formal filling limit alone cannot ensure this accuracy.

At a cell face the work depends on the **relative volume flux** of clouds and wind. The solver interpolates the same pressure between cell centers for this work and for the impulses $-V_i\nabla P$ on the clouds. At the boundaries it extrapolates the pressure and limits it to zero if it would become negative. The wind receives the opposite impulses. Using the donor-cell pressure separately in each flux can amplify alternating pressures at high filling. The [regression test](../tests/test_complement.py) checks this wave at 90% filling. The cancellation of the transported exterior work is approximate on a moving grid because the wind and streams estimate the displacement of the faces differently.

The scheme can still fail to preserve positive gas pressure near an abrupt obstruction. In a stress test with 99% filling and inward-moving clouds piling up at the reflecting center, the first shell compressed while the pressure in the next fell nearly to zero at finite wind density. This happened even with eddy transport turned off. Tapering the inward flow and the cloud density near the boundary allowed the interior wave test to proceed. Check the local pressure, flow and boundary conditions after a rejected step.

Capture adds cloud material in balance with the ambient pressure. Stripping removes the donor's actual volume and releases its exterior work. The midpoint rate uses the new intrinsic densities of both phases. Ionization, emission and dust processes use thermal pressures. During the implicit solve, trial temperatures and ion abundances change the predicted densities and cloud radii.

## How does a volume change?

Include the wind as phase zero and let $g=\gamma-1$. A cloud layer obeys $\gamma\tau_i\dot V_i=gI_i/P-V_i$, with the [adjustment time](cloud-response.md) of its cloud. If $X_i=I_i+Q_i$ is the initial energy plus the net heat, one implicit step gives

$$
a_i=\frac{\Delta t}{\Delta t+\tau_i},\quad a_0=1,\qquad
P'=g\,\frac{\sum_i a_i X_i}{\sum_i a_i V_i},\qquad
V_i'=V_i+\frac{a_i}{\gamma}\left(\frac{gX_i}{P'}-V_i\right),\qquad
I_i'=X_i-P'(V_i'-V_i).
$$

This formula conserves total volume and energy. With positive $X_i$ the new energies and volumes are also positive. Each turbulent energy varies as $V_i^{1-\gamma}$ during this work. The temperature floors supply only the heat required at the new densities. Their cost appears in `floor_heat`.

In continuous time without heat, the wind stays on its adiabat. Each cloud produces entropy because $(P_i-P)\dot V_i\ge0$. The cloud expands when its own pressure is higher and contracts when the wind pressure is higher.

**Check the time step even when the energy budget closes.** The implicit work uses the final pressure and is first order in time. The transfer `compression_bias` sums $I'_0-X_0(V'_0/V_0)^{1-\gamma}$ in erg. This is the excess wind energy compared with adding heat first and then compressing the wind reversibly to its new volume. It is already included in the energy budget. It omits errors in cloud work, advection and gravity. Also inspect `stream_loss`, the kinetic energy removed when stream velocities are averaged.

For initially balanced phases with smooth heating, rapid adjustment approaches the common-pressure model as the step shrinks. At fixed step size an unheated cloud responds to a pressure increase by a factor $r$ with $I_i'/I_i=1+(\gamma-1)(r-1)/\gamma$ in the fast limit. Reversible work would give $r^{(\gamma-1)/\gamma}$. The discrepancy is quadratic in $r-1$. Lower `Wind(change=...)` to resolve rapid volume changes and repeat with smaller steps.

## Why keep the viscosity?

For initially balanced phases moving at the same speed, define $\alpha_i=V_i/V$ and $c_i^2=\gamma P/\rho_i$. Long waves allow the clouds to adjust and travel at $c_E=(\sum_i\alpha_i c_i^2)^{1/2}$ relative to the flow. The adiabatic wave speed with individual cloud volumes frozen is $c_F=c_E/\sqrt{\alpha_0}$. Short waves approach this limit only if viscosity and heat diffusion are weak on the wave period. With one cloud population the pressure imbalance of a uniform shell decays on time $\alpha_0\tau_1$. For a small wind volume, compression of the wind can accelerate equilibration.

Slipping streams can still be unstable. For a uniform state in pressure balance, let $k$ be the wavenumber, $s$ the complex rate of change and $\Delta_i=s+iku_i$. With effective kinematic viscosity $\nu>0$, ordinary turbulent diffusivity $D\ge0$ and no sources, growing modes satisfy

$$
\alpha_0+\sum_{i>0}\frac{\alpha_i}{1+\tau_i\Delta_i}
+\frac{\alpha_0(1-1/\gamma)Dk^2}{\Delta_0+Dk^2/\gamma}
=-\sum_i \frac{k^2\alpha_i c_i^2}{\Delta_i(\Delta_i+\nu k^2)} .
$$

The real part of the left side is at least $\alpha_0$. On the right, partial fractions bound the real part by $c_E^2/[\nu(\mathrm{Re}\,s+\nu k^2)]$. Growth stops for $k>c_F/\nu$. At equal velocities, multiplying by the common $\Delta_i$ shows that no pressure mode grows. These statements assume a linear perturbation, unsaturated diffusion and uniform coefficients.

Use `wind.pressure_modes(state, wavelength)` to estimate phase speeds with the measured volumes and response times. Multiply their imaginary parts by $2\pi/\text{wavelength}$ to obtain growth rates. Away from pressure balance, these are reference rates only. The derivation excludes cooling, exchange, gravity and changes of the adjustment times. It cannot establish the stability of a nonlinear wind. Check whether the wavelengths, cloud diameters and pressure scale heights are resolved and whether the postulated spherical clouds can still fit without strong overlap.
