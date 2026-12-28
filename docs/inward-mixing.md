[Exchange laws](cloud-laws.md) · [Head and tail](cloud-growth.md) · [Turbulent wake](feedback.md)

# How fast can two streams mix?

Try `StirredTail` to test whether the relative kinetic energy of colliding parcels limits the supply of gas to the mixing layer. It changes two assumptions in `CloudTail`. It gives fast, light material less weight in the mixing speed. It estimates the length of the tail from the spread of velocities among parcels.

```python
from rincewind.clouds import Clouds
from rincewind.cloud_laws import StirredTail
from rincewind.feedback import Wake

law = StirredTail(bow_shock=True, cooling_fraction=.98)
clouds = Clouds(.002, .3, 1.e-7, .0025, f_turb=.25, c_drag=.5,
                f_cool=1., f_mix=1., law=law)
wake = Wake(entrainment=.25)
```

These source parameters are in the dimensionless wind units. In a [radiating wind](radiating-clouds.md), keep the launch parameters in cgs and set `Medium(slip_heat=1., ...)`. A wake requires a `Cascade`. Without a wake only relative bulk motion and any internal cloud motions stir the surface. The built-in name is `"stirred-tail"`. The default exchange law is still [Fielding & Bryan (2022)](https://doi.org/10.3847/1538-4357/ac2f41).

## Estimate the inward speed

For a density contrast $\chi=\rho_c/\rho_h$, assume one gram of wind interacts with $\sqrt{\chi}$ grams of cloud. The hot mass fraction is $x=(1+\sqrt{\chi})^{-1}$. In the center of mass frame the relative kinetic energy per gram of mixture is

$$
k_{\rm rel}=\tfrac12 x(1-x)\left(w^2+\sigma_{h,R}^2+\sigma_c^2\right).
$$

Here $w$ is the bulk slip. The two random velocities are uncorrelated. The hot 3D rms speed $\sigma_{h,R}$ counts eddies up to the cloud radius $R$. The cloud 3D speed $\sigma_c$ comes from its [internal kinetic energy](cloud-internal.md). A large eddy advecting both parcels together cannot provide relative motion.

If the relative motion is randomized at fixed speed, half the area sees inward motion. On that half the mean projection factor is $1/2$. Thus the incident flux per unit area uses $v=\sqrt{2k_{\rm rel}}/4$. An isotropic Gaussian distribution gives a speed 8% smaller at the same rms. The assumed angular distribution matters.

`f_turb` multiplies the slip and internal cloud speed. `Wake.entrainment` multiplies the hot eddy speed. Use $1/4$ for both to recover the estimate above. The common factor $\chi^{1/4}/(1+\sqrt\chi)$ applies last, including to any custom `inv_mix` supplied to `clouds.local`. Its returned `inv_mix` is $v/R$. Pressure still acts on the head. Both capture and stripping use the new inward flux. No extra energy is deposited when estimating this speed.

## Estimate the extension

Set `dispersion=False` to keep the original stretching rate and isolate the change in flux. Otherwise the model uses the surviving fraction of launch gas $Z$ to estimate the spread of velocities among the cloud parcels. Let $X$ be the hot mass fraction in each successful encounter. For independent draws of the recipient mass, the [variance of the launch fraction](cloud-moments.md) is $Z^2[Z^{-X}-1]$. Assume each parcel's slip is proportional to its launch fraction. Its axial rms spread in velocity is then $|w|\sqrt{Z^{-X}-1}$.

At early times with steady pickup and weak drag, the mean square velocity spread grows in proportion to time. The velocity increments are uncorrelated. The rms displacement after time $t$ is the instantaneous velocity spread times $t/\sqrt{3}$. Use $\sqrt{3}$ times that displacement for the tail length, as for the half width of a uniform interval. Differentiating gives a growth speed of $3/2$ times the velocity spread. We cap this estimate at $|w|$ before applying the user multiplier `stretch`.

Use $X=(1+\sqrt{\theta_h/\theta_c})^{-1}$ where $\theta=P_{\rm thermal}/\rho$. Thus the **incident density** sets the inward speed, while the **thermal contrast** estimates the amount of wind in a typical successful event. A pressure lag or internal motions can make these two contrasts quite different. This estimate of $X$ assumes equal transfer coefficients and a single representative mixture. Multiple [shock angles or mixture ratios](cloud-mixtures.md) still have separate cooling paths. See [axial spread](cloud-spread.md) to integrate a prescribed history instead of using the instantaneous $X$.

## Test the assumptions

Compare both laws with the same launch populations and the same cloud radii. At density contrasts of 36, 100 and 225, zero eddy energy gives $v/|w|=0.0875,\,0.0719,\,0.0605$. With no relative motion at any scale, exchange stops. With internal turbulence at zero slip it can continue, but there is no mean drag. The [tests](../tests/test_inward_mixing.py) check the energy weighting, the velocity shift symmetry, the behavior as the head disappears and the saved parameters.

This is a proposed scaling. Turbulence can be anisotropic, encounters can be correlated, and strongly heated material can miss the interval where it cools efficiently. A small amount of rapidly moving new material can dominate the spatial spread. Test numerical transport of surviving material and compare growth **and** stripping across resolutions before interpreting the prediction.
