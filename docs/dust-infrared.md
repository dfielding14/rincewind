[Rincewind](../README.md) · [Dust](dust.md) · [Implementation](../rincewind/dust/infrared.py)

# From grain heating to infrared light

All grains in a cell and phase share one equilibrium temperature $T_d$. They emit isotropically with absorption opacity $\kappa_\nu=\kappa_{500}(\nu/\nu_{500})^\beta$ per gram of solid, where $\nu_{500}=c/(500\,\mu{\rm m})$. The spectrum is $L_\nu=4\pi M_d\kappa_\nu B_\nu(T_d)$ for total solid mass $M_d$. Integrating over frequency gives

$$
P = \frac{8\pi h\nu_{500}^4}{c^2}\,M_d\kappa_{500}
    \Gamma(s)\zeta(s)\left(\frac{T_d}{T_*}\right)^s,
\qquad s=4+\beta,\quad T_*=\frac{h\nu_{500}}{k_B}.
$$

## Balance radiation and collisions

In `rincewind.dust.infrared`, `equilibrate(model, grains, radiant, collisional, T)` returns signed power lost by the gas and escaping infrared power $P$, both in erg/s. Supply absorbed radiant power $R$ after subtracting photoelectric heating and mechanical work, collision power $C$ evaluated for zero grain temperature, and gas temperature $T$ in K. With the collision coefficient held fixed, energy balance requires $P=R+C(1-T_d/T)$. Grains warmer than the gas heat it. Both inputs $R,C$ must be nonnegative and vanish in empty cells. Use $C=0$ for $T=0$.

For $T_0$ computed from $R+C$ and $y=T_d/T_0$, the equation becomes $y^s+b y=1$ with $b=C T_0/[(R+C)T]$. Four Halley iterations starting at $1/\max(1,b)$ approximate its unique positive root. The code evaluates $P=(R+C)y^s$ directly when the reverse heat flow exceeds half of $R+C$.

Use `temperature(model, grains, P)` for $T_d$ in K and `emission(model, grains, P, frequency)` for $L_\nu$ in erg/s/Hz. Supply a frequency vector in Hz. These functions replace the final cohort axis of `grains.mass` (g) with a scalar or a frequency axis, respectively. Empty and unheated cells return zero. Sum spectra over phases and cells in the aperture before computing colors. At distance $D$, divide by $4\pi D^2$ for flux density.

## When can the infrared escape?

For a foreground dust column $\Sigma_d$ in g/cm² with the same absorption law, $1-e^{-\tau_\nu}\le\tau_\nu=\Sigma_d\kappa_\nu$. Thus $\Sigma_d$ times `emission_opacity(model, Tdust)` bounds the bolometric fraction absorbed along that ray. With default parameters,

$$
\frac{\int \kappa_\nu L_\nu\,d\nu}{P}
=72.1\left(\frac{T_d}{30\,{\rm K}}\right)^{1.95}
\ {\rm cm^2\,g^{-1}} .
$$

For 50 K emission a column below $5.1\times10^{-4}$ g/cm² absorbs less than 10%. Check $\tau_\nu$ separately for an individual band. The model omits infrared transport, radiation backgrounds and stochastic heating of small grains.

## Comparing with M82

[Roussel et al. (2010, §§2–3)](https://arxiv.org/pdf/1005.1526#page=2) adopted $\kappa_{500}=0.18$ m²/kg, giving `ir_kappa=1.8` cm²/g. Their [Galactic emissivity law (Reach et al. 1995, Eq. 3)](https://arxiv.org/pdf/astro-ph/9504056#page=6) has $\kappa_\nu\propto\nu^2[1+(200\,\mu{\rm m}/\lambda)^6]^{-1/6}$. The default `ir_beta=1.95` matches its 250/500 µm opacity ratio to 0.4%. M82's warm filaments at 30–50 K correspond to monochromatic flux-density ratios of about 8.5–11.1. Extrapolating the power law to shorter wavelengths gives **2–3 times** the bolometric power of the curved law at those temperatures. Agreement in color alone cannot establish the heating rate.

For comparison, integrating [Draine's graphite and silicate opacities](https://www.astro.princeton.edu/~draine/dust/dust.diel.html) for 0.1 µm spheres at 30 K over 5–999 µm gives $P/M_d$ of 8090 and 4390 erg/s/g, respectively, bracketing our default of 6200 erg/s/g. We used `Gra_81.gz` and `suvSil_81.gz` with densities of 2.2 and 3.8 g/cm³.

The inferred halo mass includes substantial tidal material. Inserting Roussel et al.'s whole-galaxy fit of $4.5\times10^6\,M_\odot$, 24 K and 3.9 Mpc into $F_{500}=M_d\kappa_{500}B_{\nu_{500}}/D^2$ gives 15.3 Jy, versus 49.6 Jy reported. This normalization discrepancy remains unexplained. A more direct wind comparison uses the projected surface-brightness profiles of [Leroy et al. (2015, Table 3 and Fig. 13)](https://arxiv.org/pdf/1509.02932#page=15), matching their minor-axis quadrants and angular resolution.
