"""Figure 2. Cooling at launch and the growth of pressure and weight at fixed radius."""

import numpy as np

from figure_style import regime_panels, save_figure, slopes, sonic_ratios
from rincewind.inflow import sonic_flow
from rincewind.physics import Cooling, GAMMA

# Rincewind uses T = P/rho. All three laws agree at T_vir.
R_star = 1.0
v_circ = 1.0
R_t = 100 * R_star
T_vir = v_circ**2 / 2
T_cut = 10**(-1.5) * T_vir
Lambda_0 = 1.0

# Proposed wind speeds and powers in units of v_circ and Mdot_cf v_circ^2.
speeds = [2, 4, 8]
powers = [0.1, 0.3, 1, 3, 10, 30]
run_speed, run_power = np.meshgrid(speeds, powers)

# At the edge of a freely expanding thermal source, the adiabatic wind is sonic.
v_w = np.geomspace(1.5, 11, 600) * v_circ
v_star = v_w / 2
T_star = v_star**2 / GAMMA
t_flow = R_star / v_star

# A test particle just escapes if its specific kinetic energy equals -Phi.
phi_star = v_circ**2 * (np.log(R_star / R_t) - 1)
v_escape = np.sqrt(-2 * phi_star)

# At fixed radius the pressure force grows as fast as the shell weight
# when 2 f_b Edot_w = Mdot_sh v_circ^2. Here we assume Mdot_sh = Mdot_cf.
E_full = 1 / (2 * 1.0)
E_tenth = 1 / (2 * 0.1)

fig, axes = regime_panels()
for row, alpha in zip(axes, slopes):
    cooling = Cooling.power_law(Lambda_0 / T_vir**alpha, alpha, T_cut)

    # Solve t_cool = t_flow for density. Convert that density to a mass
    # flux and a wind power. At larger power the denser wind cools faster.
    rho_cool = T_star / ((GAMMA - 1) * cooling(T_star) * t_flow)
    Mdot_cool = 4 * np.pi * R_star**2 * rho_cool * v_star
    Edot_cool = 0.5 * Mdot_cool * v_w**2

    for ax, S in zip(row, sonic_ratios):
        # Changing the cooling law also changes the accretion rate at fixed S.
        _, _, Mdot_cf = sonic_flow(0.05 * R_star, R_t, v_circ, S * R_star, cooling)
        E_cool = Edot_cool / (Mdot_cf * v_circ**2)

        ax.set(xscale="log", yscale="log", xlim=(1.5, 11), ylim=(0.055, 65))
        ax.set_xticks([2, 3, 4, 6, 8, 10])
        ax.set_yticks(powers)
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")

        ax.set_facecolor("#edf5f3")
        ax.fill_between(v_w / v_circ, E_cool, 65, where=E_cool < 65, interpolate=True,
                        color="#efb7a6", lw=0)
        ax.plot(v_w / v_circ, E_cool, color="#903d2a", lw=1.3)
        ax.axhspan(0.055, E_full, color="#adbacc", alpha=0.55, lw=0)
        ax.axhline(E_full, color="#203448", lw=1.15)
        ax.axhline(E_tenth, color="#203448", ls="--", lw=0.95)
        ax.axvline(v_escape / v_circ, color="#536473", ls=":", lw=1.15)
        ax.scatter(run_speed, run_power, s=12, edgecolors="#203448", facecolors="white",
                   lw=0.85, zorder=4, label="Proposed runs")

label = dict(ha="center", va="center", fontsize=7.15)
axes[0, 0].text(5.95, 17.3, "Slow cooling", color="#006c74", **label)
axes[0, 2].text(2.24, 17.3, "Fast cooling", color="#803324", **label)
axes[1, 0].text(5.8, 0.17, r"$\dot F_b < \dot F_{\rm g}$", color="#203448", **label)
axes[1, 2].text(2.51, 1.91, r"$\chi_\star=1$", rotation=54, color="#903d2a", **label)
axes[0, 1].legend(loc="center right", bbox_to_anchor=(0.955, 0.815),
                  frameon=True, facecolor="white", edgecolor="none",
                  borderaxespad=0, borderpad=0.3, handlelength=1, handletextpad=0.4, fontsize=7.0)
for power, text in [(E_full, r"$f_b=1$"), (E_tenth, r"$f_b=0.1$")]:
    axes[0, 0].annotate(text, (5.9, power), (0, 2.5), textcoords="offset points",
                        ha="center", color="#203448", fontsize=7.3)

axes[1, 0].set_ylabel(r"Wind power  $\mathcal{E}=\dot E_{\rm w}/(\dot M_{\rm cf}\,v_{\rm circ}^2)$")
fig.supxlabel(r"Nominal wind speed  $\mathcal{V}=v_{\rm w}/v_{\rm circ}$",
              x=0.52, y=0.011, fontsize=10)
save_figure(fig, "wind-regimes.pdf")
