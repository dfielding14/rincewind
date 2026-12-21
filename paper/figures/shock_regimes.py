"""Figure 1. How quickly does gas cool immediately behind the forward shock?"""

import numpy as np
from scipy.optimize import brentq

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


def shock_ratios(flow, radius, speed, alpha):
    """Evaluate the adiabatic jump in gas still on the hot inflow branch."""
    rho, v_r, pressure = flow(radius).T
    T_pre = pressure / rho
    sound_speed = np.sqrt(GAMMA * T_pre)
    mach = (speed - v_r) / sound_speed  # v_r is negative in the inflow

    M = np.ma.masked_less_equal(mach, 1)
    C = 4 * M**2 / (M**2 + 3)  # density jump
    p = (5 * M**2 - 1) / 4     # pressure jump

    # T jumps by p/C. The energy density rises by p and the loss rate
    # by C^2 (p/C)^alpha. Only their ratio determines the jump in cooling time.
    J = p**(1 - alpha) * C**(alpha - 2)
    Lambda_pre = Lambda_0 * (T_pre / T_vir)**alpha
    t_cool_pre = pressure / ((GAMMA - 1) * rho**2 * Lambda_pre)
    t_cool_post = J * t_cool_pre
    chi_fs = t_cool_post / (radius / speed)
    return mach, J, chi_fs


fig, axes = regime_panels()
for row, alpha in zip(axes, slopes):
    # Cooling.power_law takes the coefficient of T^alpha, not Lambda(T_vir).
    cooling = Cooling.power_law(Lambda_0 / T_vir**alpha, alpha, T_cut)
    for ax, S in zip(row, sonic_ratios):
        flow, _, _ = sonic_flow(0.05 * R_star, R_t, v_circ, S * R_star, cooling)

        # Leave already cold gas out of the hot-gas comparison.
        def temperature_above_threshold(r):
            rho, _, pressure = flow(r)
            return pressure / rho - 1.5 * T_cut

        R_min = R_star
        if temperature_above_threshold(R_star) < 0:
            R_min = brentq(temperature_above_threshold, R_star, R_t)
            ax.axvspan(1, R_min / R_star, color="#ded4ef", lw=0)

        # Try each speed at every radius. No bubble trajectory is assumed.
        radius = np.geomspace(R_min, R_t, 901)
        speed = np.linspace(0.08, 2.8, 681) * v_circ
        mach, J, chi = shock_ratios(flow, radius, speed[:, None], alpha)
        x, y = radius / R_star, speed / v_circ

        ax.set_facecolor("#ffe2b5")  # slow cooling
        ax.contourf(x, y, chi, levels=[0, 1], colors=["#9cdbdb"])
        ax.contourf(x, y, mach, levels=[0, 1], colors=["#e9edf1"])
        ax.contour(x, y, mach, levels=[1], colors="#536473", linewidths=0.9)
        if chi.min() < 1 < chi.max():
            ax.contour(x, y, chi, levels=[1], colors="#006c74", linewidths=1.25)
        if J.min() < 1 < J.max():
            ax.contour(x, y, J, levels=[1], colors="#80451c", linewidths=1, linestyles="--")

        # The same imposed radius and speed correspond to different Mach numbers.
        _, _, chi_dot = shock_ratios(flow, 5 * R_star, v_circ, alpha)
        ax.plot(5, 1, "o", color="#203448", markeredgecolor="white", markersize=5)
        value = rf"$\chi_{{\rm fs}}={chi_dot:.2f}$" if S == 0.1 else rf"${chi_dot:.2f}$"
        ax.annotate(value, (5, 1), (0, 5),
                    textcoords="offset points", ha="center", color="#203448", fontsize=7.3)

        ax.set(xscale="log", xlim=(1, 100), ylim=(0.08, 2.8))
        ax.set_xticks([1, 3, 10, 30, 100])
        ax.set_yticks([0.5, 1, 1.5, 2, 2.5])
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter("{x:g}")

# Label each region once. The same colors and lines apply to all nine panels.
label = dict(ha="center", va="center", fontsize=8)
axes[0, 0].text(10, 2.07, r"Slow cooling  $\chi_{\rm fs}>1$", color="#80451c", **label)
axes[0, 0].text(10, 0.40, "No forward shock", color="#536473", **label)
axes[0, 2].text(1.93, 1.44, "Cold inflow", rotation=90, color="#553e78", **label)
axes[1, 0].text(9, 2.47, r"$J=1$", color="#80451c", **label)
axes[2, 2].text(7.45, 0.50, r"Fast cooling  $\chi_{\rm fs}<1$", color="#006c74", **label)
axes[2, 2].text(20.5, 1.49, r"$\chi_{\rm fs}=1$", rotation=-52, color="#006c74", **label)
axes[1, 0].set_ylabel(r"Shock speed  $V_{\rm fs}/v_{\rm circ}$")
fig.supxlabel(r"Forward shock radius  $R_{\rm fs}/R_\star$", x=0.52, y=0.011, fontsize=10)
save_figure(fig, "shock-regimes.pdf")
