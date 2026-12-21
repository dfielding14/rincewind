# The Fate of Gas Swept Up by Galactic Winds in Cooling Flows

The [ApJL draft](wind.pdf) contains the methods and theoretical predictions.
The two regime diagrams use steady inflows and analytic estimates. Each
column fixes $S=R_{\rm sonic}/R_\star$ at 0.1, 1 or 10. Each row uses a
different slope in $\Lambda=\Lambda_0(T/T_{\rm vir})^\alpha$.

## Reading the figures

* **[Figure 1](figures/shock-regimes.pdf) · [Python](figures/shock_regimes.py)**.
  Does the shock shorten the cooling time ($J<1$)? Is the postshock cooling
  time shorter than the expansion time ($\chi_{\rm fs}<1$)? At the middle
  right dot the shock lengthens the cooling time by 19%, yet the postshock
  cooling time is only 0.53 expansion times. Compare the same shock radius
  and speed down that column.
* **[Figure 2](figures/wind-regimes.pdf) · [Python](figures/wind_regimes.py)**.
  Open circles mark proposed runs. Doubling the nominal wind speed raises
  the power at which the wind cools in one flow time by $2^{6-2\alpha}$.
  The horizontal lines compare the growth of the pressure force and the
  shell weight at fixed radius for two assumed fractions of retained power.
  The net force determines the acceleration at turnaround.

Both scripts call [the steady inflow solver](../rincewind/inflow.py) for
each combination of $S$ and $\alpha$. As in [the simulation driver](../rincewind/bubble.py),
$R_\star=v_{\rm circ}=\mathcal R=\Lambda(T_{\rm vir})=1$ and
$T_{\rm cut}=10^{-1.5}T_{\rm vir}$. The accretion rate changes with slope.

| Row | $\alpha$ | Option for `rincewind.bubble` |
|---|---:|---|
| Top | $-2/3$ | Omit `--alpha` (default) |
| Middle | $0$ | `--alpha 0` |
| Bottom | $+1/2$ | `--alpha 0.5` |

## Reproduce the diagrams

From the repository root, with the [Rincewind environment](../README.md#installation-and-first-runs) installed, run

```sh
uv pip install matplotlib
.venv/bin/python paper/figures/shock_regimes.py
.venv/bin/python paper/figures/wind_regimes.py
```

Each script replaces its PDF in `paper/figures/`. No simulation data are
needed. [figure_style.py](figures/figure_style.py) uses `dbfplot` and LaTeX
to match the draft's Computer Modern text and equations. Without `dbfplot`,
Matplotlib uses its bundled Computer Modern fonts.

## Build the draft

The figure PDFs, AASTeX class, and bibliography style are included.
With TeX Live, BibTeX, and `latexmk` installed, run

```sh
cd paper
latexmk -pdf -outdir=build wind.tex
cp build/wind.pdf .
```
