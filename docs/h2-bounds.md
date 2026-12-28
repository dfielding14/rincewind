# Could a cold cloud form H₂ before it leaves the wind?

A short residence time limits formation. A thick cloud can also intercept
too few ultraviolet photons to destroy most of the molecules forming inside.
The following diagnostic tests both limits without assuming a particular
molecular absorption profile. The wind continues to evolve atomic gas.
For temperature and opacity feedback, follow a [closed reacting sphere](molecular.md).

~~~python
from rincewind.radhydro import h2

n = 4000.                         # H nuclei per cm³ inside the cloud
R = h2.formation(100., 14., 4.e-22)
lo, hi = h2.bounds(2400.*31557600., n, R, column=3.e22, flux=1.e8, ion_max=1.e-4)
print(lo, hi)                     # about 0.0095 and 0.0102
~~~

These are fractions of H **nuclei** paired in molecules, starting at
`f0=0`. The example assumes a closed, uniform sphere, 100 K gas, 14 K
grains, and $4\times10^{-22}$ cm² of projected grain area per H nucleus.
The formation coefficient is half the grain area per nucleus times the
mean thermal speed of an H atom, its [sticking
probability](https://www.aanda.org/articles/aa/pdf/2009/11/aa11302-08.pdf#page=6)
and the supplied catalytic efficiency. The default efficiency of one
assumes that all sticking atoms eventually return in H₂. Test lower
efficiencies. Both bounds are conditional on the chosen $R$.

## Use a wind snapshot

For a wind with one uniform layer per cloud, select occupied, cold phases.
The example imposes a grain temperature of 14 K.

~~~python
import numpy as np
from rincewind.radhydro import h2

q = wind.phases(state)
area = h2.grain_area(q, wind.inputs.medium.grains)
assert len(wind.options.medium.layers) == 1
cell, stream = np.where((q["mass"][:, 1:] > 0.) & (q["temperature"][:, 1:] <= 300.))
phase = cell, stream + 1
n = q["nH"][phase]
column = 2.*q["cloud_radius"][stream, cell]*n
R = h2.formation(q["temperature"][phase], 14., area[phase])
~~~

The area uses the surviving grain populations, including the spread of
sizes in mixed cohorts. Zero area gives zero formation. To use `bounds`,
choose a duration and limits valid throughout it. In a fixed, purely
recombining cloud, take `h = q["fractions"][phase][:, :2]`.
Then `h[:, 1]/h.sum(axis=-1)` supplies `ion_max` even after mixing
with a wind of different composition.
Use the **external scalar** Lyman–Werner photon flux (11.2–13.6 eV) in
photons cm⁻² s⁻¹. For a model with adequate spectral coverage, sum
those groups of `q["flux"][cell, 0]` to estimate the current exterior
field. The cloud phase has already attenuated its field. A single snapshot
cannot bound the subsequent illumination or ionization.

## Derive the limits

For constant density $n$ and $R$, let $f=2n_{\rm H_2}/n$, $p=n_{\rm H^+}/n$
and $a=2Rn$. Formation adds $a(1-p-f)$ to $df/dt$. In the dark, initially
atomic, un-ionized gas reaches $f=1-e^{-at}$.

A sphere of radius $r$ intercepts at most $\pi r^2 F$ primary photons per
second if the external scalar flux is bounded by $F$. It contains
$4\pi r^3 n/3$ nuclei. With diameter column $N=2rn$ and mean yield at most
$y$ breakups per incident photon, the loss rate in $df/dt$ is at most
$3yF/N$. The default $y=1$ allows every primary photon to break a molecule.
A [band-averaged yield](https://arxiv.org/pdf/1404.5042#page=6) near 0.12
can be explored as a conditional assumption.

Let $u=1-e^{-at}$. Then $f_{\rm hi}=f_0(1-u)+u$ and
$f_{\rm lo}=\max(0,f_{\rm hi}-p_{\max}u-3yFu/(aN))$, taking $u/a=t$
when $a=0$. Pass time in seconds. The upper limit ignores destruction.
The lower limit excludes internal photon sources, ionizing light,
secondary reactions, cosmic rays, shocks and mass exchange. The molecule
budget also excludes gas-phase formation. If a substantial fraction could
be molecular, predicting it requires evolving pressure, binding energy,
cooling, ionization and absorption together.
