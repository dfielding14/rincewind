"""How much of the light from a star cluster escapes its cloud-bearing wind?"""

import numpy as np

from rincewind import radhydro
from rincewind.cascade import Cascade
from rincewind.cloud_laws import MixingParcel
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.geometry import Flared
from rincewind.radiation import spectra
from rincewind.radiation.atoms import K_B

pc, year, Msun = 3.085677581e18, 3.15576e7, 1.98847e33
R = 5*pc


def cluster(law="fb22", cells=24, layers=2, *, response=None):
    """One lobe. All three source rates refer to this lobe alone."""
    bands = spectra.groups(2)
    net = radhydro.hydrogen(bands)
    stars = spectra.blackbody(bands, 40000., 1.e47)

    # Clouds.temperature is P/rho. Inject neutral hydrogen at 10,000 K.
    cold = Clouds(mdot=5.e-5*Msun/year, velocity=30.e5, mass=.1*Msun,
                  temperature=K_B*1.e4*net.nuclei[0], law=law)
    medium = radhydro.Medium(clouds=cold, layers=layers, wake=Wake(),
                             turbulence=Cascade(fraction=.1, length=R/5, mixing=.2),
                             implicit=True, cloud_trace=1.e-8, response=response)

    edges = np.linspace(0., 4*R, cells+1)
    wind = radhydro.Wind(edges, R, net, mass=2.e-4*Msun/year, power=2.e37,
                         photons=stars, medium=medium, geometry=Flared(R, 2*R, omega=1.),
                         tube=12, tube_faces=(.5*R, .75*R))
    state = wind.initial(nH=.1, temperature=1.e6)
    return wind, wind.advance(state, 2.e4*year)


def main():
    wind, state = cluster(law=MixingParcel(stretch=1.))
    external, emitted, absorbed, escaped = np.asarray(state.photons).sum(axis=1)
    q = wind.phases(state)
    mass = q["mass"][:, 1:].sum()/Msun
    print(f"Cold mass still in the lobe after injecting 1 Msun = {mass:.4f} Msun")
    print(f"Peak cloud volume fraction = {state.medium.peak_filling:.4%}")
    print(f"Escaping fraction of ionizing photons = {escaped/(external+emitted):.3%}")
    print(f"Energy error / supply = {wind.residuals(state)['energy']/state.source[2]:.2g}")


if __name__ == "__main__":
    main()
