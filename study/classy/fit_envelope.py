"""Use Hα and the Si II wings once to test a pressure-balanced envelope.

Start with python -m study.classy.fit_envelope. Add --sample to run a
short teaching chain. See ENVELOPE.md for production settings and priors.
"""

import argparse

import numpy as np

from .balmer import Balmer
from .envelope import Envelope, InvalidWind
from .nested import Silicon

# R_drag = R_group / z. This coordinate separates the geometrical size
# from the effective cross section for drag without changing the solver.
PARAMETERS = (
    "log_eta_hot",
    "log_eta_cold",
    "u0",
    "sigma_over_u",
    "log_R_drag_pc",
    "log_exposure",
    "log_Si_fraction",
)
BOUNDS = np.array(
    [
        [-1.5, 0.4],
        [-1.5, 0.4],
        [48.0, 440.0],
        [0.02, 0.72],
        [-1.0, np.log10(27.0)],
        [-4.0, 0.0],
        [-3.0, 0.0],
    ]
)
EXAMPLE = np.array([-0.965, -0.52, 104.0, 0.45, 0.32, -1.713, -1.562])


class JointFit:
    """Combine two independent instruments. 1309 Å is withheld.

    The reconstructed hydrogen and silicon columns share COS photons
    with the wing fluxes. They are available as separate checks.
    """

    def __init__(
        self,
        *,
        full=False,
        log_temp=5.5,
        psi=0.1,
        area=0.03,
        stirred=0.05,
        cold_rate=6.0,
        nfrag=1.0e4,
        energy=1.0,
        gradient=0.0,
        shells=60,
        dv=6.0,
        sub=1,
        order=5,
        optical=None,
        uv=None,
        **wind,
    ):
        self.full = full
        self.temp, self.psi = 10**log_temp, psi
        self.nfrag, self.energy, self.gradient = nfrag, energy, gradient
        wind.setdefault("require_heat", True)
        self.wind = Envelope(shells, area=area, stirred=stirred, cold_rate=cold_rate, **wind)
        self.optical = Balmer(self.wind.edges, **(optical or {}))
        self.uv = Silicon(self.wind.edges, dv=dv, sub=sub, order=order, gradient=True, **(uv or {}))
        self.names = tuple(k for k in PARAMETERS if not (full and k == "log_exposure"))
        self.bounds = np.delete(BOUNDS, 5, axis=0) if full else BOUNDS.copy()

    def launch(self, x):
        h, c, u, s, r, z, ion = np.insert(x, 5, 0.0) if self.full else x
        return dict(
            eta_h=10**h,
            eta_c=10**c,
            u0=u,
            sigma=s * u,
            temp_w=self.temp,
            psi=self.psi,
            radius_pc=10 ** (r + z),
            exposure=10**z,
            energy=self.energy,
        )

    def inputs(self, x):
        p = self.wind.solve(**self.launch(x))
        f = np.minimum(1.0, 10 ** x[-1] * (p["r_kpc"] / 0.54) ** self.gradient)
        return self.wind.spectra(p, self.nfrag, f)

    def predict(self, x):
        cold, warm, si, unused_h = self.inputs(x)
        balmer = self.optical.predict(*cold) + self.optical.predict(*warm)
        return balmer, self.uv.predict(*si)

    def loglike(self, x):
        try:
            ha, si = self.predict(x)
        except InvalidWind:
            return -np.inf
        return self.optical.loglike(ha) + self.uv.loglike(si)

    def batch(self, x):
        return np.array([self.loglike(row) for row in x])

    def report(self, x):
        ha, si = self.predict(x)
        a, b = self.optical, self.uv
        fit = a.nuisance(ha)
        print("Hα 150–300 km/s, including narrow emission, in 1e-16 erg/s/cm²")
        print(f"  model {fit['total'][4:7].sum():.2f}    measured {a.flux[4:7].sum():.2f}")
        print("Mean relative flux in each blue wing")
        for line in (1193, 1526, 1265, 1309):
            use = (b.line == line) & (b.v > -650.0)
            err = np.sqrt(b.covariance(si)[use][:, use].sum()) / use.sum()
            label = "  held out" if line == 1309 else ""
            print(
                f"  {line} Å    model {si[use].mean():.3f}"
                f"    measured {b.flux[use].mean():.3f} ± {err:.3f}{label}"
            )
        _, _, args, h = self.inputs(x)
        cols = b.columns(*args, diameter_NH=h)
        print("True column checks, excluded from the likelihood")
        print(f"  log10 N(H,blue) {np.log10(cols['NH_blue']):.3f}, published 20.07")
        print(f"  log10 N(Si II*) {np.log10(cols['Nstar']):.3f}, published 12.92")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--seed", type=int, default=842)
    parser.add_argument("--save", help="Optional path for a NumPy sampling archive")
    args = parser.parse_args()
    problem = JointFit()
    problem.report(EXAMPLE)
    if args.sample:
        from .chains import run

        fit = run(
            problem.batch, problem.bounds, args.seed, args.steps, ntrain=args.train, nchains=4
        )
        if args.save:
            np.savez_compressed(args.save, **fit)
        for key in ("acceptance", "rhat", "ess_bulk", "ess_tail"):
            print(key, fit[key])
        print("Check convergence with longer chains and separate pilots before inference.")


if __name__ == "__main__":
    main()
