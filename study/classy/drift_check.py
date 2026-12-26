"""Minimum 1193 Å wing flux from a short, freely drifting CLASSY wind.

Requires only study.classy and the cooling table. See DRIFT.md for
the inequalities. The profile uses alternating shell faces and centers.
"""
import numpy as np
from scipy.special import wofz

from .drift import release
from .envelope import HOST, MSYR, MH, PC, load_hosts
from .nested import aperture, HERE, C, LINES, Z_HA
from .nested_check import RATE


def silicon_limit(wind, *, alt=False, damping=True):
    """Return the observed mean and a lower bound on the model mean.

    At each COS wavelength maximize the optical depth of every shell
    independently. Use all warm and cold silicon for every transition.
    The path and velocity averages then give a lower bound by Jensen.
    """
    p = wind["profile"]
    radii = p["radius_pc"]
    if radii.size < 3 or radii.size % 2 == 0:
        raise ValueError("Use an odd number of sample radii, including both faces")
    filename = "nested_cos_alt.npz" if alt else "nested_cos.npz"
    with np.load(HERE / "data" / filename) as data:
        bins = np.flatnonzero((data["line"] == 1193) & (data["v"] > -650))
        observed = data["flux"][bins].mean()
        lsf = float(data["lsf_sigma"])
        offset = C * np.log((1 + Z_HA) / (1 + data["z"]))
        wave = np.split(data["wave"], np.cumsum(data["count"])[:-1])
    if wind["distance_pc"] == 0:
        return observed, 1.0

    edges = radii[::2]
    r = PC * radii[1::2]
    w, path, _ = aperture(edges / 1000.0, "nuv", 1)
    length = PC * np.diff(edges) * (w @ path)
    rate = MSYR * load_hosts()[HOST]["sfr"]
    lower = []
    for j in bins:
        tau = np.zeros_like(wave[j])
        for i, temperature in ((1, p["temp_w"]), (2, 1.0e4)):
            mass = p["mass"][i, 1::2] * rate
            speed = p["speed"][i, 1::2]
            scatter = p["variance"][i - 1, 1::2]
            abundance = p["metal"][i, 1::2] * 3.24e-5
            # Mean volume density fixed by continuity, including filling.
            density = mass / (4 * np.pi * r**2 * speed * 1.0e5 * MH)
            column = density * length * abundance
            b = np.sqrt(2.43**2 * temperature / 1.0e4 + 2 * (scatter + lsf**2))
            for wavelength, strength, _ in LINES[1193]:
                v = C * np.log(wave[j] / wavelength) - offset
                center = np.clip(v, -speed[:, None], 0.0)
                peak = 1.497364e-15 * strength * wavelength * column / b
                delta = (v - center) / b[:, None]
                if damping:
                    gamma = 1.0e-4 * RATE[wavelength] * wavelength / (4 * np.pi)
                    profile = wofz(delta + 1j * gamma / b[:, None]).real
                else:
                    profile = np.exp(-(delta**2))
                tau += peak @ profile
        lower.append(np.exp(-tau).mean())
    return observed, np.mean(lower)


if __name__ == "__main__":
    print("Inner coefficient    H-alpha ceiling    Measured 1193 flux    Minimum wind flux")
    for area in (1 / 3, 0.03, 0.0):
        wind = release(area=area, heat=False, samples=481)
        observed, lower = silicon_limit(wind)
        print(f"{area:17.3f}    {wind['upper_41']:15.4f}    {observed:18.4f}    {lower:17.4f}")
