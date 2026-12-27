"""Tabulate CHIANTI 11.0.2 low-density oxygen rates (NumPy and SciPy).

Use `python build_oxygen_rates.py oxygen_rates.txt` or provide --raw with
the 25 input files in a flat directory. The checksum pins their contents.
See https://www.chiantidatabase.org/referencing.html for attribution.
"""

import argparse
import hashlib
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
from scipy.interpolate import CubicSpline


BASE = "https://sohoftp.nascom.nasa.gov/solarsoft/packages/chianti/dbase/o/"
SOURCE_HASH = "2be2eb516bbb6224254e5e2a095d7fdaa026a9e38563b9e17570173d2825744d"
# Keep the constants used in CHIANTI's ioniz_rate.pro and descale_all.pro.
KB_EV = 8.617343e-5


def load_inputs(raw=None):
    stages = dict(diparams=range(1, 9), easplups=(5, 6), rrparams=range(2, 10),
                  drparams=range(2, 9))
    names = sorted(f"o_{s}.{k}" for k, ids in stages.items() for s in ids)
    files = {}
    for name in names:
        if raw is None:
            time.sleep(0.5)
            with urlopen(BASE + name.split(".")[0] + "/" + name, timeout=30) as f:
                files[name] = f.read(2048)
        else:
            files[name] = (Path(raw) / name).read_bytes()
    if hashlib.sha256(b"".join(files.values())).hexdigest() != SOURCE_HASH:
        raise ValueError("Oxygen data differ from the pinned CHIANTI 11.0.2 files")
    records = {}
    for name, content in files.items():
        rows = []
        for line in content.splitlines():
            if line.strip() == b"-1":
                break
            rows.append(np.asarray(line.split(), float))
        records[name] = rows
    return records


def quadrature(order=24):
    """Nodes and weights for exp(-x) dx, x = (E - threshold)/(kT)."""
    edges = np.array([0, 0.001, 0.01, 0.05, 0.2, 0.5, 1, 2, 4, 8, 16, 32, 64])
    node, weight = np.polynomial.legendre.leggauss(order)
    half = np.diff(edges)[:, None] / 2
    x = edges[:-1, None] + half * (1 + node)
    return x.ravel(), (half * weight * np.exp(-x)).ravel()


def log_ionization(t, stage, data, rule):
    """ln(DI + EA), including each separate ionization threshold."""
    header, *di = data[f"o_{stage}.diparams"]
    _, _, _, n, nea = map(int, header)
    x, w = rule
    speed = 5.287e13 * np.sqrt(1.380626e-16 * t)
    terms = []
    for j in range(n):
        c, *knots = di[2*j]
        threshold, *values = di[2*j + 1]
        h = threshold / (KB_EV * t)
        v = x / h[:, None]  # E/threshold - 1
        b = 1 - np.log(c) / np.log(v + c)
        scaled = CubicSpline(knots, values, bc_type="natural")(b)
        # (x+h) sigma(E) = 1e-14 h (1+ln(E/threshold)) scaled / threshold^2
        integ = ((1 + np.log1p(v)) * scaled) @ w
        terms.append(np.log(1e-14 * speed * h * integ / threshold**2) - h)
    if nea:
        for j, row in enumerate(data[f"o_{stage}.easplups"]):
            _, _, _, _, kind, _, ryd, c, *values = row
            assert kind == 1  # Burgess-Tully type for both O V and O VI
            y = t / (1.57888e5 * ryd)
            b = 1 - np.log(c) / np.log(y + c)
            spline = CubicSpline(np.linspace(0, 1, len(values)), values, bc_type="natural")
            upsilon = spline(b) * np.log(y + np.e)
            factor = di[-1][0 if nea == 1 else j]
            a = 8.63e-6 * factor * upsilon / np.sqrt(t)
            terms.append(np.log(a) - 13.6056981 * ryd / (KB_EV * t))
    return np.logaddexp.reduce(terms, axis=0)


def recombination(t, stage, data):
    """Badnell ground-state RR + zero-density DR, in cm^3/s."""
    (kind,), params = data[f"o_{stage}.rrparams"]
    _, _, _, a, b, t0, t1, *extra = params
    if kind == 2:
        c, t2 = extra
        b = b + c * np.exp(-t2 / t)
    u = np.sqrt(t / t0)
    rr = a / (u * (1 + u)**(1 - b) * (1 + np.sqrt(t / t1))**(1 + b))
    if stage == 9:  # bare nucleus
        return rr
    _, energy, strength = data[f"o_{stage}.drparams"]
    dr = t**(-1.5) * (np.exp(-energy[2:] / t[:, None]) @ strength[2:])
    return rr + dr


def log_rates(logt, data, rule=None):
    t = 10.0**np.atleast_1d(logt)
    if rule is None:
        rule = quadrature()
    up = [log_ionization(t, s, data, rule) / np.log(10) for s in range(1, 9)]
    down = [np.log10(recombination(t, s, data)) for s in range(2, 10)]
    return np.column_stack(up + down)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    data = load_inputs(args.raw)
    grid = np.linspace(3, 8.5, 276)
    values = log_rates(grid, data)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite log rate")
    header = """CHIANTI 11.0.2 low-density, nonrelativistic Maxwellian oxygen coefficients.
Dere et al. (1997, 2023), Dufresne et al. (2024), Dere (2007), Fogle et al. (2008),
Badnell (2006, ApJS 167, 334) and the Badnell et al. (2003) DR project.
RR and DR fits above 1e7 q^2 K are extrapolations. Use caution above 1e8 K.
Cq = direct + excitation-autoionization from charge q to q+1.
Aq = radiative + dielectronic recombination from charge q to q-1.
All columns are log10. T is in K. Rate coefficients are in cm^3 s^-1.
T C0 C1 C2 C3 C4 C5 C6 C7 A1 A2 A3 A4 A5 A6 A7 A8"""
    np.savetxt(args.output, np.column_stack([grid, values]), header=header,
               fmt=["%.2f"] + ["%.9f"] * 16)


if __name__ == "__main__":
    main()
