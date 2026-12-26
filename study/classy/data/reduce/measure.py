"""Measure blue-wing deficits in the public CLASSY coadds. See DATA.md."""
from pathlib import Path
import csv

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
C = 299792.458
# Xu et al. (2022) Table 6 redshift, Berg et al. (2022, journal) Table 3 MW FWHM.
TARGETS = {
    "J0021+0052": (0.09839, 42),
    "J0036-3333": (0.02060, 128),
    "J0823+2806": (0.04730, 67),
    "J1144+4012": (0.12695, 112),
    "J1416+1223": (0.12316, 46),
}
# Vacuum wavelengths, oscillator strengths, blue and red sidebands (km/s).
# Xu et al. (2022) Table 1 with the 1260 f-value corrected from NIST.
LINES = {
    "SiII1190": (1190.42, 0.277, (-1390, -770), (1250, 1430)),
    "SiII1193": (1193.29, 0.575, (-2100, -1480), (530, 710)),
    "SiII1260": (1260.42, 1.22, (-1260, -850), (550, 760)),
    "SiII1304": (1304.37, 0.0928, (-1600, -1300), (520, 860)),
    "SiII1526": (1526.71, 0.133, (-1600, -680), (460, 840)),
    "SiIV1393": (1393.76, 0.513, (-1310, -860), (480, 820)),
    "SiIV1402": (1402.77, 0.255, (-1310, -860), (480, 820)),
}
# Extra MW exclusions beyond the REST HR MASK. Also drop MW Ly-alpha +/-8 A.
FOREGROUND = np.array(
    [
        1238.82,
        1242.80,
        1259.52,
        1335.71,
        1347.24,
        1370.13,
        1393.76,
        1402.77,
        1414.40,
        1454.84,
        1467.26,
        1560.31,
        1656.93,
        1709.60,
        1741.55,
        1751.92,
    ]
)
PRIMARY = (-400, -200)
OFFCENTER = (-420, -300)
BOUND_LINES = ("SiII1193", "SiII1526")
NTRIAL = len(TARGETS) * len(BOUND_LINES)


def hr(target):
    """Use the rest extension to retain correctly placed foreground masks."""
    z, _ = TARGETS[target]
    with fits.open(HERE / (target.lower() + ".fits")) as hdus:
        tab = hdus["REST HR COADDED + GAL CORR"].data
        w, f, e, ok = [
            np.array(tab[k], dtype=float) for k in ("WAVE", "FLUX DENSITY", "ERROR", "MASK")
        ]
        obs = w * (1 + hdus[0].header["Z"])
    ok = (ok == 1) & (e > 0) & np.isfinite(f) & np.isfinite(e)
    for l in FOREGROUND:
        # For J1144 only, Cl I 1347, in the red sideband, cannot mimic
        # blue absorption. The 1193 red band is moved past this line.
        width = 100 if l == 1347.24 and target == "J1144+4012" else 250
        ok &= abs(obs - l) > width / C * l
    ok &= abs(obs - 1215.67) > 8
    return obs / (1 + z), f, e, ok


def noise_factors(target, data, wave):
    """MAD of normalized adjacent-block differences near each line."""
    w, f, e, ok = data
    ok = ok & (np.abs(w - wave) < 90)
    for l in [1176, 1192, 1206, 1216, 1260, 1303, 1334, 1394, 1403, 1527, 1549]:
        ok &= np.abs(w - l) > (15 if l == 1216 else 6)
    results = []
    for n in [4, 12, 36, 64, 100]:

        def block(a):
            return a[: (len(a) // n) * n].reshape(-1, n)

        use = block(ok).all(axis=1)
        pair = use[1:] & use[:-1]
        s2 = np.sum(block(e) ** 2, axis=1)
        d = np.diff(block(f).sum(axis=1))[pair] / np.sqrt(s2[:-1] + s2[1:])[pair]
        beta = np.median(abs(d)) / ndtri(0.75)
        if not (np.isfinite(beta) and len(d) > 10):
            raise ValueError(f"Insufficient noise diagnostic for {target}, {wave}")
        results.append(dict(target=target, wave=wave, npix=n, n_pairs=len(d), beta=beta))
    return results


def read_templates():
    """Only SSP grid files pinned by fetch.sh. Add a featureless shape."""
    paths = sorted((HERE / "templates").glob("*.dat"))
    if len(paths) != 40:
        raise ValueError("Expected 40 SSPs, run bash fetch.sh")
    files = [np.loadtxt(p, skiprows=1).T for p in paths]
    w = files[0][0]
    assert all(np.array_equal(w, wi) for wi, f in files)
    return (
        w,
        np.array([f / np.median(f) for wi, f in files] + [np.ones(w.size)]),
        [p.stem for p in paths] + ["00FLAT"],
    )


def make_shapes(wave, sps):
    """Evaluate the stellar grid with a range of registrations and widths."""
    w, f, names = sps
    v = np.arange(-3600, 2001, 10)
    raw = np.array([np.interp(wave * (1 + v / C), w, y) for y in f])
    models, meta = [], []
    for sigma in (0, 50, 100):
        smooth = gaussian_filter1d(raw, sigma / 10.0, axis=1) if sigma else raw
        for offset in range(-80, 81, 20):
            models.append(np.roll(smooth, offset // 10, axis=1))
            meta.extend([(name, sigma, offset) for name in names])
    return v, np.vstack(models), meta


def template_mean(shapes, pix):
    v, y, _ = shapes
    # Exact mean of the linear interpolant on the COS samples.
    q = (pix - v[0]) / (v[1] - v[0])
    i = q.astype(int)
    t = q - i
    assert i.min() >= 0 and i.max() + 1 < len(v)
    wt = np.bincount(i, weights=1 - t, minlength=len(v))
    wt += np.bincount(i + 1, weights=t, minlength=len(v))
    return y @ (wt / len(pix))


def upper_ratio(y, c, sy, sc, z):
    """One-sided Gaussian Fieller bound for an independent flux ratio."""
    if c <= z * sc or c <= 0:
        return np.inf
    a = c * c - (z * sc) ** 2
    return max(0.0, (c * y + z * np.sqrt(sy**2 * a + (sc * y) ** 2)) / a)


def measurements(target, data, shapes, line, beta):
    w, f, e, good = data
    wave, osc, blue, red = LINES[line]
    if target == "J0021+0052" and line == "SiII1193":
        blue = (-2810, -2310)  # nominal blue sideband hits MW O I airglow
    if target == "J1144+4012" and line == "SiII1193":
        red = (660, 810)  # past possible MW Cl I 1347 at +549 km/s
    v = C * (w / wave - 1)

    def stats(a, b):
        use = (v >= a) & (v < b)
        pix = use & good
        frac = pix.sum() / max(1, use.sum())
        n = pix.sum()
        if n == 0:
            return frac, np.nan, np.nan, np.nan, None
        return (
            frac,
            v[pix].mean(),
            f[pix].mean(),
            np.linalg.norm(e[pix]) / n,
            template_mean(shapes, v[pix]),
        )

    bg, bv, bf, be, bm = stats(*blue)
    rg, rv, rf, re, rm = stats(*red)
    reference = dict(
        target=target,
        line=line,
        blue_lo=blue[0],
        blue_hi=blue[1],
        red_lo=red[0],
        red_hi=red[1],
        blue_good=bg,
        red_good=rg,
        blue_mean_v=bv,
        red_mean_v=rv,
        blue_flux=bf,
        red_flux=rf,
        blue_err=be,
        red_err=re,
        beta=beta,
    )
    valid_ref = (
        bg * (blue[1] - blue[0]) >= 100 and rg * (red[1] - red[0]) >= 100 and bf > 0 and rf > 0
    )
    primary, profile = [], []
    checks = [
        PRIMARY,
        OFFCENTER,
        (-450, -250),
        (-500, -300),
        (200, 400),
        (300, 420),
        (300, 500),
    ]
    windows = checks + [(i, i + 80) for i in range(-800, 400, 80)]
    for a, b in windows:
        fg, vm, flux, err, model = stats(a, b)
        ok = fg == 1 and valid_ref
        out = dict(
            target=target,
            line=line,
            v_lo=a,
            v_hi=b,
            v_mean=vm,
            good_frac=fg,
            flag="ok" if ok else ("reference" if not valid_ref else "foreground_or_gap"),
        )
        if valid_ref and fg > 0:
            u = (vm - bv) / (rv - bv)
            fc = bf * (1 - u) + rf * u
            ec = np.hypot(be * (1 - u), re * u)
            shape_ratio = model / (bm * (1 - u) + rm * u)
            ssp = shapes[-1][np.argmin(shape_ratio)]
            minshape = shape_ratio.min()
            ratio = flux / fc
            out.update(
                flux_norm=ratio,
                depth=1 - ratio,
                err_flux=beta * err / fc,
                err_cont=beta * abs(ratio) * ec / fc,
                shape_min=minshape,
                shape_max=shape_ratio.max(),
                worst_ssp=ssp[0],
                sigma=ssp[1],
                offset=ssp[2],
            )
            if ok and line in BOUND_LINES and (a, b) in (PRIMARY, OFFCENTER):
                r95 = upper_ratio(flux, fc, beta * err, beta * ec, ndtri(0.95))
                rfw = upper_ratio(flux, fc, beta * err, beta * ec, ndtri(1 - 0.05 / NTRIAL))
                out.update(
                    depth95=max(0.0, 1 - r95 / minshape),
                    depth95_lowcont=max(0.0, 1 - r95 / (0.9 * minshape)),
                )
                if (a, b) == PRIMARY:
                    out.update(depth95_simultaneous=max(0.0, 1 - rfw / (0.9 * minshape)))
                    # Repeat with each anchor separately to check that one
                    # elevated sideband alone cannot create the deficit.
                    for tag, cf, ce, cm in (("blue", bf, be, bm), ("red", rf, re, rm)):
                        rr = upper_ratio(flux, cf, beta * err, beta * ce, ndtri(1 - 0.05 / NTRIAL))
                        out["check_" + tag + "_only"] = max(
                            0.0, 1 - rr / (0.9 * np.min(model / cm))
                        )
        if line in BOUND_LINES and (a, b) == PRIMARY:
            primary.append(out)
        profile.append(out)
    return primary, profile, reference


def write(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with (HERE / path).open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    sps = read_templates()
    data = {target: hr(target) for target in TARGETS}
    primary, profile, reference, noise = [], [], [], []
    for line, (wave, *_) in LINES.items():
        shapes = make_shapes(wave, sps)
        for target, d in data.items():
            nf = noise_factors(target, d, wave)
            beta = max(1.0, max(x["beta"] for x in nf))
            p, r, c = measurements(target, d, shapes, line, beta)
            primary.extend(p)
            profile.extend(r)
            reference.append(c)
            noise.extend(nf)
    write("bounds.csv", primary)
    write("profiles.csv", profile)
    write("continuum.csv", reference)
    write("noise.csv", noise)


if __name__ == "__main__":
    main()
