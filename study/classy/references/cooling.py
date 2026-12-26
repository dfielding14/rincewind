"""Export the z=0 Wiersma et al. (2009) cooling tables used in FB22.

Run with Python, h5py and NumPy. The source HDF5 is downloaded if missing.
Logarithmic coordinates have units K and cm^-3. Add the H+He term to
Z/Zsolar times the metals term. Net power per volume is n_H^2 times
this sum, with positive values indicating cooling.
"""

import hashlib
from pathlib import Path
import urllib.request

import h5py
import numpy as np

REV = "a5ca538309267d796578d8c8e9f67dfc87bfcda8"
NAME = "z_0.000.hdf5"
URL = f"https://raw.githubusercontent.com/dfielding14/MultiphaseGalacticWind/{REV}/CoolingTables/{NAME}"
SHA = "02aba3e1a696f415c627eeb24b05bed2c6de7e2137158525fc590e822e5b31f0"


def export(directory):
    path = directory / NAME
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as src:
            data = src.read(5_000_000)
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Source data checksum mismatch")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Source data checksum mismatch")
    with h5py.File(path) as f:
        gas = f["Metal_free"]
        logt = np.log10(gas["Temperature_bins"][:].astype(float))
        logn = np.log10(gas["Hydrogen_density_bins"][:].astype(float))
        # Use the same helium mass fraction as the public FB22 code.
        assert np.isclose(gas["Helium_mass_fraction_bins"][-3], 0.278)
        hhe = gas["Net_Cooling"][-3]
        metal = f["Total_Metals/Net_cooling"][:]
    assert logn[-1] == 0.0
    assert metal.shape == hhe.shape == (len(logt), len(logn))
    np.savez_compressed(directory / "cooling.npz", logt=logt, logn=logn, hhe=hhe, metal=metal)
    np.savetxt(
        directory / "cooling.csv",
        np.column_stack((logt, hhe[:, -1], metal[:, -1])),
        fmt=["%.10f", "%.9e", "%.9e"],
        delimiter=",",
        header="log10_T_K,HHe_erg_cm3_s,metals_erg_cm3_s",
    )


if __name__ == "__main__":
    export(Path(__file__).resolve().parent)
