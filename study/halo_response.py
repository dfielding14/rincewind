"""Reaction rates for a tracer in a prescribed radiation field."""

import numpy as np


def rate_matrix(plasma, atomic_number, temperature, ne, flux):
    """Return Q [s⁻¹] such that dx/dt = Q @ x, ordered from neutral to bare.

    Supply T [K], electron density [cm⁻³] and angle-integrated photon
    flux [cm⁻² s⁻¹ per group]. Leading axes broadcast over parcels.
    Use scipy.linalg.expm(t * Q) @ x for one parcel at fixed conditions.
    See docs/halo-response.md for the interpretation of this experiment.
    """
    if plasma.exchange is not None or plasma.binding[-1] < 0:
        raise ValueError("Use atomic plasma without charge exchange")
    element = np.asarray(plasma.atomic_numbers)[plasma.element]
    selected = element == atomic_number
    if not np.any(selected):
        raise ValueError("Element absent from the plasma")
    T, ne, flux = (np.asarray(a, float) for a in (temperature, ne, flux))
    if flux.shape[-1:] != plasma.photon.shape:
        raise ValueError("Supply one photon flux per energy group")
    if not (np.all(np.isfinite(T) & (T > 0)) and
            np.all(np.isfinite(ne) & (ne >= 0)) and
            np.all(np.isfinite(flux) & (flux >= 0))):
        raise ValueError("Need finite positive T and nonnegative electron density and flux")

    def collision(table):
        values = [np.interp(np.log10(T), plasma.logT, q) for q in table.T[selected]]
        return ne[..., None] * np.stack(values, axis=-1)

    up = collision(plasma.impact) + flux @ (plasma.sigma - plasma.double)[selected].T
    down = collision(plasma.alpha)
    jump = flux @ plasma.double[selected].T
    loss = up + down + jump
    count = loss.shape[-1]
    q = np.arange(count)
    matrix = np.zeros(loss.shape + (count,))
    matrix[..., q, q] = -loss
    matrix[..., q[1:], q[:-1]] = up[..., :-1]
    matrix[..., q[:-1], q[1:]] = down[..., 1:]
    matrix[..., q[2:], q[:-2]] = jump[..., :-2]
    return matrix
