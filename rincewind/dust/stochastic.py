"""Infrared emission by grains heated by Poisson events. See docs/small-grains.md."""

import numpy as np

from ..radiation.atoms import K_B

H = 6.62607015e-27   # erg s
C = 2.99792458e10    # cm/s


def _vector(x):
    x = np.atleast_1d(np.asarray(x, float))
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError("Expected a nonnegative finite vector")
    return x


def _crossings(grid, deposit, rate):
    """Distribute jumps starting at grid[0] over linear basis functions."""
    edge = grid - grid[0]
    width = np.diff(grid)
    step = np.minimum(deposit, edge[-1])
    k = np.searchsorted(edge[1:], step)
    # A wholly crossed interval contributes equally to both endpoints.
    ends = np.bincount(k, weights=rate, minlength=grid.size)
    half = np.cumsum(ends[:0:-1])[::-1] * width/2
    heat = np.r_[half, 0.] + np.r_[0., half]
    # Integrate the two basis functions over the partly crossed last interval.
    dx = step - edge[k]
    right = .5*dx / width[k]
    heat[:-1] += np.bincount(k, weights=rate*dx*(1 - right), minlength=width.size)
    heat[1:] += np.bincount(k, weights=rate*dx*right, minlength=width.size)
    return heat


def probability(energy, cooling, deposit, rate, *, tolerance=1.e-8):
    """Stationary probabilities on a grain energy grid [erg].

    Supply radiated power [erg/s] at each grid point, beginning at (0, 0).
    Independent hits deposit energies [erg] at rates [1/s per grain].
    Cooling is continuous. Raise if the top boundary loses more than
    `tolerance` of the deposited power. Refine the grid to check colors.
    """
    E, L, h, r = map(_vector, (energy, cooling, deposit, rate))
    if (E.shape != L.shape or E.size < 2 or E[0] != 0 or L[0] != 0
            or np.any(np.diff(E) <= 0) or np.any(L[1:] <= 0)):
        raise ValueError("Need increasing energies from zero and positive excited-state cooling")
    if h.shape != r.shape or np.any(h == 0) or not 0 < tolerance < 1:
        raise ValueError("Need a positive deposit per rate and 0 < tolerance < 1")

    p = np.zeros_like(E)
    incoming = np.zeros_like(E)
    for i in range(E.size - 1):
        heat = _crossings(E[i:], h, r)
        if heat[0] >= L[i]:
            # Start at the highest state that cannot cool effectively on this grid.
            p.fill(0.)
            incoming.fill(0.)
            p[i] = 1.
            heat[1] += heat[0] - L[i]
        else:
            p[i] = incoming[i] / (L[i] - heat[0])
        if p[i] > 1.e100:
            incoming /= p[i]
            p /= p[i]
        incoming[i+1:] += p[i]*heat[1:]
    p[-1] = incoming[-1] / L[-1]
    p /= p.sum()
    if not np.isclose(p @ L, h @ r, rtol=tolerance, atol=0):
        raise ValueError("Grain energy grid loses heating power. Increase its upper limit")
    return p


def _stationary(rates, states):
    """Eliminate levels from the top down using nonnegative transition rates."""
    for k in range(len(rates) - 1, 0, -1):
        # Cooling moves down at most one energy interval. Eliminate paths
        # through k by routing their incoming rates to the remaining exits.
        lower = max(0, (k // states - 1) * states)
        exits = rates[lower:k, k]
        loss = exits.sum()
        if loss <= 0:
            raise ValueError("All grain states must be able to reach state zero")
        rates[k, k] = loss
        rates[lower:k, :k] += np.outer(exits / loss, rates[k, :k])
    p = np.ones(len(rates))
    for k in range(1, len(p)):
        p[k] = (rates[k, :k] @ p[:k]) / rates[k, k]
        if p[k] > 1.e100:
            p[:k+1] /= p[k]
    return p / p.sum()


def joint_probability(energy, cooling, deposit, rate, *, tolerance=1.e-8):
    """Stationary probability [energy, state] when hits can change grain state.

    Supply energy [erg] from zero and cooling[energy, state] [erg/s].
    An event at rate[start, end, k] [s⁻¹] changes state and adds deposit[k]
    [erg] to the current energy. Zero deposits allow changes without heat.
    Every state needs a path to the first state via positive-rate events.
    Use a few states and refine the energy grid to check colors.
    Storage scales as the square of the number of energy and state pairs.
    """
    E, h = _vector(energy), _vector(deposit)
    L, r = np.asarray(cooling, float), np.asarray(rate, float)
    if (E.size < 2 or E[0] != 0 or np.any(np.diff(E) <= 0)
            or L.ndim != 2 or L.shape[0] != E.size or not L.shape[1]
            or not np.isfinite(L).all() or np.any(L[0] != 0) or np.any(L[1:] <= 0)):
        raise ValueError("Need increasing energy and positive cooling above zero in each state")
    m = L.shape[1]
    if (r.shape != (m, m, h.size) or not np.isfinite(r).all()
            or np.any(r < 0) or not 0 < tolerance < 1):
        raise ValueError("Need nonnegative rates [start, end, deposit] and 0 < tolerance < 1")

    moves = np.zeros((*L.shape, *L.shape))  # [destination, source] pairs
    events = r.transpose(2, 1, 0)
    for i in range(E.size):
        if i:
            moves[i-1, :, i, :] = np.diag(L[i] / (E[i] - E[i-1]))
        hit = np.minimum(E[i] + h, E[-1])
        j = np.maximum(1, np.searchsorted(E, hit))
        weight = ((hit - E[j-1]) / (E[j] - E[j-1]))[:, None, None]
        np.add.at(moves[:, :, i, :], j, events * weight)
        np.add.at(moves[:, :, i, :], j-1, events * (1 - weight))
    p = _stationary(moves.reshape(L.size, L.size), m).reshape(L.shape)
    power = p.sum(0) @ r.sum(1) @ h
    if not np.isclose((p*L).sum(), power, rtol=tolerance, atol=0):
        raise ValueError("Grain energy grid loses heating power. Increase its upper limit")
    return p


def _occupation(temperature, quantum):
    """Mean number of harmonic oscillator quanta, including the cold limit."""
    with np.errstate(divide="ignore"):
        x = quantum / (K_B * temperature[:, None])
    return np.exp(-x) / -np.expm1(-x)


def emissivity(temperature, frequency, absorption, *, energy=None):
    """Per-grain Lν [erg/s/Hz] on [temperature (K), frequency (Hz)].

    Supply Cabs [cm²] at each frequency. Optionally exclude photons
    above each state's internal energy [erg]. Ignore stimulated emission.
    """
    T, nu, area = map(_vector, (temperature, frequency, absorption))
    if nu.shape != area.shape or np.any(nu == 0):
        raise ValueError("Need a positive frequency per cross section")
    power = (8*np.pi*H/C**2) * nu**3 * area * _occupation(T, H*nu)
    if energy is not None:
        E = _vector(energy)
        if E.shape != T.shape:
            raise ValueError("Need an energy per temperature")
        power[H*nu > E[:, None]] = 0.
    return power


def bulk_energy(temperature, atoms, material):
    """Vibrational energy [erg] from the continuum Debye model of Draine & Li (2001).

    Supply temperature [K], number of atoms, and 'graphite' or 'silicate'.
    The number of modes is 3(atoms − 2). Use discrete modes for small PAHs.
    """
    T = _vector(temperature)
    if not 2 < atoms < np.inf or material not in ("graphite", "silicate"):
        raise ValueError("Need more than two atoms of graphite or silicate")
    x, w = np.polynomial.legendre.leggauss(32)

    def debye(n, theta):
        # Integrate over fractional mode frequency. Omit only the Wien tail.
        top = np.minimum(50*T/theta, 1.)[:, None]
        y = .5*(1 + x)*top
        quantum = K_B*theta*y
        occupation = _occupation(T, np.where(quantum > 0, quantum, 1.))
        return (n*y**(n-1) * quantum * occupation * .5*top) @ w

    if material == "graphite":
        return (atoms - 2) * (debye(2, 863.) + 2*debye(2, 2504.))
    return (atoms - 2) * (2*debye(2, 500.) + debye(3, 1500.))


def pah_modes(carbon, hydrogen):
    """Sorted vibrational quanta [erg] for a PAH, Draine & Li (2001), Eqs. 4–7."""
    if (not isinstance(carbon, (int, np.integer)) or carbon < 6
            or not isinstance(hydrogen, (int, np.integer)) or hydrogen < 0):
        raise ValueError("Need integer atom counts with at least six carbons")
    shift = max(0., (carbon - 2)/52 * min(1., (102/carbon)**(2/3)) - 1.)

    def skeleton(count, wavenumber):
        beta = shift / (2*count - 1)
        j = np.arange(count) + .5
        j[1:3] -= .5
        return wavenumber * np.sqrt((1 - beta)*j/count + beta)

    modes = np.r_[skeleton(carbon - 2, 600.), skeleton(2*(carbon - 2), 1740.),
                  np.repeat([886., 1161., 3030.], hydrogen)]
    return H*C * np.sort(modes)


def mode_energy(temperature, modes):
    """Mean vibrational energy [erg] at each temperature [K], excluding zero-point energy."""
    T, q = map(_vector, (temperature, modes))
    if np.any(q == 0):
        raise ValueError("Mode quanta must be positive")
    return _occupation(T, q) @ q
