"""Slower independent transfer and column diagnostics for nested.Silicon."""
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.integrate import cumulative_trapezoid
from scipy.special import voigt_profile

from .nested import C, LINES, chord

# Total rates in 10^9 s^-1 from the paired decays in Kelleher & Podobedova
# (2008), Table 8. The 1264.738 upper level has only the excited branch.
RATE = {
    1190.416: 4.103, 1194.500: 4.103, 1193.290: 4.09, 1197.394: 4.09,
    1260.422: 3.043, 1265.002: 3.043, 1264.738: 3.03,
    1304.370: .987, 1309.276: .987, 1526.707: 1.133, 1533.431: 1.133,
}
STRENGTH = 1.497364e-15 * np.sqrt(np.pi)


def blur(y, sigma, step):
    """Gaussian convolution on a padded, uniform, periodic grid."""
    if sigma == 0:
        return y
    f = rfftfreq(len(y), step)
    kernel = np.exp(-2 * (np.pi*sigma*f)**2)
    return np.maximum(0., irfft(rfft(y)*kernel, len(y)))


def ray_profile(si, q, grid, lines, *, damping, step):
    """Absolute transmission of one blend before instrumental smoothing.

    grid gives velocities relative to the first transition in the wind frame.
    Independent checks use Fourier convolution and integrate the velocity
    gradient with a cumulative opacity on a fine grid.
    """
    interval = si.interval(q[:, 0])
    pad = 10 * q[:, 5:].sum(axis=1).max() + interval.max()
    low, high = grid[0]-pad, grid[-1]+q[:, 0].max()+pad
    v = low + step*np.arange(next_fast_len(2+int((high-low)/step)))
    depth = np.zeros((len(si.weight), len(grid)))
    for j, (u, h, k, N, ne, b, bulk, internal) in enumerate(q):
        if h*k*N == 0:
            continue
        ratio = 1.919*ne/(1650+ne)
        tau = np.zeros_like(v)
        for wave, f, excited in lines:
            delta = C*np.log(wave/lines[0][0])
            col = N*(ratio if excited else 1)/(1+ratio)
            gamma = 1.e-4 * RATE[wave] * wave / (4*np.pi) if damping else 0.
            tau += STRENGTH*f*wave*col*voigt_profile(v-delta, b/np.sqrt(2), gamma)
        one = chord(tau) if si.mode != 2 else (2/3)*tau
        group = k*blur(one, internal, step)
        group = chord(group) if si.mode == 0 else (2/3)*group
        kernel = blur(group, bulk, step)
        area = cumulative_trapezoid(kernel, dx=step, initial=0.)
        for a in np.flatnonzero(si.path[:, j]):
            x = grid + si.mu[a, j]*u
            w = interval[a, j]
            if w < step:
                value = np.interp(x, v, kernel)
            else:
                left = np.interp(x-w/2, v, area)
                right = np.interp(x+w/2, v, area)
                value = (right-left)/w
            depth[a] += h*si.path[a, j]*value
    return si.weight @ np.exp(-depth)


def reference(si, *inputs, damping=False, step=.25):
    """Compute all COS bins on a finer velocity grid, optionally with Voigt wings."""
    q = si.shells(*inputs) if len(inputs) == 8 else si.shells(*inputs, 0.)
    raw = []
    for lines in LINES.values():
        wave, f, _ = lines[0]
        row = si.lines[si.lines[:, 3] == f*wave][0]
        grid = np.arange(int(row[1]))*si.dv - row[2]
        raw.append(ray_profile(si, q, grid, lines, damping=damping, step=step))
    obs = si.response @ np.concatenate(raw)
    return obs[:-4] / obs[-4:][si.ref]


def apparent(si, *inputs, line=1265, dv=1., damping=False, step=.25):
    """Equivalent width and apparent column of an isolated line at COS resolution.

    This comparison removes neighbors and uses an unabsorbed reference. It
    does not perform the published decomposition of the observed multiplet.
    """
    q = si.shells(*inputs) if len(inputs) == 8 else si.shells(*inputs, 0.)
    width = 10*(si.sigma + q[:, 5:].sum(axis=1).max())
    v = np.arange(-q[:, 0].max()-width, width, dv)
    main = LINES[line][:1]
    wave, f, _ = main[0]
    flux = ray_profile(si, q, v, main, damping=damping, step=step)
    flux = np.clip(blur(flux, si.sigma, dv), 1.e-30, 1.)
    area = dv*(1-flux).sum()
    return dict(EW_kms=area, N_EW=area/(STRENGTH*wave*f),
                N_AOD=-dv*np.log(flux).sum()/(STRENGTH*wave*f))


def spectrum(si, inputs, line, wave, *, dv=1., isolated=False):
    """Absolute COS transmission at requested rest wavelengths (z=0.12316).

    Generate a Doppler spectrum with the fast solver, convolve in flux and
    interpolate to Angstrom samples. Include neighboring lines by default.
    """
    from .nested import backend
    q = si.shells(*inputs) if len(inputs) == 8 else si.shells(*inputs, 0.)
    group = LINES[line][:1] if isolated else LINES[line]
    center = group[0][0]
    x = C*np.log(wave/center) - si.vsys
    grid = np.arange(x.min()-8*si.sigma, x.max()+8*si.sigma+dv, dv)
    lines = np.array([[0, len(grid), C*np.log(lam/center)-grid[0], f*lam, level]
                      for lam, f, level in sorted(group)])
    raw = np.empty(len(grid))
    backend()(si.ns, len(si.weight), len(grid), len(lines), dv, si.order, si.mode,
              q, si.weight, si.path, si.mu, si.interval(q[:, 0]), lines, raw)
    return np.interp(x, grid, blur(raw, si.sigma, dv))

def hydrogen(si, inputs, diameter_NH, speeds):
    """True fragment H column per km/s at positive blueshifts in the COS frame.

    Use the silicon velocity kernel for comparison with the column inferred
    from silicon. This calculation omits ionization corrections and hot or
    warm hydrogen. Call only for diagnostics because it sums all rays.
    """
    from scipy.special import ndtr
    q = si.shells(*inputs) if len(inputs) == 8 else si.shells(*inputs, 0.)
    u, h, k, _, _, b, bulk, internal = q.T
    sd = np.sqrt(bulk**2 + internal**2 + b**2/2)
    width = si.interval(u)
    column = (4/9)*h*k*np.asarray(diameter_NH)
    speeds = np.asarray(speeds, dtype=float)
    profile = np.zeros_like(speeds)
    for j in range(si.ns):
        for a in np.flatnonzero(si.path[:, j]):
            z = (speeds - si.mu[a, j]*u[j] + si.vsys)/sd[j]
            d = width[a, j]/sd[j]
            if d < 1.e-4:
                y = np.exp(-z**2/2)/np.sqrt(2*np.pi)
            else:
                y = (ndtr(z+d/2)-ndtr(z-d/2))/d
            profile += y * (si.weight[a]*si.path[a, j]*column[j]/sd[j])
    return profile
