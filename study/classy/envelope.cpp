// Pressure-balanced groups in a supersonic wind. See ENVELOPE.md.
// Fluxes are in units of SFR and km/s, derivatives per unit ln r.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr double pi = 3.141592653589793, pc = 3.0856775814913673e18;
constexpr double tc = 1e4 * 1.380649e-16 / (0.62 * 1.67262192369e-24 * 1e10);
constexpr double mh = 1.67262192369e-24 / .75, msyr = 1.98847e33 / 31557600.;

// Same tables and linear interpolation in log T and log n as steady.cpp.
struct Cooling {
    const double *t, *n, *rate;
    int nt, nn;
    static int cell(double &x, const double *a, int size) {
        x = std::clamp(x, a[0], a[size - 1]);
        int j = std::min(int((size - 1) * (x - a[0]) / (a[size - 1] - a[0])), size - 2);
        while (x < a[j])
            --j;
        while (x > a[j + 1])
            ++j;
        x = (x - a[j]) / (a[j + 1] - a[j]);
        return j;
    }
    double operator()(double theta, double nh, double metal) const {
        double x = 4. + std::log10(theta / tc), y = std::log10(nh);
        int i = cell(x, t, nt), j = cell(y, n, nn);
        auto f = [&](int k, int l) {
            const double *p = rate + 2 * (k * nn + l);
            return p[0] + metal * p[1];
        };
        return std::max(0., (1. - x) * ((1. - y) * f(i, j) + y * f(i, j + 1)) +
                                x * ((1. - y) * f(i + 1, j) + y * f(i + 1, j + 1)));
    }
};

// Gaussian velocity fluctuations are isotropic. For slip vector w, these
// are <|w|> and <w_radial |w|>. Series remove cancellation at zero drift.
void drag_moments(double d, double s, double &speed, double &axial) {
    double x = std::abs(d) / std::sqrt(s + 1.e-60);
    double b = std::sqrt(2. * s / pi);
    if (x < .001) {
        speed = 2. * b * (1. + x * x / 6.);
        axial = d * b * (8. / 3. + 4. * x * x / 15.);
    } else {
        double z = std::abs(d), a = std::erf(x / std::sqrt(2.));
        b *= std::exp(-.5 * x * x);
        speed = (z + s / z) * a + b;
        axial = std::copysign((z * z + 2. * s - s * s / (z * z)) * a + b * (z + s / z), d);
    }
}

// Mass fluxes, bulk speeds, hot temperature, group velocity variance,
// and abundances. Extra variables independently integrate the flux sources.
enum {
    H,
    G,
    V,
    U,
    TH,
    S,
    ZH,
    ZW,
    ZC,
    GRAV,
    RHOT,
    RWARM,
    RMIX,
    RCOLL,
    PMOM,
    NGROW,
    NLOSS,
    NDRAG,
    NLOCK,
    NHEAT,
    NSAT,
    NDISS,
    NADV,
    RCOLD,
    NS
};
using State = std::array<double, NS>;
enum {
    NH,
    FILL,
    RADIUS,
    SLOPE,
    GROW,
    LOSS,
    FORCE,
    LOCK,
    HEAT,
    SAT,
    DISS,
    POWER,
    WCOOL,
    CMIX,
    PCOLL,
    CCOOL,
    NA
};
using Local = std::array<double, NA>;

struct Wind {
    Cooling tab;
    double sfr, r0, grav, tw, b, tg, rg0, group0, density0;
    double exposure, drag, area, elastic_loss, stirred, recycle, warm_rate, fillmax;
    bool net;
    double cold_rate;
    bool require_heat;
    const double *net_cooling;
    int nrates;
    double inv_dx;

    int rhs(double x, const State &y, State &dy, Local &p, double &step) const {
        double h = y[H], g = y[G], v = y[V], u = y[U], th = y[TH], s = y[S];
        double zh = y[ZH], zw = y[ZW], zc = y[ZC];
        if (!(h > 0. && g > .01 * group0 && zh > 0. && zw > 0. && zc > 0.)) return 1;
        if (!(th > tw)) return 2;
        if (!(v > 0. && v * v > 5. * th / 3.)) return 3;
        double den = u * u - 5. * s / 3.;
        if (!(u > 0. && s >= 0. && den > tg)) return 4;

        // P is the common thermal pressure times 4 pi r^2 / SFR.
        double r = r0 * std::exp(x), shell = 4. * pi * r * r;
        double P = h * th / v + g * tg / u, f = g * tg / (u * P);
        if (f > fillmax) return 5;
        double nh = P * sfr / (shell * 1.e5 * th * mh), nw = nh * th / tw;
        double rg = rg0 * std::cbrt((g / group0) * density0 / (nh * th));
        if (rg > .1 * r) return 6;
        double hits = .75 * f * r / rg;
        double a = hits * h / (v * (1. - f)); // projected area times intrinsic hot density
        double d = v - u, speed, axial;
        drag_moments(d, s, speed, axial);
        double coeff = .5 * drag * exposure * a;
        double force = coeff * axial;
        double damping = 4. * coeff * s * speed;
        double diss = d * force + damping;
        double sat = 4. * 5. * .3 * a * th * std::sqrt(th); // saturated conductive power

        // Hot <-> warm. Use the WARM density at the outer surface.
        double vt = .1 * speed, tmid = std::sqrt(th * tw);
        double qmid = tab(tmid, std::sqrt(nh * nw), std::sqrt(zh * zw));
        double xi = vt > 0. ? rg * nw * qmid / (1.5 * mh * th * 1.e15 * vt) : 0.;
        double loss = 4. * area * exposure * a * vt * std::sqrt(th / tw);
        double grow = loss * (xi < 1. ? std::sqrt(xi) : std::sqrt(std::sqrt(xi)));
        if (net) {
            double cancel = std::min(grow, loss);
            loss -= cancel;
            grow -= cancel;
        }
        double add = grow - loss;
        // Warm <-> cold with fixed mass fractions: b*grow and b*loss.
        double cool_h = h * r * nh * tab(th, nh, zh) / (mh * 1.e15 * v);
        double cool_w = warm_rate * (1. - b) * g * r * nw * tab(tw, nw, zw) / (mh * 1.e15 * u);
        double cool_c =
            cold_rate * b * g * r * (nh * th / tc) * (3.56e-25 / .93) / (mh * 1.e15 * u);
        // Optional coefficients supplied from independent radiation calculations.
        // Each row gives net cold and warm cooling at a uniformly spaced face.
        if (nrates > 0) {
            double j = x * inv_dx;
            int i = std::min(int(j), nrates - 2);
            auto rate = [&](int k) {
                return (1. - (j - i)) * net_cooling[2 * i + k] +
                       (j - i) * net_cooling[2 * i + 2 + k];
            };
            cool_c = b * g * r * (nh * th / tc) * rate(0) / (mh * 1.e15 * u);
            cool_w = (1. - b) * g * r * nw * rate(1) / (mh * 1.e15 * u);
        }
        double latent = grow * (2.5 * (th - tg) + .5 * (d * d + 3. * s));
        double reused = recycle * std::min(latent, cool_w);
        double mix = latent - reused;
        double coll = elastic_loss * 16. / std::sqrt(pi) * hits * g * s * std::sqrt(s) / u;
        double random = stirred * diss - damping - 3. * grow * s - coll;

        // Momentum of each stream, volume closure and the variance equation
        // are linear in Z = dln(P_thermal)/dln(r). Total energy fixes Z.
        double temp = g * v * tg / (h * u);
        double X0 =
            (10. * s / 3. - grav + ((grow * d + force) * u - add * s - 2. * random / 3.) / g) / den;
        double X1 = -tg / den; // dln(u)/dln(r) = X0 + X1 Z
        double Y0 = (-grav - (loss * d + force) * v / h) / (v * v);
        double Y1 = -th / (v * v); // dln(v)/dln(r) = Y0 + Y1 Z
        double T0 = th * (Y0 + add / h) + 2. * (th + temp) + temp * (X0 - add / g);
        double T1 = th * Y1 + (th + temp) + temp * X1; // d(theta_h)/dln(r)
        double S0 = (2. / 3.) * (random / g - s * (2. + X0));
        double S1 = -(2. / 3.) * s * X1; // d(variance)/dln(r)
        double bh = .5 * v * v + 2.5 * th, bg = .5 * u * u + 2.5 * (tg + s);
        double E0 = h * (v * v * Y0 + 2.5 * T0) + g * (u * u * X0 + 2.5 * S0) + add * (bg - bh);
        double E1 = h * (v * v * Y1 + 2.5 * T1) + g * (u * u * X1 + 2.5 * S1);
        if (!(E1 > 0.)) return 3;
        double Z = -(E0 + (h + g) * grav + cool_h + cool_w + cool_c + mix + coll) / E1;
        double X = X0 + Z * X1, Y = Y0 + Z * Y1;
        double lock = b * (grow * d + force) + b * g * (tc - tg) * Z / u;
        // Heat transferred from the hot gas, INCLUDING any share of drag
        // heat. Condensation radiation and stirring have separate entries.
        double heat = cool_w + cool_c - reused - g * tg * Z + loss * 2.5 * (tw - tg);
        if (require_heat && (Z > 0. || heat > exposure * sat + (1. - stirred) * diss)) return 9;
        double through = 2. * (P + g * s / u) - (h / v + g / u) * grav;
        dy = {-add,
              add,
              v * Y,
              u * X,
              T0 + Z * T1,
              S0 + Z * S1,
              loss * (zw - zh) / h,
              (grow * (zh - zw) + b * loss * (zc - zw)) / ((1. - b) * g),
              grow * (zw - zc) / g,
              (h + g) * grav,
              cool_h,
              cool_w,
              mix,
              coll,
              through,
              grow,
              loss,
              force,
              lock,
              heat,
              sat,
              diss,
              grow * d,
              cool_c};
        p = {nh,   f,   rg / pc, Z,      grow,   loss, force, lock,
             heat, sat, diss,    random, cool_w, mix,  coll,  cool_c};
        step =
            .10 / std::max({1., std::abs(X), std::abs(Y), std::abs(dy[TH] / th), std::abs(add / g),
                            std::abs(add / h), (grow + b * loss) / ((1. - b) * g),
                            (4. * coeff * speed + 3. * grow + coll / (s + 1.e-60)) / g});
        if (!std::isfinite(Z) || !(step > 1.e-9)) return 7;
        return 0;
    }
};
} // namespace

// Uniform intervals in ln r, with a row at each face AND midpoint.
extern "C" int envelope(const double *t, const double *n, const double *rates, int nt, int nn,
                        const double *par, const double *init, int count, double last,
                        double maxstep, int max_steps, const double *profile, int nrates,
                        double *out) {
    State y{};
    std::copy(init, init + 9, y.begin());
    double tw = tc * par[3] / 1e4, b = par[4], tg = b * tc + (1. - b) * tw;
    double sfr = par[0] * msyr, r0 = par[1] * 1.e3 * pc;
    double density0 =
        (y[H] * y[TH] / y[V] + y[G] * tg / y[U]) * sfr / (4. * pi * r0 * r0 * 1.e5 * mh);
    Wind w{{t, n, rates, nt, nn},
           sfr,
           r0,
           par[2] * par[2],
           tw,
           b,
           tg,
           par[5] * pc,
           y[G],
           density0,
           par[6],
           par[7],
           par[8],
           par[9],
           par[10],
           par[11],
           par[12],
           par[13],
           bool(par[14]),
           par[15],
           bool(par[16]),
           profile,
           nrates,
           (nrates - 1) / last};
    Local p;
    State k[4], trial;
    double cap, x = 0.;
    int steps = 0;
    for (int i = 0; i < count; ++i) {
        double stop = i * last / (count - 1);
        while (true) {
            int err = w.rhs(x, y, k[0], p, cap);
            if (err) return err;
            if (x >= stop - 1.e-14) break;
            double dx = std::min({cap, stop - x, maxstep});
            if (++steps > max_steps) return 7;
            for (int stage = 1; stage <= 3; ++stage) {
                double d = stage == 3 ? dx : .5 * dx;
                for (int j = 0; j < NS; ++j)
                    trial[j] = y[j] + d * k[stage - 1][j];
                err = w.rhs(x + d, trial, k[stage], p, cap);
                if (err) return err;
            }
            for (int j = 0; j < NS; ++j)
                y[j] += dx / 6. * (k[0][j] + 2. * (k[1][j] + k[2][j]) + k[3][j]);
            x += dx;
        }
        std::copy(y.begin(), y.end(), out);
        std::copy(p.begin(), p.end(), out + NS);
        out += NS + NA;
    }
    return 0;
}
