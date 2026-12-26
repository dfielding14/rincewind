// Spherical, steady, supersonic branch of the Rincewind cloud equations.
// Fluxes are per unit SFR. Velocities are in km/s, log radii in ln(r/r50).
// cgs units are used for cooling, cloud geometry and column densities.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr double pi = 3.14159265358979323846, kpc = 3.0856775814913673e21;
constexpr double msun = 1.98847e33, year = 31557600., proton = 1.67262192369e-24;
constexpr double kb = 1.380649e-16, mu = .62, mh = proton / .75;
constexpr double tc = 1.e4 * kb / (mu * proton * 1.e10), inj = 4. / 3.;
constexpr int nrad = 21, nout = 14;

struct Cooling {
    const double *t, *n, *rates; // rates[T][n][HHe,metals]
    int nt, nn;
    static int cell(double &x, const double *knots, int length) {
        x = std::clamp(x, knots[0], knots[length - 1]);
        int j = std::min(int((length - 1) * (x - knots[0]) / (knots[length - 1] - knots[0])),
                         length - 2);
        while (knots[j] > x)
            --j;
        while (knots[j + 1] < x)
            ++j;
        x = (x - knots[j]) / (knots[j + 1] - knots[j]);
        return j;
    }
    double operator()(double x, double y, double z) const {
        int i = cell(x, t, nt), j = cell(y, n, nn);
        auto f = [&](int a, int b) {
            const double *p = rates + 2 * ((i + a) * nn + j + b);
            return p[0] + z * p[1];
        };
        return (1. - x) * ((1. - y) * f(0, 0) + y * f(0, 1)) +
               x * ((1. - y) * f(1, 0) + y * f(1, 1));
    }
};

// Hot mass, momentum (incl. pressure), energy, metals; cold mass,
// momentum, metals. No potential term in E. Gravity acts as a source.
using State = std::array<double, 7>;
struct Point {
    double r, u, v, nhc, nhh, T, hot, cold, mass, rc, zh, zc, col, hit, xi;
    double mix, rad, merge, grow, loss, maxstep;
    void save(double w, double *row) const {
        double tmp[] = {r,       w,    u,       v,       nhc,       nhh,      T,
                        hot,     cold, mass,    rc,      zh,        zc,       w * col,
                        w * hit, xi,   w * mix, w * rad, w * merge, w * grow, w * loss};
        std::copy(tmp, tmp + nrad, row);
    }
};

struct Wind {
    const Cooling &cooling;
    double sfr, r50, vc2, z0, extent, step, area, drag, turb, fillmax, sizemax;
    double u0, e0, hot0, cold0, m0, sigma;
    int law, launch, metal_weight;

    int evaluate(double x, bool injecting, const State &y, State &dy, Point &p) const {
        auto [hot, momentum, energy, zhot, cold, cmom, zcold] = y;
        if (!(hot > 0. && energy > 0. && cold >= 0. && zhot > 0. && zcold >= 0.))
            return 1;
        double q = momentum / hot, bh = energy / hot;
        double disc = 25. * q * q - 32. * bh; // gamma = 5/3
        if (disc < -1.e-10 * bh)
            return 2;
        double v = (5. * q + std::sqrt(std::max(disc, 0.))) / 8.;
        double th = .4 * (bh - .5 * v * v); // P/rho
        if (!(v > 0. && th > tc))
            return 3;
        double R = std::exp(x), r = kpc * r50 * R, shell = 4 * pi * r * r;
        double source = sfr * msun / year; // g/s
        double rho = hot * source / (shell * 1.e5 * v);
        double chi = th / tc, sq = std::sqrt(chi);
        double nhh = rho / mh, nhc = nhh * chi;
        double u = cold > 0. ? cmom / cold : u0;
        if (!(u > 0.))
            return 4;
        double zh = zhot / hot, zc = cold > 0. ? zcold / cold : z0;
        double fraction = injecting ? std::expm1(3. * x) / (inj * inj * inj - 1.) : 1.;
        double add = injecting ? 3. * cold0 * R * R * R / (inj * inj * inj - 1.) : 0.;
        double mass = (cold0 * fraction > 0.) ? m0 * cold / (cold0 * fraction) : m0;
        if (!(mass > .01 * m0))
            return 5;
        double rc = std::cbrt(3. * mass * msun / (4. * pi * rho * chi));
        double fill = cold * v / (hot * u * chi);
        if (fill > fillmax)
            return 6;
        if (rc / r > sizemax)
            return 7;
        double lchi = std::log10(chi), ln = std::log10(nhh);
        double rad = r * shell * nhh * nhh * cooling(4. + lchi, ln, zh) / (source * 1.e10);
        double lm = cooling(4. + .5 * lchi, ln + .5 * lchi, std::sqrt(zh * zc));
        double w = v - u, vt = turb * std::abs(w);
        double invcool = std::max(0., lm) * nhh * nhh * chi / (1.5 * rho * th * 1.e10);
        double xi = (vt > 0.) ? rc * invcool / (vt * 1.e5) : 0.;
        // Specific rates in inverse ln(r), before multiplication by cold flux.
        double fac = r / (rc * u);
        double loss = 3. * area * vt * fac / sq;
        double grow = loss * (xi < 1. ? std::sqrt(xi) : std::sqrt(std::sqrt(xi)));
        if (law == 1) { // net-only control, same mass derivative at fixed state
            double cancel = std::min(loss, grow);
            loss -= cancel;
            grow -= cancel;
        }
        if (law == 2) // NG24 stripping hybrid
            loss = std::abs(w) * fac /
                   (2. * sq * std::sqrt(1. + std::abs(w) / std::sqrt(5. * th / 3.)));
        double force = .375 * drag * fac * w * std::abs(w) / chi;
        double ua = u0, za = z0;
        if (launch == 1) { // matched-state sweep-up control
            add *= mass / m0;
            ua = u;
            za = zc;
        }
        double transfer = cold * (grow - loss), impulse = cold * (grow * v - loss * u + force);
        double metals = cold * (grow * zh - loss * zc), bc = .5 * u * u + 2.5 * tc;
        dy = {-transfer,
              hot * (2. * th - vc2) / v - impulse,
              -hot * vc2 - rad - cold * (grow * bh - loss * bc + force * u),
              -metals,
              transfer + add,
              impulse + add * ua - cold * vc2 / u,
              metals + add * za};
        double du = grow * w + force - vc2 / u;
        if (cold > 0.)
            du += add * (ua - u) / cold;
        // Caps resolve both rapid acceleration and quadrature over velocities.
        double h = .045 * std::sqrt(x + 1.e-5);
        h = std::min(h, .20 / (grow + loss + std::abs(force) / u + 1.e-9));
        h = std::min(h, std::min(.20 * u, .48 * sigma) / (std::abs(du) + 1.e-9));
        // Approach a sonic recrossing without stepping past the
        // minimum of the discriminant during an intermediate RK stage.
        // D = 25 P^2 - 32 M E. It also vanishes at the sonic launch.
        if (x > 0.) {
            double d = disc / bh;
            double dd = (50. * q * dy[1] - 32. * (bh * dy[0] + dy[2])) / energy;
            if (d < 1.e-11 && dd < 0.)
                return 2;
            h = std::min(h, .012 * std::sqrt(std::max(d, 1.e-10)));
            if (dd < 0.)
                h = std::min(h, .5 * d / (-dd));
        }
        // A net rate near zero can hide a stiff sign change. Resolve the
        // gross stripping time including the heating of the hot wind.
        if (law == 1) {
            double rate = 3. * area * vt * fac / sq * (1. + cold / hot * (1. + w * w / (3. * th)));
            h = std::min(h, .20 / (rate + 1.e-12));
        }
        p = {R,
             u,
             v,
             nhc,
             nhh,
             1.e4 * chi,
             hot,
             cold,
             mass,
             rc * 1.e3 / kpc,
             zh,
             zc,
             r * fill * nhc,
             .75 * r * fill / rc,
             xi,
             cold * grow * (2.5 * (th - tc) + .5 * w * w),
             rad,
             .5 * add * (ua - u) * (ua - u),
             cold * grow,
             cold * loss,
             h * step};
        return 0;
    }
};

// Cubic deposition and a common Gaussian permit O(nr+nv) spectra. A
// quartic interpolant over 5 adjacent samples locates sub-bin extrema.
struct Quartic {
    double a, b, c, d, e;
    explicit Quartic(const double *y) {
        a = y[0];
        b = (8. * (y[1] - y[-1]) - (y[2] - y[-2])) / 12.;
        c = (16. * (y[1] + y[-1]) - (y[2] + y[-2]) - 30. * a) / 24.;
        d = ((y[2] - y[-2]) - 2. * (y[1] - y[-1])) / 12.;
        e = ((y[2] + y[-2]) - 4. * (y[1] + y[-1]) + 6. * a) / 24.;
    }
    double operator()(double x) const { return a + x * (b + x * (c + x * (d + x * e))); }
    double extremum(bool maximum) const {
        double x = 0;
        for (int k = 0; k < 4; ++k) {
            double s = 2. * c + x * (6. * d + 12. * e * x);
            if (maximum ? (s >= 0.) : (s <= 0.))
                break;
            x = std::clamp(x - (b + x * (2. * c + x * (3. * d + 4. * e * x))) / s, -.8, .8);
        }
        return x;
    }
};

struct Spectrum {
    static constexpr int n = 8, m = 7 * n;
    std::vector<double> hist;
    double sigma, blue_max = 0., blue = 0., hn = 0., ne = 0., weight = 0., hits = 0., mix = 0.,
                  rad = 0.;
    double mass_moment = 0., bulk_moment = 0., maxfill = 0., maxsize = 0.;
    explicit Spectrum(double s) : sigma(s) { hist.reserve(256); }

    void deposit(const Point &p, double h, double r50, double zscale) {
        double col = h * p.col;
        double a = p.u / sigma, f = .5 * std::erfc(-a / std::sqrt(2.));
        double fcol = f;
        if (blue_max > 0.)
            fcol -= .5 * std::erfc((blue_max / sigma - a) / std::sqrt(2.));
        blue += fcol * col * zscale;
        hn += col;
        hits += h * p.hit;
        mix += h * p.mix;
        rad += h * p.rad;
        mass_moment += col * (p.u * f + sigma * std::exp(-.5 * a * a) / std::sqrt(2. * pi));
        bulk_moment += col * p.u;
        maxfill = std::max(maxfill, p.cold * p.v / (p.hot * p.u) * 1.e4 / p.T);
        maxsize = std::max(maxsize, p.rc / (1.e3 * r50 * p.r));
        double electron = mh / (2. * mu * proton) * p.nhc; // P/(2 k_B 10^4 K)
        double si = f * col * p.zc / (1650. + 2.919 * electron);
        ne += si * electron;
        weight += si;
        col *= zscale;
        double x = a * n;
        int j = int(x);
        x -= j;
        if (int(hist.size()) < j + 4)
            hist.resize(j + 4);
        // hist[0] corresponds to velocity -sigma/n.
        hist[j] -= col * x * (x - 1.) * (x - 2.) / 6.;
        hist[j + 1] += col * (x + 1.) * (x - 1.) * (x - 2.) / 2.;
        hist[j + 2] -= col * (x + 1.) * x * (x - 2.) / 2.;
        hist[j + 3] += col * (x + 1.) * x * (x - 1.) / 6.;
    }
    bool summary(double &mode, double &hwhm) const {
        static const auto kernel = []() {
            std::array<double, 2 * m + 1> g;
            for (int k = -m; k <= m; ++k)
                g[k + m] = std::exp(-.5 * k * k / (n * n));
            return g;
        }();
        std::vector<double> y(hist.size() + 2 * m);
        for (int j = 0; j < int(hist.size()); ++j)
            for (int k = 0; k <= 2 * m; ++k)
                y[j + k] += hist[j] * kernel[k];
        double best = 0., where = 0.;
        int jmax = 0;
        for (int j = m + 1; j + 2 < int(y.size()); ++j) {
            if (y[j] > y[j - 1] && y[j] >= y[j + 1]) {
                Quartic q(y.data() + j);
                double x = q.extremum(true), f = q(x);
                if (f > best) {
                    best = f;
                    where = j + x;
                    jmax = j;
                }
            }
        }
        if (best <= 0.)
            return false;
        int j = jmax;
        double a = 0., b = 1.;
        while (j + 3 < int(y.size()) && y[j + 1] > .5 * best) {
            ++j;
            // Two crossings can fit in a single bin in a shallow trough.
            if (y[j] <= y[j - 1] && y[j] < y[j + 1]) {
                Quartic trough(y.data() + j);
                double x = trough.extremum(false);
                if (trough(x) <= .5 * best) {
                    a = -1.;
                    b = x;
                    break;
                }
            }
        }
        Quartic q(y.data() + j);
        for (int k = 0; k < 28; ++k) {
            double x = (a + b) / 2.;
            if (q(x) > .5 * best)
                a = x;
            else
                b = x;
        }
        mode = (where - (m + 1)) * sigma / n;
        hwhm = (j + .5 * (a + b) - where) * sigma / n;
        return hwhm > 0.;
    }
};

int solve(const Wind &w, double *result, double *rows, int room, double blue_max = 0.) {
    double v = std::sqrt(w.e0 / (2. * w.hot0));
    State y = {w.hot0, 1.6 * w.hot0 * v, w.e0, 2. * w.hot0, 0., 0., 0.};
    Spectrum spec(w.sigma);
    spec.blue_max = blue_max;
    double x = 0.;
    int nr = 0;
    // A segment boundary at 4/3 keeps the source discontinuity outside
    // each RK step. All four stages enter the column quadrature.
    for (bool injecting : {true, false}) {
        double end = std::log(injecting ? inj : w.extent);
        while (x < end - 1.e-13) {
            Point p[4];
            State k[4];
            int err = w.evaluate(x, injecting, y, k[0], p[0]);
            if (err)
                return -err;
            double h = std::min(end - x, p[0].maxstep);
            if (h < 1.e-14 || nr + 4 >= room)
                return -8;
            for (int j = 1; j < 4; ++j) {
                double t = (j == 3 ? h : h / 2.);
                State stage = y;
                for (int i = 0; i < 7; ++i)
                    stage[i] += t * k[j - 1][i];
                err = w.evaluate(x + t, injecting, stage, k[j], p[j]);
                if (err)
                    return -err;
            }
            for (int j = 0; j < 4; ++j) {
                double wt = h / (j == 1 || j == 2 ? 3. : 6.);
                for (int i = 0; i < 7; ++i)
                    y[i] += wt * k[j][i];
                if (!(p[j].u / w.sigma < 4096.))
                    return -8;
                if (result)
                    spec.deposit(p[j], wt, w.r50, w.metal_weight ? p[j].zc / w.z0 : 1.);
                if (rows)
                    p[j].save(wt, rows + nr * nrad);
                ++nr;
            }
            x += h;
        }
    }
    Point last;
    State dy;
    int err = w.evaluate(x, false, y, dy, last);
    if (err)
        return -err;
    if (rows)
        last.save(0., rows + nr * nrad);
    if (!result)
        return nr + 1;
    if (!spec.summary(result[0], result[1]))
        return -9;
    double geom = 4. * pi * (2. * w.r50 * kpc) * mh * 1.e5 / (w.sfr * msun / year);
    result[2] = std::log10(spec.blue);
    result[3] = spec.hits;
    result[4] = std::log10(spec.ne / spec.weight);
    result[5] = spec.mix / w.e0;
    result[6] = spec.rad / w.e0;
    result[7] = last.cold;
    result[8] = last.hot;
    result[9] = geom * spec.mass_moment;
    result[10] = geom * spec.bulk_moment;
    result[11] = spec.maxfill;
    result[12] = spec.maxsize;
    result[13] = std::log10(spec.hn);
    return nr + 1;
}
} // namespace

// Batch calls reserve row output for single parameter vectors only.
extern "C" void predict(const double *logt, const double *logn, const double *cool, int nt, int nn,
                        const double *par, const double *coords, int n, double *out, int *status,
                        double *rows, int room, double blue_max = 0.) {
    Cooling table = {logt, logn, cool, nt, nn};
    for (int i = 0; i < n; ++i) {
        const double *theta = coords + 4 * i;
        Wind w = {table,
                  par[0],
                  par[1],
                  par[2] * par[2],
                  par[3],
                  par[4],
                  1. / par[5],
                  par[6],
                  par[7],
                  par[8],
                  par[9],
                  par[10],
                  par[11],
                  par[12] * year / (msun * 1.e10),
                  std::pow(10., theta[0]),
                  std::pow(10., theta[1]),
                  std::pow(10., theta[2]),
                  theta[3],
                  int(par[13]),
                  int(par[14]),
                  int(par[15])};
        status[i] =
            solve(w, out ? out + i * nout : nullptr, (n == 1 ? rows : nullptr), room, blue_max);
    }
}
