// Central-ray transmission through independent Poisson cloud spheres.
// The probability of absorption is averaged over random chords and
// velocities BEFORE exponentiation. Instrumental smoothing comes last.
#include "steady.cpp"

namespace {
// Expected 1-exp(-t*x) for chord fraction x with density 2x. Interpolate
// in log optical depth over the nonlinear part to avoid exp in inner loops.
double chord(double lnt) {
    static const auto tab = []() {
        std::vector<double> table(23001);
        for (int k = 0; k <= 23000; ++k) {
            double t = std::exp(-34. + k * .002);
            if (t < .004)
                table[k] = t * (2. / 3. + t * (-.25 + t * (1. / 15. - t / 72.)));
            else
                table[k] = 1. + 2. * (std::expm1(-t) + t * std::exp(-t)) / (t * t);
        }
        return table;
    }();
    double p = (lnt + 34.) * 500.;
    if (p < 0.)
        return 0.;
    if (p >= 23000.)
        return 1.;
    int j = int(p);
    return tab[j] + (p - j) * (tab[j + 1] - tab[j]);
}

struct Grid {
    double start, dv, b, grouping;
    int ng, nline, nobs, ntrans;
    const double *trans;    // reference index, wavelength ratio, f lambda, excited
    const int *line;        // transition for each observation
    const double *response; // instrumental bin response [nobs,ng]
};

void transmit(const Grid &g, const double *theta, const double *radial, int nr, double *out) {
    double sigma = theta[3], alpha = std::pow(10., theta[4]);
    double silicon = 3.24e-5 * std::pow(10., theta[5]);
    int pad = int(std::ceil(7. * sigma / g.dv));
    double start = g.start - pad * g.dv;
    int nt = g.ng + 2 * pad;
    std::vector<double> broad(2 * pad + 1), raw(nt), smooth(g.ng);
    for (int j = -pad; j <= pad; ++j) {
        double z = j * g.dv / sigma;
        broad[pad + j] = std::exp(-.5 * z * z) * g.dv / (sigma * std::sqrt(2 * pi));
    }
    // The actual cloud radius and encounter count are scaled together.
    // This is a symmetry when f_turb and C_drag are scaled by alpha.
    // Merge adjacent contributions if their velocity and columns agree
    // closely. Keep total hits and each level population exactly.
    struct Hit {
        double u, ground, excited, lambda;
    };
    std::vector<Hit> rays;
    for (int i = 0; i < nr; ++i) {
        const double *r = radial + nrad * i;
        double u = r[2], nhc = r[4], radius = r[10] * alpha * kpc * 1.e-3;
        double zc = r[12], hits = r[14] / alpha;
        if (!(hits > 0.))
            continue;
        double ne = nhc / (2. * mu * .75), ratio = 1.919 * ne / (1650. + ne);
        double ion = 2. * nhc * radius * zc * silicon / (1. + ratio);
        if (!rays.empty()) {
            Hit &h = rays.back();
            if (std::abs(u - h.u) < g.grouping * sigma &&
                std::abs(ion - h.ground) < g.grouping * h.ground &&
                std::abs(ion * ratio - h.excited) < g.grouping * h.excited) {
                h.lambda += hits;
                double w = hits / h.lambda;
                h.u += w * (u - h.u);
                h.ground += w * (ion - h.ground);
                h.excited += w * (ion * ratio - h.excited);
                continue;
            }
        }
        rays.push_back({u, ion, ion * ratio, hits});
    }
    for (int line = 0; line < g.nline; ++line) {
        std::fill(raw.begin(), raw.end(), 0.);
        for (int tr = 0; tr < g.ntrans; ++tr) {
            const double *q = g.trans + 4 * tr;
            if (int(q[0]) != line)
                continue;
            // The intrinsic cores are widely separated compared with b.
            // Use a common sigma in each reference frame (difference <0.5%).
            double b = g.b * q[1];
            for (const Hit &h : rays) {
                double u = h.u * q[1] + 299792.458 * (1. - q[1]);
                double ion = q[3] ? h.excited : h.ground;
                double peak = std::log(1.497364e-15 * q[2] * ion / g.b);
                double half = b * std::sqrt(std::max(26. + peak, 0.));
                int lo = std::max(0, int(std::ceil((u - half - start) / g.dv)));
                int hi = std::min(nt - 1, int(std::floor((u + half - start) / g.dv)));
                for (int j = lo; j <= hi; ++j) {
                    double z = (start + j * g.dv - u) / b;
                    raw[j] += h.lambda * chord(peak - z * z);
                }
            }
        }
        std::fill(smooth.begin(), smooth.end(), 0.);
        for (int k = 0; k < int(broad.size()); ++k)
            for (int j = 0; j < g.ng; ++j)
                smooth[j] += raw[j + k] * broad[k];
        for (auto &q : smooth)
            q = std::exp(-q);
        for (int k = 0; k < g.nobs; ++k) {
            if (g.line[k] != line)
                continue;
            double f = 0.;
            for (int j = 0; j < g.ng; ++j)
                f += g.response[k * g.ng + j] * smooth[j];
            out[k] = f;
        }
    }
}
} // namespace

extern "C" void predict_flux(const double *logt, const double *logn, const double *cool, int nt,
                             int nn, const double *par, const double *coords, int n, double start,
                             double dv, double b, double grouping, int ng, int nline, int nobs,
                             int ntrans, const double *trans, const int *line,
                             const double *response, double *out) {
    const Grid g = {start, dv, b, grouping, ng, nline, nobs, ntrans, trans, line, response};
    int room = 32768 + int(34000 * std::max(0., par[5] - 1.));
    std::vector<double> rows(room * nrad);
    double args[16];
    std::copy(par, par + 16, args);
    for (int i = 0; i < n; ++i) {
        const double *theta = coords + 6 * i;
        int count;
        // Test the actual sphere size after the similarity transform.
        args[10] = par[10] * std::pow(10., -theta[4]);
        predict(logt, logn, cool, nt, nn, args, theta, 1, nullptr, &count, rows.data(), room);
        if (count > 0)
            transmit(g, theta, rows.data(), count, out + nobs * i);
    }
}
