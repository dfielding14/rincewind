// Expected spectrum of Poisson-distributed groups of smaller spheres.
// Work in log wavelength times c so a velocity translates the whole blend.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
using Array = std::vector<double>;

// Average 1-exp(-x*t) for chord fraction x with density 2*x.
double absorbed(double t) {
    if (t < .01)
        return t * (2./3 + t * (-.25 + t * (1./15 + t * (-1./72 + t/420))));
    return 1. + 2. * ((1. + t) * std::exp(-t) - 1.) / (t*t);
}

// A uniformly sampled function on integer grid points [first,last].
struct Profile {
    int first;
    Array y;
    int last() const { return first + int(y.size()) - 1; }
};

struct Gaussian {
    int pad, width, stride = 0;
    double sigma = -1.;
    Array kernel;

    // Store the kernel in stride rows. Each row contains the weights
    // taking one fine-grid sample onto consecutive coarse-grid samples.
    void set(double pixels, int step) {
        if (sigma == pixels && stride == step) return;
        sigma = pixels;
        stride = step;
        pad = int(std::ceil(9.*sigma/stride)) + 1;
        width = 2*pad + 1;
        kernel.resize(stride*width);
        double total = 0.;
        for (int phase = 0; phase < stride; ++phase) {
            for (int i = -pad; i <= pad; ++i) {
                double z = (i*stride-phase)/std::max(sigma, 1.e-20);
                double a = std::exp(-.5*z*z);
                kernel[width*phase+i+pad] = a;
                total += a;
            }
        }
        for (double &a : kernel) a /= total;
    }

    Profile smooth(const Profile &p) const {
        int lo = int(std::floor(p.first/double(stride))) - pad - 2;
        int hi = int(std::ceil(p.last()/double(stride))) + pad + 2;
        Profile out{lo, Array(hi-lo+1)};
        for (int k = p.first; k <= p.last(); ++k) {
            double y = p.y[k-p.first];
            if (!y) continue;
            int j = k - (lo+pad)*stride;
            double *dest = out.y.data() + j/stride;
            const double *src = kernel.data() + (j%stride)*width;
            for (int t = 0; t < width; ++t) dest[t] += y * src[t];
        }
        return out;
    }
};

// Shift by a ray's projected speed using four-point polynomial interpolation.
void project(const Profile &p, int stride, double offset, double count,
             int size, double *depth) {
    double start = offset - p.first;
    int j = int(std::floor(start));
    double x = start - j;
    double a = -x*(1.-x)*(2.-x)/6.;
    double b = (1.+x)*(1.-x)*(2.-x)/2.;
    double c = (1.+x)*x*(2.-x)/2.;
    double d = -(1.+x)*x*(1.-x)/6.;
    int lo = std::max(0, int(std::ceil((1.-j)/stride)));
    int hi = std::min(size-1, int(std::floor((double(p.y.size())-3.-j)/stride)));
    for (int i = lo; i <= hi; ++i) {
        int k = j+i*stride;
        double f = a*p.y[k-1] + b*p.y[k] + c*p.y[k+1] + d*p.y[k+2];
        depth[i] += count * std::max(0., f);
    }
}

int subdivide(double dx, double goal) {
    return std::max(1, int(std::ceil(dx/goal)));
}
} // namespace

extern "C" void silicon_project(int ns, int na, int ng, int nt, double dv, double order,
                         int mode, const double *shell, const double *weight,
                         const double *path, const double *mu,
                         const double *interval, const double *lines, double *out) {
    Array depth(na*ng);
    Gaussian random_cloud, random_group;
    for (int i = 0; i < ns; ++i) {
        const double *s = shell + 8*i;
        double speed = s[0], groups = s[1], clouds = s[2];
        double b = s[5], bulk = s[6], internal = s[7];
        if (!groups || !clouds || !s[3]) continue;
        double ratio = 1.919*s[4]/(1650.+s[4]);
        double ground = s[3]/(1.+ratio);
        // Three grids resolve the Doppler core, the internal velocity
        // distribution, and the dispersion of group centers respectively.
        double fine = b/order, mid = std::max(fine, internal/order);
        int shift = subdivide(dv, std::max(mid, bulk/2.));
        double h = dv/shift;
        int n2 = subdivide(h, mid);
        double h2 = h/n2;
        int n1 = internal > 0. ? subdivide(h2, fine) : 1;
        double h1 = h2/n1;
        random_cloud.set(internal/h1, n1);
        random_group.set(bulk/h2, n2);
        double margin = 0.;
        for (int j = 0; j < na; ++j)
            margin = std::max(margin, .5*interval[j*ns+i]);

        // Sorted rows give region start, size, velocity offset of the
        // line from its first grid point, f*lambda, and level (0 or 1).
        for (int k = 0; k < nt;) {
            const double *first = lines+5*k++;
            const double *last = first;
            double half = 8.*b + 9.*internal;
            // Combine every pair that can overlap in the same group.
            while (k < nt && lines[5*k] == first[0] &&
                   lines[5*k+2] - last[2] <= 2.*half)
                last = lines+5*k++;
            int start = int(first[0]), size = int(first[1]);
            if (last[2]+half+9.*bulk+margin < 0. ||
                first[2]-half-9.*bulk-margin-speed > (size-1)*dv) continue;

            int lo = int(std::floor((first[2]-8.*b)/h1));
            int hi = int(std::ceil((last[2]+8.*b)/h1));
            Profile cloud{lo, Array(hi-lo+1)};
            for (const double *t = first; t <= last; t += 5) {
                double peak = 1.497364e-15 * t[3]*ground*(t[4] ? ratio : 1.)/b;
                int left = int(std::floor((t[2]-8.*b)/h1));
                int right = int(std::ceil((t[2]+8.*b)/h1));
                for (int j = left; j <= right; ++j) {
                    double z = (j*h1-t[2])/b;
                    cloud.y[j-lo] += peak * std::exp(-z*z);
                }
            }
            for (double &t : cloud.y)
                t = mode == 2 ? t*(2./3) : absorbed(t);
            Profile group = internal > 0. ? random_cloud.smooth(cloud) : std::move(cloud);
            for (double &t : group.y)
                t = mode == 0 ? absorbed(clouds*t) : (2./3)*clouds*t;
            Profile smooth = random_group.smooth(group);
            for (int ray = 0; ray < na; ++ray) {
                int j = ray*ns+i;
                if (path[j] <= 0.) continue;
                // Average the projected velocity gradient along the
                // shell segment. Equal weights reproduce the variance
                // of a uniform distribution even with only two points.
                double length = interval[j] / std::max({b, bulk, internal});
                int n = length < .05 ? 1 : std::max(2, int(std::ceil(2*length)));
                double step = n > 1 ? interval[j]/std::sqrt(double(n)*n-1.) : 0.;
                for (int m = 0; m < n; ++m) {
                    double center = speed*mu[j] + step*(m-.5*(n-1));
                    project(smooth, shift, center/h, groups*path[j]/n,
                            size, depth.data()+ray*ng+start);
                }
            }
        }
    }
    std::fill(out, out+ng, 0.);
    for (int ray = 0; ray < na; ++ray)
        for (int j = 0; j < ng; ++j)
            out[j] += weight[ray] * std::exp(-depth[ray*ng+j]);
}
