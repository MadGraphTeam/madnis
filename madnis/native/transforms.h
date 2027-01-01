// Splines of the coupling blocks and their gradients.
//
// This file is shared between the CPU kernels, where F is a vector with one entry per sample, and
// the CUDA kernels, where F is a single number. It needs the functions select, vexp, vlog, vlog1p,
// vsqrt and vabs for the type F, and the macro MADNIS_FUNC. S is the scalar type.
//
// Every spline has the functions
//   forward:  evaluates the spline for x and fills the tape t
//   backward: computes the gradients from the tape, for given gradients gy, gl of the outputs
// The parameters p(k) are the unnormalized outputs of the subnet. t.prob(k) has space for all
// parameters and can be the same memory as p(k), t.sel(k) has space for TAPE numbers. With inv, the
// inverse of the spline is evaluated. Its gradients follow from the ones of the spline itself: for
// y = g(x, a), the inverse has dx = (dy - dg/da da) / (dg/dx).

namespace madnis {

template <class S> struct Bounds {
    S low, high, min_width, min_height, min_derivative;
};

template <class F, class S> MADNIS_FUNC F clamp(F x, S low, S high) {
    x = select(x < low, F(x * S(0) + low), x);
    return select(x > high, F(x * S(0) + high), x);
}

// normalized bin sizes from unnormalized ones
template <class F, class S, class In, class Out>
MADNIS_FUNC void softmax(int n, const In& in, const Out& out, int offset) {
    F max = in(offset);
    for (int k = 1; k < n; ++k) {
        const F v = in(offset + k);
        max = select(v > max, v, max);
    }
    F sum = max * S(0);
    for (int k = 0; k < n; ++k) {
        const F e = vexp(F(in(offset + k) - max));
        out(offset + k) = e;
        sum = sum + e;
    }
    const F norm = S(1) / sum;
    for (int k = 0; k < n; ++k) out(offset + k) = out(offset + k) * norm;
}

// gradient of the softmax, where grad(k) returns the gradient of the normalized bin size k
template <class F, class S, class Prob, class Grad, class Out>
MADNIS_FUNC void softmax_backward(int n, const Prob& prob, const Grad& grad, const Out& out, int offset) {
    F mean = prob(offset) * S(0);
    for (int k = 0; k < n; ++k) {
        const F g = grad(k);
        out(offset + k) = g;
        mean = mean + g * prob(offset + k);
    }
    for (int k = 0; k < n; ++k) out(offset + k) = prob(offset + k) * (out(offset + k) - mean);
}

// Rational quadratic spline [1906.04032]
// parameters: widths (bins), heights (bins), derivatives (bins + 1)
template <class F, class S> struct RationalQuadratic {
    static constexpr MADNIS_FUNC int params(int bins) { return 3 * bins + 1; }
    static constexpr int TAPE = 8;

    template <class In, class Tape>
    static MADNIS_FUNC void forward(
        const Bounds<S>& c, int bins, bool inv, F x, const In& p, const Tape& t, F& y, F& logdet
    ) {
        softmax<F, S>(bins, p, t.prob, 0);
        softmax<F, S>(bins, p, t.prob, bins);
        const S span = c.high - c.low, norm = S(1) / (c.min_derivative + S(0.69314718055994530942));
        const S fw = 1 - c.min_width * bins, fh = 1 - c.min_height * bins;
        const F zero = x * S(0);
        x = clamp(x, c.low, c.high);
        F w = c.min_width + fw * t.prob(0), h = c.min_height + fh * t.prob(bins);
        F x0 = zero + c.low, y0 = x0, idx = zero, sum_w = w, sum_h = h;
        F u0 = p(2 * bins), u1 = p(2 * bins + 1);
        for (int k = 1; k < bins; ++k) {
            const F wk = c.min_width + fw * t.prob(k), hk = c.min_height + fh * t.prob(bins + k);
            const F xk = span * sum_w + c.low, yk = span * sum_h + c.low;
            const auto above = x >= (inv ? yk : xk);
            x0 = select(above, xk, x0);
            y0 = select(above, yk, y0);
            w = select(above, wk, w);
            h = select(above, hk, h);
            u0 = select(above, F(p(2 * bins + k)), u0);
            u1 = select(above, F(p(2 * bins + k + 1)), u1);
            idx = select(above, F(zero + S(k)), idx);
            sum_w = sum_w + wk;
            sum_h = sum_h + hk;
        }
        w = w * span;
        h = h * span;
        const F e0 = vexp(F(-vabs(u0))), e1 = vexp(F(-vabs(u1)));
        const F d0 = (c.min_derivative + vlog1p(e0) + select(u0 > S(0), u0, zero)) * norm;
        const F d1 = (c.min_derivative + vlog1p(e1) + select(u1 > S(0), u1, zero)) * norm;
        const F s = h / w, r = d0 + d1 - S(2) * s;
        F z;
        if (inv) {
            const F dy = x - y0;
            const F a = dy * r + h * (s - d0), b = h * d0 - dy * r, q = -s * dy;
            // The discriminant can only be negative because of rounding errors. The choice between two
            // equivalent expressions for the solution avoids differences between similar numbers
            const F disc = b * b - S(4) * a * q, root = vsqrt(select(disc > S(0), disc, zero));
            z = select(b >= S(0), F(S(2) * q), F(root - b)) / select(b >= S(0), F(-b - root), F(S(2) * a));
        } else {
            z = (x - x0) / w;
        }
        z = clamp(z, S(0), S(1));
        const F z1 = S(1) - z, u = z * z1, den = s + r * u;
        const F num = d1 * z * z + S(2) * s * u + d0 * z1 * z1;
        y = inv ? F(x0 + z * w) : F(y0 + h * (s * z * z + d0 * u) / den);
        y = clamp(y, c.low, c.high);
        const F det = s / den;
        logdet = vlog(F(det * det * num));
        if (inv) logdet = -logdet;
        // derivative of softplus
        t.sel(0) = select(u0 > S(0), F(S(1) / (S(1) + e0)), F(e0 / (S(1) + e0))) * norm;
        t.sel(1) = select(u1 > S(0), F(S(1) / (S(1) + e1)), F(e1 / (S(1) + e1))) * norm;
        t.sel(2) = d0;
        t.sel(3) = d1;
        t.sel(4) = w;
        t.sel(5) = h;
        t.sel(6) = z;
        t.sel(7) = idx;
    }

    template <class Tape, class Out>
    static MADNIS_FUNC void backward(
        const Bounds<S>& c, int bins, bool inv, F gy, F gl, const Tape& t, const Out& gp, F& gx
    ) {
        const S span = c.high - c.low;
        const S fw = (1 - c.min_width * bins) * span, fh = (1 - c.min_height * bins) * span;
        const F d0 = t.sel(2), d1 = t.sel(3), w = t.sel(4), h = t.sel(5), z = t.sel(6), idx = t.sel(7);
        const F iw = S(1) / w, s = h * iw, r = d0 + d1 - S(2) * s;
        const F z1 = S(1) - z, u = z * z1, iden = S(1) / (s + r * u);
        const F frac = (s * z * z + d0 * u) * iden;
        const F inum = S(1) / (d1 * z * z + S(2) * s * u + d0 * z1 * z1);
        const F dnum = S(2) * (d1 * z - d0 * z1 + s * (S(1) - S(2) * z));
        if (inv) {
            const F idydx = S(1) / (s * s * iden * iden) * inum;
            const F dl = (dnum * inum - S(2) * r * (S(1) - S(2) * z) * iden) * iw;
            const F a = (gy - gl * dl) * idydx;
            gx = a;
            gy = -a;
            gl = -gl;
        }
        const F g_frac = gy * h * iden, g_num = gl * inum;
        const F g_den = -g_frac * frac - S(2) * gl * iden;
        const F g_s = g_frac * z * z + g_num * S(2) * u + S(2) * gl / s + g_den * (S(1) - S(2) * u);
        const F g_u = g_frac * d0 + g_num * S(2) * s + g_den * r;
        const F g_z = g_frac * S(2) * s * z + g_num * S(2) * (d1 * z - d0 * z1) + g_u * (S(1) - S(2) * z);
        const F g_d0 = (g_frac * u + g_num * z1 * z1 + g_den * u) * t.sel(0);
        const F g_d1 = (g_num * z * z + g_den * u) * t.sel(1);
        const F g_x = g_z * iw, g_w = -(g_s * s + g_z * z) * iw, g_h = gy * frac + g_s * iw;
        if (!inv) gx = g_x;
        const F zero = z * S(0);
        // sizes of the bins below only shift the position, the bin itself changes its size
        softmax_backward<F, S>(bins, t.prob, [&](int k) -> F {
            return fw * select(idx > S(k), F(-g_x), select(idx == S(k), g_w, zero));
        }, gp, 0);
        softmax_backward<F, S>(bins, t.prob, [&](int k) -> F {
            return fh * select(idx > S(k), gy, select(idx == S(k), g_h, zero));
        }, gp, bins);
        for (int k = 0; k <= bins; ++k)
            gp(2 * bins + k) = select(idx == S(k), g_d0, select(idx == S(k - 1), g_d1, zero));
    }
};

// Quadratic spline [1808.03856], the density is linear in every bin and continuous
// parameters: widths (bins), density at the bin edges (bins + 1)
template <class F, class S> struct Quadratic {
    static constexpr MADNIS_FUNC int params(int bins) { return 2 * bins + 1; }
    static constexpr int TAPE = 6;

    template <class In, class Tape>
    static MADNIS_FUNC void forward(
        const Bounds<S>& c, int bins, bool inv, F x, const In& p, const Tape& t, F& y, F& logdet
    ) {
        softmax<F, S>(bins, p, t.prob, 0);
        const S span = c.high - c.low, fw = 1 - c.min_width * bins;
        const F zero = x * S(0);
        x = (clamp(x, c.low, c.high) - c.low) / span;
        F max = p(bins);
        for (int k = 1; k <= bins; ++k) max = select(p(bins + k) > max, F(p(bins + k)), max);
        for (int k = 0; k <= bins; ++k) t.prob(bins + k) = vexp(F(p(bins + k) - max));
        F area = zero;
        for (int k = 0; k < bins; ++k)
            area = area + S(0.5) * (t.prob(bins + k) + t.prob(bins + k + 1)) * (c.min_width + fw * t.prob(k));
        const F norm = (1 - c.min_height) / area;
        F w = c.min_width + fw * t.prob(0);
        F v0 = c.min_height + norm * t.prob(bins), v1 = c.min_height + norm * t.prob(bins + 1);
        F x0 = zero, y0 = zero, idx = zero, sum_x = w, sum_y = S(0.5) * (v0 + v1) * w, last = v1;
        for (int k = 1; k < bins; ++k) {
            const F wk = c.min_width + fw * t.prob(k), next = c.min_height + norm * t.prob(bins + k + 1);
            const auto above = x >= (inv ? sum_y : sum_x);
            x0 = select(above, sum_x, x0);
            y0 = select(above, sum_y, y0);
            w = select(above, wk, w);
            v0 = select(above, last, v0);
            v1 = select(above, next, v1);
            idx = select(above, F(zero + S(k)), idx);
            sum_x = sum_x + wk;
            sum_y = sum_y + S(0.5) * (last + next) * wk;
            last = next;
        }
        const F a = v1 - v0;
        F z;
        if (inv) {
            const F q = (x - y0) / w;
            const F disc = v0 * v0 + S(2) * a * q;
            z = S(2) * q / (v0 + vsqrt(select(disc > S(0), disc, zero)));
        } else {
            z = (x - x0) / w;
        }
        z = clamp(z, S(0), S(1));
        y = inv ? F(x0 + w * z) : F(y0 + w * z * (v0 + S(0.5) * a * z));
        y = clamp(F(c.low + span * y), c.low, c.high);
        logdet = vlog(F(v0 + a * z));
        if (inv) logdet = -logdet;
        t.sel(0) = norm;
        t.sel(1) = v0;
        t.sel(2) = v1;
        t.sel(3) = w;
        t.sel(4) = z;
        t.sel(5) = idx;
    }

    template <class Tape, class Out>
    static MADNIS_FUNC void backward(
        const Bounds<S>& c, int bins, bool inv, F gy, F gl, const Tape& t, const Out& gp, F& gx
    ) {
        const S span = c.high - c.low, fw = 1 - c.min_width * bins;
        const F norm = t.sel(0), v0 = t.sel(1), v1 = t.sel(2), w = t.sel(3), z = t.sel(4), idx = t.sel(5);
        const F a = v1 - v0, density = v0 + a * z, idensity = S(1) / density, iw = S(1) / w;
        const F zero = z * S(0);
        gy = gy * span;
        if (inv) {
            const F b = (gy - gl * a * idensity * iw) * idensity;
            gx = b / span;
            gy = -b;
            gl = -gl;
        }
        const F gd = gl * idensity;
        const F g_z = gy * w * density + gd * a, g_x = g_z * iw;
        const F g_w = gy * z * (v0 + S(0.5) * a * z) - g_x * z;
        const F g_v0 = gy * w * z * (S(1) - S(0.5) * z) + gd * (S(1) - z);
        const F g_v1 = gy * w * S(0.5) * z * z + gd * z;
        if (!inv) gx = g_x / span;
        // gradients of the density at the edges, before and after the normalization
        F sum = zero, half = zero;
        for (int k = 0; k <= bins; ++k) {
            F g = half + select(idx == S(k), g_v0, select(idx == S(k - 1), g_v1, zero));
            if (k < bins) {
                half = select(idx > S(k), F(gy * S(0.5) * (c.min_width + fw * t.prob(k))), zero);
                g = g + half;
            }
            gp(bins + k) = g;
            sum = sum + g * t.prob(bins + k);
        }
        const F g_area = -sum * norm * norm / (1 - c.min_height);
        half = zero;
        for (int k = 0; k <= bins; ++k) {
            F g = norm * gp(bins + k) + half;
            if (k < bins) {
                half = g_area * S(0.5) * (c.min_width + fw * t.prob(k));
                g = g + half;
            }
            gp(bins + k) = g * t.prob(bins + k);
        }
        softmax_backward<F, S>(bins, t.prob, [&](int k) -> F {
            const F mean = S(0.5) * (t.prob(bins + k) + t.prob(bins + k + 1));
            const F below = -g_x + gy * (c.min_height + norm * mean);
            return fw * (g_area * mean + select(idx > S(k), below, select(idx == S(k), g_w, zero)));
        }, gp, 0);
    }
};

// Affine spline [1808.03856], the density is constant in every bin. All bins have the same width
// parameters: heights (bins)
template <class F, class S> struct Affine {
    static constexpr MADNIS_FUNC int params(int bins) { return bins; }
    static constexpr int TAPE = 3;

    template <class In, class Tape>
    static MADNIS_FUNC void forward(
        const Bounds<S>& c, int bins, bool inv, F x, const In& p, const Tape& t, F& y, F& logdet
    ) {
        softmax<F, S>(bins, p, t.prob, 0);
        const S span = c.high - c.low, fh = 1 - c.min_height * bins, iw = S(1) / S(bins);
        const F zero = x * S(0);
        x = (clamp(x, c.low, c.high) - c.low) / span;
        F h = c.min_height + fh * t.prob(0), y0 = zero, idx = zero, sum = h;
        for (int k = 1; k < bins; ++k) {
            const F hk = c.min_height + fh * t.prob(k);
            const auto above = x >= (inv ? sum : F(zero + S(k) * iw));
            y0 = select(above, sum, y0);
            h = select(above, hk, h);
            idx = select(above, F(zero + S(k)), idx);
            sum = sum + hk;
        }
        const F z = clamp(inv ? F((x - y0) / h) : F(x * S(bins) - idx), S(0), S(1));
        y = inv ? F((idx + z) * iw) : F(y0 + h * z);
        y = clamp(F(c.low + span * y), c.low, c.high);
        logdet = vlog(F(h * S(bins)));
        if (inv) logdet = -logdet;
        t.sel(0) = h;
        t.sel(1) = z;
        t.sel(2) = idx;
    }

    template <class Tape, class Out>
    static MADNIS_FUNC void backward(
        const Bounds<S>& c, int bins, bool inv, F gy, F gl, const Tape& t, const Out& gp, F& gx
    ) {
        const S span = c.high - c.low, fh = 1 - c.min_height * bins;
        const F h = t.sel(0), z = t.sel(1), idx = t.sel(2), zero = z * S(0);
        if (inv) {
            const F a = gy / (h * S(bins));
            gx = a;
            gy = -a;
            gl = -gl;
        } else {
            gx = gy * h * S(bins);
        }
        gy = gy * span;
        const F g_h = gy * z + gl / h;
        softmax_backward<F, S>(bins, t.prob, [&](int k) -> F {
            return fh * select(idx > S(k), gy, select(idx == S(k), g_h, zero));
        }, gp, 0);
    }
};

} // namespace madnis
