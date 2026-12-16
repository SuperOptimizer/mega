/* villa infer_volume.py _estimate_umbilicus_helmholtz_from_slab_grads: per z slab of tiles, the sign-synced unit in-plane phase
   gradient binned to 2D (bin 2 g_step crop voxels), its Helmholtz potential (div grad V = div u, periodic, spectral), smoothed;
   the interior peak of the potential (globally signed by the slabs' interior-minus-rim vote) is the umbilicus of that slab; then a
   robust second-difference smoothing along z. Returns the curve's point count (0: none, a flat slab or too few slabs). */
static void dft2(double *re, double *im, int H, int W, int inv)   /* in place, unnormalised; inv: e^{+i} */
{
    const int M = H > W ? H : W;
    double *tr = malloc(sizeof *tr * (size_t)M), *ti = malloc(sizeof *ti * (size_t)M);
    const double sgn = inv ? 1 : -1;
    for (int pass = 0; pass < 2; pass++) {
        const int L = pass ? H : W, cnt = pass ? W : H;
        double *cr = malloc(sizeof *cr * (size_t)L * (size_t)L), *ci = malloc(sizeof *ci * (size_t)L * (size_t)L);
        for (int k = 0; k < L; k++)
            for (int j = 0; j < L; j++) cr[k * L + j] = cos(2 * M_PI * (double)((int64_t)k * j % L) / L), ci[k * L + j] = sgn * sin(2 * M_PI * (double)((int64_t)k * j % L) / L);
        for (int r = 0; r < cnt; r++) {
            for (int k = 0; k < L; k++) {
                double sr = 0, si = 0;
                for (int j = 0; j < L; j++) {
                    const int64_t o = pass ? (int64_t)j * W + r : (int64_t)r * W + j;
                    sr += re[o] * cr[k * L + j] - im[o] * ci[k * L + j], si += re[o] * ci[k * L + j] + im[o] * cr[k * L + j];
                }
                tr[k] = sr, ti[k] = si;
            }
            for (int k = 0; k < L; k++) {
                const int64_t o = pass ? (int64_t)k * W + r : (int64_t)r * W + k;
                re[o] = tr[k], im[o] = ti[k];
            }
        }
        free(cr), free(ci);
    }
    free(tr), free(ti);
}
static void gauss2(double *a, int H, int W, double sig)   /* scipy gaussian_filter, mode reflect, truncate 4 */
{
    const int R = (int)(4 * sig + 0.5);
    double *k = malloc(sizeof *k * (size_t)(2 * R + 1)), s = 0, *t = malloc(sizeof *t * (size_t)(H > W ? H : W));
    for (int i = -R; i <= R; i++) s += k[i + R] = exp(-0.5 * i * i / (sig * sig));
    for (int i = 0; i <= 2 * R; i++) k[i] /= s;
    for (int pass = 0; pass < 2; pass++) {
        const int L = pass ? H : W, cnt = pass ? W : H;
        for (int r = 0; r < cnt; r++) {
            for (int j = 0; j < L; j++) {
                double v = 0;
                for (int d = -R; d <= R; d++) {
                    int q = j + d;
                    while (q < 0 || q >= L) q = q < 0 ? -q - 1 : 2 * L - q - 1;
                    v += k[d + R] * a[pass ? (int64_t)q * W + r : (int64_t)r * W + q];
                }
                t[j] = v;
            }
            for (int j = 0; j < L; j++) a[pass ? (int64_t)j * W + r : (int64_t)r * W + j] = t[j];
        }
    }
    free(k), free(t);
}
static void erode(const uint8_t *m, uint8_t *o, int H, int W, int it)   /* binary_erosion, cross, border 0 */
{
    uint8_t *a = malloc((size_t)H * W);
    memcpy(o, m, (size_t)H * W);
    for (int k = 0; k < it; k++) {
        memcpy(a, o, (size_t)H * W);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const int64_t i = (int64_t)y * W + x;
                o[i] = a[i] && y > 0 && y < H - 1 && x > 0 && x < W - 1 && a[i - W] && a[i + W] && a[i - 1] && a[i + 1];
            }
    }
    free(a);
}
static void fill_holes(const uint8_t *m, uint8_t *o, int H, int W)   /* binary_fill_holes: background not reaching the border */
{
    uint8_t *r = calloc((size_t)H * W, 1);
    int64_t *st = malloc(sizeof *st * (size_t)H * W), sp = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if ((y == 0 || x == 0 || y == H - 1 || x == W - 1) && !m[(int64_t)y * W + x] && !r[(int64_t)y * W + x]) r[(int64_t)y * W + x] = 1, st[sp++] = (int64_t)y * W + x;
    while (sp) {
        const int64_t i = st[--sp];
        const int y = (int)(i / W), x = (int)(i % W);
        const int64_t nb[4] = {y > 0 ? i - W : -1, y < H - 1 ? i + W : -1, x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1};
        for (int q = 0; q < 4; q++)
            if (nb[q] >= 0 && !m[nb[q]] && !r[nb[q]]) r[nb[q]] = 1, st[sp++] = nb[q];
    }
    for (int64_t i = 0; i < (int64_t)H * W; i++) o[i] = !r[i];
    free(r), free(st);
}
static int cmpdd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pctl(double *v, int64_t n, double p)   /* numpy linear percentile (sorts v) */
{
    qsort(v, (size_t)n, sizeof *v, cmpdd);
    const double r = p / 100 * (double)(n - 1);
    const int64_t i = (int64_t)floor(r);
    return i + 1 < n ? v[i] + (r - (double)i) * (v[i + 1] - v[i]) : v[n - 1];
}
static void solve_dense(double *A, double *b, int n)   /* Gaussian elimination, partial pivoting; b <- x */
{
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (fabs(A[r * n + c]) > fabs(A[p * n + c])) p = r;
        for (int k = 0; k < n; k++) { const double t = A[c * n + k]; A[c * n + k] = A[p * n + k], A[p * n + k] = t; }
        { const double t = b[c]; b[c] = b[p], b[p] = t; }
        for (int r = c + 1; r < n; r++) {
            const double f = A[r * n + c] / A[c * n + c];
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    for (int c = n - 1; c >= 0; c--) {
        double s = b[c];
        for (int k = c + 1; k < n; k++) s -= A[c * n + k] * b[k];
        b[c] = s / A[c * n + c];
    }
}
/* g2: per tile 3 x nb x nb (uy, ux, w) */
static int umbilicus_helmholtz(int n, const uwtile *T, const int8_t *sg, float *const *g2, int64_t S, int gstep, double (**curve)[3])
{
    const int nb = (int)(S / 2 / gstep), pad = 16;
    const double bf = 2.0 * gstep;
    int64_t ymin = INT64_MAX, xmin = INT64_MAX, ymax = INT64_MIN, xmax = INT64_MIN, zmin = INT64_MAX, zmax = INT64_MIN;
    for (int i = 0; i < n; i++) {
        ymin = T[i].o[1] < ymin ? T[i].o[1] : ymin, xmin = T[i].o[2] < xmin ? T[i].o[2] : xmin;
        ymax = T[i].o[1] + S > ymax ? T[i].o[1] + S : ymax, xmax = T[i].o[2] + S > xmax ? T[i].o[2] + S : xmax;
        zmin = T[i].g[0] < zmin ? T[i].g[0] : zmin, zmax = T[i].g[0] > zmax ? T[i].g[0] : zmax;
    }
    const int Hh = (int)ceil((double)(ymax - ymin) / bf) + 2 * pad, Ww = (int)ceil((double)(xmax - xmin) / bf) + 2 * pad;
    int nkeys = 0;
    for (int64_t gz = zmin; gz <= zmax; gz++) {
        int any = 0;
        for (int i = 0; i < n && !any; i++) any = T[i].g[0] == gz;
        nkeys += any;
    }
    if (nkeys < 2 || (Hh - 2 * pad < 24 || Ww - 2 * pad < 24)) return 0;
    const int64_t HW = (int64_t)Hh * Ww;
    double *uy = malloc(sizeof *uy * HW), *ux = malloc(sizeof *ux * HW), *ws = malloc(sizeof *ws * HW), *re = malloc(sizeof *re * HW), *im = malloc(sizeof *im * HW),
           *re2 = malloc(sizeof *re2 * HW), *im2 = malloc(sizeof *im2 * HW), *tmp = malloc(sizeof *tmp * HW);
    uint8_t *fg = malloc((size_t)HW), *fill = malloc((size_t)HW), *er = malloc((size_t)HW);
    double *Vall = malloc(sizeof *Vall * HW * (size_t)nkeys), rz[256], votes[256];
    uint8_t *Fall = malloc((size_t)HW * (size_t)nkeys);
    int np_ = 0, nv = 0;
    for (int64_t gz = zmin; gz <= zmax && np_ < 256; gz++) {
        memset(uy, 0, sizeof *uy * HW), memset(ux, 0, sizeof *ux * HW), memset(ws, 0, sizeof *ws * HW);
        double zc = 0;
        int cnt = 0;
        for (int i = 0; i < n; i++) {
            if (T[i].g[0] != gz) continue;
            zc += T[i].o[0] + 0.5 * S, cnt++;
            const int by = (int)lround((double)(T[i].o[1] - ymin) / bf) + pad, bx = (int)lround((double)(T[i].o[2] - xmin) / bf) + pad;
            for (int a = 0; a < nb; a++)
                for (int b = 0; b < nb; b++) {
                    const int64_t o = (int64_t)(by + a) * Ww + bx + b;
                    uy[o] += sg[i] * g2[i][a * nb + b], ux[o] += sg[i] * g2[i][nb * nb + a * nb + b], ws[o] += g2[i][2 * nb * nb + a * nb + b];
                }
        }
        if (!cnt) continue;
        zc /= cnt;
        int64_t nfg = 0;
        for (int64_t o = 0; o < HW; o++) fg[o] = ws[o] > 1e-3, nfg += fg[o];
        if (nfg < 200) continue;
        int64_t k = 0;
        for (int64_t o = 0; o < HW; o++)
            if (fg[o]) tmp[k++] = ws[o];
        const double wsc = pctl(tmp, k, 90) + 1e-8;
        double my = 0, mx = 0, mb = 0;
        int64_t nva = 0;
        for (int64_t o = 0; o < HW; o++) {
            const double um = hypot(uy[o], ux[o]);
            const int valid = fg[o] && um > 1e-6;
            const double bw = fmin(fmax(ws[o] / wsc, 0), 1);
            re[o] = valid ? uy[o] / um * bw : 0, re2[o] = valid ? ux[o] / um * bw : 0;
            if (valid) my += re[o], mx += re2[o], mb += bw, nva++;
        }
        if (nva && hypot(my / nva, mx / nva) / fmax(mb / nva, 1e-6) > 0.65) continue;
        /* div_hat = i ky F(uy) + i kx F(ux); V = F^-1(div_hat / -(k^2)) */
        memset(im, 0, sizeof *im * HW), memset(im2, 0, sizeof *im2 * HW);
        dft2(re, im, Hh, Ww, 0), dft2(re2, im2, Hh, Ww, 0);
        for (int y = 0; y < Hh; y++)
            for (int x = 0; x < Ww; x++) {
                const int64_t o = (int64_t)y * Ww + x;
                const double ky = 2 * M_PI * (y < (Hh + 1) / 2 ? y : y - Hh) / Hh, kx = 2 * M_PI * (x < (Ww + 1) / 2 ? x : x - Ww) / Ww;
                double dn = -(ky * ky + kx * kx);
                if (!y && !x) dn = 1;
                const double dr = -(ky * im[o] + kx * im2[o]), di = ky * re[o] + kx * re2[o];
                re[o] = dr / dn, im[o] = di / dn;
            }
        dft2(re, im, Hh, Ww, 1);
        double *V = Vall + (int64_t)np_ * HW;
        for (int64_t o = 0; o < HW; o++) V[o] = re[o] / (double)HW;
        gauss2(V, Hh, Ww, 2.5);
        uint8_t *F = Fall + (int64_t)np_ * HW;
        fill_holes(fg, F, Hh, Ww);
        int64_t nf = 0;
        for (int64_t o = 0; o < HW; o++) nf += F[o];
        const int it = (int)fmax(4, fmin(12, (double)((int64_t)sqrt((double)nf) / 8)));
        erode(F, er, Hh, Ww, it);
        double si = 0, so = 0;
        int64_t ni = 0, no = 0;
        for (int64_t o = 0; o < HW; o++) {
            if (er[o]) si += V[o], ni++;
            else if (F[o]) so += V[o], no++;
        }
        if (ni && no) votes[nv++] = si / ni - so / no;
        rz[np_++] = zc;
    }
    int got = 0;
    if (np_ >= (int)fmax(2, (int)(0.15 * nkeys)) && nv) {
        const double med = (qsort(votes, (size_t)nv, sizeof *votes, cmpdd), nv % 2 ? votes[nv / 2] : 0.5 * (votes[nv / 2 - 1] + votes[nv / 2]));
        const double gs = med >= 0 ? 1 : -1;
        double (*ru)[2] = malloc(sizeof *ru * (size_t)np_), *cf = malloc(sizeof *cf * (size_t)np_);
        int nconf = 0;
        for (int p = 0; p < np_; p++) {
            const double *V = Vall + (int64_t)p * HW;
            const uint8_t *F = Fall + (int64_t)p * HW;
            erode(F, er, Hh, Ww, 3);
            double best = -INFINITY, bmax = -INFINITY, fmx = -INFINITY, fmn = INFINITY;
            int64_t bi = 0;
            int anyb = 0;
            for (int64_t o = 0; o < HW; o++) {
                const double s = gs * V[o], sin_ = F[o] ? s : -1e18;
                if (sin_ > best) best = sin_, bi = o;
                if (F[o]) fmx = fmax(fmx, s), fmn = fmin(fmn, s);
                if (F[o] && !er[o]) bmax = fmax(bmax, s), anyb = 1;
            }
            if (!anyb) bmax = fmn;
            ru[p][0] = (double)(bi / Ww), ru[p][1] = (double)(bi % Ww);
            cf[p] = fmax(0, best - bmax) / fmax(fmx - fmn, 1e-6);
            nconf += cf[p] > 0.05;
        }
        if ((double)nconf / np_ >= 0.25) {
            double (*su)[2] = malloc(sizeof *su * (size_t)np_);
            memcpy(su, ru, sizeof *su * (size_t)np_);
            if (np_ >= 4) {
                double *L = calloc((size_t)np_ * (size_t)np_, sizeof *L), *A = malloc(sizeof *A * (size_t)np_ * (size_t)np_), *w = malloc(sizeof *w * (size_t)np_),
                       *b = malloc(sizeof *b * (size_t)np_);
                for (int r = 0; r < np_ - 2; r++) {   /* 12 D2^T D2 */
                    const double d[3] = {1, -2, 1};
                    for (int a = 0; a < 3; a++)
                        for (int c = 0; c < 3; c++) L[(r + a) * np_ + r + c] += 12 * d[a] * d[c];
                }
                for (int p = 0; p < np_; p++) w[p] = fmax(cf[p], 0.05);
                for (int it = 0; it < 6; it++) {
                    for (int ax = 0; ax < 2; ax++) {
                        memcpy(A, L, sizeof *A * (size_t)np_ * (size_t)np_);
                        for (int p = 0; p < np_; p++) A[p * np_ + p] += w[p], b[p] = w[p] * ru[p][ax];
                        solve_dense(A, b, np_);
                        for (int p = 0; p < np_; p++) su[p][ax] = b[p];
                    }
                    for (int p = 0; p < np_; p++) w[p] = fmax(cf[p], 0.02) * fmin(1, 4 / fmax(hypot(su[p][0] - ru[p][0], su[p][1] - ru[p][1]), 1e-6));
                }
                free(L), free(A), free(w), free(b);
            }
            *curve = malloc(sizeof **curve * (size_t)np_);
            for (int p = 0; p < np_; p++)
                (*curve)[p][0] = rz[p], (*curve)[p][1] = (su[p][0] - pad + 0.5) * bf + (double)ymin, (*curve)[p][2] = (su[p][1] - pad + 0.5) * bf + (double)xmin;
            got = np_;
            free(su);
        }
        free(ru), free(cf);
    }
    free(uy), free(ux), free(ws), free(re), free(im), free(re2), free(im2), free(tmp), free(fg), free(fill), free(er), free(Vall), free(Fall);
    return got;
}
