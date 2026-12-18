/* mega2's network: nwc's nt_mega2 with mega-owned, named parameters. See unet2.h. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "unet2.h"

static struct { nt p; char *name; } *REG;
static int NREG, CREG;
static int64_t NPAR;

static nt u2par(void *ctx, const char *name, int rank, const int64_t *sh, int init, double a)
{
    (void)ctx;
    char nm[256];
    snprintf(nm, sizeof nm, "m2.%s", name);
    for (int i = NREG - 1; i >= 0; i--)
        if (!strcmp(REG[i].name, nm)) {
            for (int k = 0; k < rank; k++)
                if (nt_dim(REG[i].p, k) != sh[k]) { fprintf(stderr, "unet2: %s: shape changed\n", nm); exit(1); }
            return REG[i].p;
        }
    nt p = nt_param(nm, rank, sh);
    const uint64_t seed = (uint64_t)NREG + 1;
    if (init == NT_M2_ONE) nt_init_uniform(p, 1, 1, 0);
    else if (init == NT_M2_HE) nt_init_he(p, (int64_t)a, seed);
    else if (init == NT_M2_NORMAL) nt_init_normal(p, a, seed);
    if (NREG == CREG) REG = realloc(REG, sizeof *REG * (size_t)(CREG = CREG ? 2 * CREG : 256));
    REG[NREG].p = p, REG[NREG].name = strdup(nm), NREG++;
    NPAR += nt_numel(p);
    return p;
}
const nt_mega2_cfg *unet2_cfg(void)
{
    static nt_mega2_cfg c;
    static int init;
    if (!init) {
        init = 1;
        nt_mega2_defaults(&c);
        const char *e = getenv("MEGA2_BLOCKS");
        if (e) c.blocks = atoi(e);
        c.out = U2_NOUT;
    }
    return &c;
}
nt unet2_forward(nt x, nt_mega2_out *o) { return nt_mega2_forward(unet2_cfg(), x, o, u2par, nullptr); }
int unet2_params(nt *p, const char **names)
{
    for (int i = 0; i < NREG; i++) {
        if (p) p[i] = REG[i].p;
        if (names) names[i] = REG[i].name;
    }
    return NREG;
}
int64_t unet2_count(void) { return NPAR; }
void unet2_norm(const uint8_t *u, int64_t n, float *dst)
{
    double s = 0, q = 0, sa = 0, qa = 0;
    int64_t k = 0;
    for (int64_t i = 0; i < n; i++) {
        const double v = u[i];
        sa += v, qa += v * v;
        if (u[i]) s += v, q += v * v, k++;
    }
    const int fg = k > 1000;
    const double nn = fg ? (double)k : (double)n, mu = (fg ? s : sa) / nn, sd = fmax(sqrt(fmax((fg ? q : qa) / nn - mu * mu, 0)), 1e-6);
    for (int64_t i = 0; i < n; i++) dst[i] = (float)((u[i] - mu) / sd);
}
