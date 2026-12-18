/* mega2's student (src/unet2.c) outside fine-tuning: `mega unet2` (a build / timing check) and, next, `mega distill` (S1). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nt.h"
#include "mega.h"
#include "unet2.h"

/* mega unet2 [P (64)] [steps (3)] [--infer]: the student at 1 x P^3 on random u8-like input: its parameters, then steps of
   training (AdamW; MSE of the heads to 0, a stand-in) or of inference, the wall time of each */
int cmd_unet2(int argc, char **argv)
{
    int64_t P = argc > 2 ? atoll(argv[2]) : 64;
    const int steps = argc > 3 ? atoi(argv[3]) : 3, infer = argc > 4 && !strcmp(argv[4], "--infer");
    if (P % 32) return fprintf(stderr, "mega unet2: P %lld (a multiple of 32)\n", (long long)P), 2;
    const int64_t n = P * P * P;
    float *x = nt_host_alloc((size_t)n * sizeof *x), *l = nt_host_alloc(sizeof *l);
    uint64_t r = 88172645463325252ull;
    for (int64_t i = 0; i < n; i++) r ^= r << 13, r ^= r >> 7, r ^= r << 17, x[i] = (float)((double)(r >> 11) / 9007199254740992.0 * 2 - 1);
    nt_mega2_out o;
    nt_step_begin();
    (void)unet2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), &o);
    nt_step_end();
    const int np = unet2_params(nullptr, nullptr);
    nt *p = malloc(sizeof *p * (size_t)np), *g = malloc(sizeof *g * (size_t)np);
    unet2_params(p, nullptr);
    printf("mega unet2: %d tensors, %.2fM parameters, P %lld, %s\n", np, (double)unet2_count() / 1e6, (long long)P, infer ? "inference" : "training");
    fflush(stdout);
    nt_opt opt = {0};
    if (!infer) nt_opt_init(&opt, NT_ADAMW, np, p), opt.lr = 1e-4;
    for (int s = 0; s < steps; s++) {
        const double t0 = now();
        nt_step_begin();
        nt h = unet2_forward(nt_input_ref(NT_F32, 5, (int64_t[]){1, 1, P, P, P}, x), &o);
        nt L = nt_mean_all(nt_square(h));
        if (!infer) nt_grad(L, np, p, g), nt_opt_step(&opt, g);
        nt_out(L, l);
        nt_step_end();
        printf("step %d: loss %.6g, %.1f ms\n", s + 1, (double)*l, (now() - t0) * 1e3);
        fflush(stdout);
    }
    if (!infer) nt_opt_free(&opt);
    free(p), free(g);
    nt_free_all();
    return 0;
}
