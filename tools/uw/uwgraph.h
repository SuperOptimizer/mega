/* uwgraph.h: the robust graph-offset solver and the Z2 sign solver of villa's winding models (78180bea4), in C */
#pragma once
#include <stdint.h>

typedef struct {
    int iterations;        /* IRLS rounds (>= 1) */
    double huber;          /* edge Huber scale (turns) */
    double prior_weight, prior_huber, max_correction;
    int maxiter;           /* CG iterations per round */
    double rtol;
    int init_from_mst;
} uw_graph_cfg;

/* solve offset[v] - offset[u] = delta per edge, weighted, robust (IRLS Huber, Jacobi-CG); invalid edges dropped. solved[n];
   residual[m] (optional) over the input edges; degree[n]. Returns the valid edge count, -1 out of memory. */
int uw_graph_offsets(int n, int m, const int *eu, const int *ev, const double *delta, const double *w, const double *prior, const uw_graph_cfg *c,
                     double *solved, double *residual, int64_t *degree);
/* tile signs sigma in {+1, -1} from weighted edges (u, v, s_uv, w): a maximum-weight spanning forest, then local flips;
   returns the frustrated edge count */
int uw_z2_signs(int n, int m, const int *eu, const int *ev, const int8_t *s, const double *w, int8_t *sign);
