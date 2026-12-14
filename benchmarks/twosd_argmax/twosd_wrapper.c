/* Serial, fixed-sample RHS-only adapter. Python owns pool membership and LRU.
 * Slot m maps to basis m, sigma m, lambda m, and delta row m. */
#include <limits.h>
#include <stdint.h>
#include "stoc.h"

long MEM_USED = 0;  /* required by utility.c */
_Static_assert(sizeof(size_t) >= 8, "The matched experiment needs 64-bit sizes");

typedef struct {
    int capacity;
    numType num;
    coordType coord;
    omegaType omega;
    basisType basis;
    sigmaType sigma;
    lambdaType lambda;
    deltaType delta;
    oneBasis *entries;
    double *scenarios, *piCx;
} Pool;

void twosd_free(Pool *p) {
    if (!p) return;
    for (int m = 0; m < p->basis.cnt; ++m) {
        free(p->basis.obsFeasible[m]);
        free(p->delta.vals[m]);  /* no random C, hence no nested piC allocation */
        free(p->sigma.vals[m].piC);
        free(p->lambda.vals[m]);
    }
    free(p->entries);
    free(p->basis.vals);
    free(p->basis.obsFeasible);
    free(p->sigma.vals);
    free(p->sigma.lambdaIdx);
    free(p->lambda.vals);
    free(p->delta.vals);
    free(p->piCx);
    free(p->coord.rvRows);
    free(p->scenarios);
    free(p->omega.vals);
    free(p);
}

/* Arrays from Python are contiguous and zero-based. twoSD vectors start at 1.
 * Both stochastic inputs are already projected onto the same k RHS rows. */
Pool *twosd_init(int n, int capacity, int k, int d, const double *sample) {
    if (!sample || n <= 0 || capacity <= 0 || k <= 0 || d <= 0 ||
        k == INT_MAX || d == INT_MAX ||
        (size_t)n > INT_MAX / sizeof(pixbCType) || /* legacy log_alloc size */
        (size_t)n > SIZE_MAX / sizeof(double) / ((size_t)k + 1)) return NULL;

    Pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->capacity = capacity;
    p->num.rows = p->num.rvRowCnt = p->num.rvbOmCnt = k;
    p->num.cntCcols = d;
    p->omega.cnt = n;
    p->omega.numRV = k;
    p->coord.rvRows = p->coord.rvbOmRows = calloc(k + 1, sizeof(int));
    p->scenarios = calloc((size_t)n * (k + 1), sizeof(double));
    p->omega.vals = calloc(n, sizeof(vector));
    p->entries = calloc(capacity, sizeof(oneBasis));
    p->basis.vals = calloc(capacity, sizeof(oneBasis *));
    p->basis.obsFeasible = calloc(capacity, sizeof(BOOL *));
    p->sigma.vals = calloc(capacity, sizeof(pixbCType));
    p->sigma.lambdaIdx = calloc(capacity, sizeof(int));
    p->lambda.vals = calloc(capacity, sizeof(vector));
    p->delta.vals = calloc(capacity, sizeof(pixbCType *));
    p->piCx = calloc(capacity, sizeof(double));
    if (!p->coord.rvRows || !p->scenarios || !p->omega.vals || !p->entries ||
        !p->basis.vals || !p->basis.obsFeasible || !p->sigma.vals ||
        !p->sigma.lambdaIdx || !p->lambda.vals || !p->delta.vals || !p->piCx) {
        twosd_free(p);
        return NULL;
    }
    for (int j = 1; j <= k; ++j) p->coord.rvRows[j] = j;
    for (size_t i = 0; i < (size_t)n; ++i) {
        p->omega.vals[i] = p->scenarios + i * (k + 1);
        memcpy(p->omega.vals[i] + 1, sample + i * k, k * sizeof(double));
    }
    return p;
}

/* Each update contains the final contents of a changed slot. New slots must
 * be contiguous. Intercepts include the bound contributions of reduced costs. */
int twosd_update(Pool *p, size_t count, const int64_t *slots, const double *short_pi,
                 const double *intercept, const double *piC) {
    if (!p || count > (size_t)p->capacity) return -1;
    int n = p->omega.cnt, k = p->num.rvRowCnt, d = p->num.cntCcols;
    for (size_t i = 0; i < count; ++i) {
        if (slots[i] < 0 || slots[i] > p->basis.cnt || slots[i] >= p->capacity) return -1;
        int m = (int)slots[i];
        if (m == p->basis.cnt) {
            p->basis.cnt++;
            p->basis.vals[m] = &p->entries[m];
            p->entries[m].feasFlag = TRUE;
            p->sigma.lambdaIdx[m] = m;
            p->entries[m].sigmaIdx = &p->sigma.lambdaIdx[m];
            p->basis.obsFeasible[m] = calloc(n, sizeof(BOOL));
            p->lambda.vals[m] = calloc(k + 1, sizeof(double));
            p->sigma.vals[m].piC = calloc(d + 1, sizeof(double));
            if (!p->basis.obsFeasible[m] || !p->lambda.vals[m] || !p->sigma.vals[m].piC)
                return -2;
            for (int j = 0; j < n; ++j) p->basis.obsFeasible[m][j] = TRUE;
        }
        memcpy(p->lambda.vals[m] + 1, short_pi + i * k, k * sizeof(double));
        memcpy(p->sigma.vals[m].piC + 1, piC + i * d, d * sizeof(double));
        p->sigma.vals[m].pib = intercept[i];
        free(p->delta.vals[m]);
        calcDelta(&p->num, &p->coord, &p->lambda, &p->delta, n, &p->omega, FALSE, m);
    }
    return 0;
}

/* x is padded with a leading zero. A null subset requests all observations. */
int twosd_select(Pool *p, double *x, size_t count, const int64_t *subset,
                 int64_t *indices, double *scores) {
    if (!p || !p->basis.cnt || (!subset && count != (size_t)p->omega.cnt)) return -1;
    for (int m = 0; m < p->basis.cnt; ++m)
        p->piCx[m] = vXv(p->sigma.vals[m].piC, x, NULL, p->num.cntCcols);
    for (size_t i = 0; i < count; ++i) {
        int64_t obs = subset ? subset[i] : (int64_t)i;
        if (obs < 0 || obs >= p->omega.cnt) return -1;
        indices[i] = computeIstar(&p->num, &p->coord, &p->basis, &p->sigma, &p->delta,
                                  p->piCx, x, p->omega.vals[obs], (int)obs,
                                  p->omega.cnt, FALSE, &scores[i], FALSE);
        if (indices[i] < 0 || !isfinite(scores[i])) return -2;
    }
    return 0;
}
