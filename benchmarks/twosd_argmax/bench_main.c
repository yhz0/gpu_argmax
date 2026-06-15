/*
 * bench_main.c — standalone, CPLEX-free micro-benchmark driver for the twoSD argmax.
 *
 * (New project code, MIT.) It drives the *real* USC twoSD argmax path
 * (stocUpdate.c + utility.c, USC non-commercial — see LICENSE.USC) so that the C
 * baseline of manuscript Table 1 measures the SAME operation the PyTorch benchmark
 * times: compute  pi^T (r(omega) - C x)  for all (scenario, dual) pairs and select
 * the per-scenario argmax.
 *
 * Timed region (mirrors gpu_argmax/scripts/benchmark_argmax.py:120-132):
 *   - build the per-dual constant term piCbarX = pi^T Cbar x once per rep, then
 *   - for every scenario: calcDelta() (builds pi^T (delta r) for all M duals) +
 *     computeIstar() (the O(M) argmax). See README.md for methodology / honesty notes.
 *
 * Usage:  ./bench_twosd N M [reps]
 *         ./bench_twosd --dump N M [reps]   (deterministic; feeds check_argmax.py)
 *
 * SSN-shaped constants match gpu_argmax/benchmarks/argmax.c: rows(m2)=175, K=86.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "stoc.h"

/* utility.c declares `extern long MEM_USED`; provide its single definition here. */
long MEM_USED = 0;

/* ---- SSN-shaped problem constants ---- */
#define M2_ROWS      175    /* full second-stage dual dimension (num->rows)            */
#define K_RV          86    /* number of stochastic RHS components                     */
#define CC_COLS       89    /* representative # transfer-matrix nonzero cols (cntCcols) */
#define DEFAULT_REPS  10
#define DUMP_SEED     12345u

static double frand(void) { return (double) rand() / (double) RAND_MAX; }

/* Everything needed to run the timed kernel, all synthesized outside the timed region. */
typedef struct {
    numType    *num;
    coordType  *coord;
    lambdaType *lambda;
    sigmaType  *sigma;
    deltaType  *delta;     /* delta->vals[m] is a reused length-1 column (deltaRowLength=1) */
    omegaType  *omega;     /* omega->vals[0] is refilled per scenario                       */
    basisType  *basis;     /* hand-built (avoids randCost.c / newBasisType)                 */
    vector      Xvect;     /* 1-indexed [1..CC] first-stage decision                        */
    vector      piCbarX;   /* [0..M-1] per-dual constant, built inside the timed region     */
    double     *scenarios; /* N*K row-major (0-indexed) random realizations                 */
    int N, M;
} Bench;

/* Synthesize the pool with the identity index chain
 * basis m -> sigmaIdx[0]=m -> sigma.lambdaIdx[m]=m -> delta row m, and
 * coord->rvRows == coord->rvbOmRows so delta.pib[m][n] = sum_k omega[n][k]*lambda[m][k]. */
static void setup(Bench *b, int N, int M) {
    int m, j, n;
    b->N = N; b->M = M;

    b->num = (numType *) calloc(1, sizeof(numType));
    b->num->rows     = M2_ROWS;
    b->num->rvbOmCnt = K_RV;
    b->num->rvRowCnt = K_RV;
    b->num->rvCOmCnt = 0;            /* SSN: all randomness in RHS -> delta.piC == NULL */
    b->num->cntCcols = CC_COLS;
    b->num->prevCols = CC_COLS;
    b->num->cols     = CC_COLS;

    b->coord = (coordType *) calloc(1, sizeof(coordType));
    b->coord->rvbOmRows = (intvec) calloc(K_RV + 1, sizeof(int));
    b->coord->rvRows    = (intvec) calloc(K_RV + 1, sizeof(int));
    for (j = 1; j <= K_RV; j++) {
        int row = M2_ROWS - K_RV + j;          /* contiguous tail rows, like argmax.c:43 */
        b->coord->rvbOmRows[j] = row;
        b->coord->rvRows[j]    = row;
    }
    b->coord->CCols = (intvec) calloc(CC_COLS + 1, sizeof(int));
    for (j = 1; j <= CC_COLS; j++) b->coord->CCols[j] = j;
    b->coord->rvCOmCols = NULL;
    b->coord->rvCOmRows = NULL;
    b->coord->rvOffset  = (intvec) calloc(3, sizeof(int));   /* {0,0,0}; only read if phiLength>0 */

    b->lambda = newLambda(M, M, K_RV);
    for (m = 0; m < M; m++)
        for (j = 1; j <= K_RV; j++) b->lambda->vals[m][j] = frand();

    b->sigma = newSigma(M, CC_COLS, M);
    for (m = 0; m < M; m++) {
        b->sigma->vals[m].pib = frand();
        for (j = 1; j <= CC_COLS; j++) b->sigma->vals[m].piC[j] = frand();
        b->sigma->lambdaIdx[m] = m;
        b->sigma->ck[m]        = 0;
    }

    b->delta = newDelta(M);
    for (m = 0; m < M; m++)
        b->delta->vals[m] = (pixbCType *) calloc(1, sizeof(pixbCType));  /* length-1 reused col */

    b->omega = newOmega(K_RV, 1);
    b->omega->cnt     = 1;
    b->omega->vals[0] = (vector) calloc(K_RV + 1, sizeof(double));
    b->omega->weights[0] = 1;

    b->basis = (basisType *) calloc(1, sizeof(basisType));
    b->basis->cnt      = M;
    b->basis->basisDim = M2_ROWS;
    b->basis->obsFeasible = (BOOL **) calloc(M, sizeof(BOOL *));
    b->basis->vals        = (oneBasis **) calloc(M, sizeof(oneBasis *));
    for (m = 0; m < M; m++) {
        b->basis->obsFeasible[m] = (BOOL *) calloc(1, sizeof(BOOL));
        b->basis->obsFeasible[m][0] = TRUE;
        oneBasis *B = (oneBasis *) calloc(1, sizeof(oneBasis));
        B->feasFlag  = TRUE;
        B->ck        = 0;
        B->phiLength = 0;
        B->sigmaIdx  = (intvec) calloc(1, sizeof(int));
        B->sigmaIdx[0] = m;
        B->omegaIdx  = NULL;          /* only read when phiLength>0 */
        B->weight    = 1;
        b->basis->vals[m] = B;
    }

    b->Xvect = (vector) calloc(CC_COLS + 1, sizeof(double));
    for (j = 1; j <= CC_COLS; j++) b->Xvect[j] = frand();

    b->piCbarX = (vector) calloc(M, sizeof(double));

    b->scenarios = (double *) malloc((size_t) N * K_RV * sizeof(double));
    for (n = 0; n < N; n++)
        for (j = 0; j < K_RV; j++) b->scenarios[(size_t) n * K_RV + j] = frand();
}

/* The per-rep constant term, built INSIDE the timed region (mirrors PyTorch's
 * once-per-call constant). piCbarX[m] = pi_m^T Cbar x = vXv(sigma.piC[m], x). */
static void build_piCbarX(Bench *b) {
    int m;
    for (m = 0; m < b->M; m++)
        b->piCbarX[m] = vXv(b->sigma->vals[m].piC, b->Xvect, b->coord->CCols, b->num->cntCcols);
}

/* One timed sweep over all N scenarios: build delta column 0 + argmax per scenario. */
static double run_scenarios(Bench *b, int dump) {
    int n;
    double argmax, checksum = 0.0;
    for (n = 0; n < b->N; n++) {
        memcpy(b->omega->vals[0] + 1, &b->scenarios[(size_t) n * K_RV], K_RV * sizeof(double));
        calcDelta(b->num, b->coord, b->lambda, b->delta, 1, b->omega, TRUE, 0);
        int istar = computeIstar(b->num, b->coord, b->basis, b->sigma, b->delta,
                                 b->piCbarX, b->Xvect, b->omega->vals[0],
                                 0, b->M, FALSE, &argmax, FALSE);
        checksum += argmax + istar;
        if (dump) printf("RESULT %d %d %.12f\n", n, istar, argmax);
    }
    return checksum;
}

static void run_timing(int N, int M, int reps) {
    Bench b;
    double total_ms = 0.0, checksum = 0.0;

    printf("Running twoSD argmax benchmark (N=%d, M=%d, replications=%d)\n", N, M, reps);
    printf("Problem dimensions: m_2=%d, K=%d, cntCcols=%d\n", M2_ROWS, K_RV, CC_COLS);

    setup(&b, N, M);

    for (int rep = 0; rep < reps; rep++) {
        clock_t t0 = clock();
        build_piCbarX(&b);                 /* constant term, once per rep, IN timing */
        checksum += run_scenarios(&b, 0);
        clock_t t1 = clock();
        double ms = (double) (t1 - t0) / CLOCKS_PER_SEC * 1000.0;
        total_ms += ms;
        if (rep == 0) printf("First run completed in %.2f ms\n", ms);
    }

    double avg_ms = total_ms / reps;
    double thrpt  = ((double) N * reps * 1000.0) / total_ms;
    printf("\nResults:\n");
    printf("  Average time: %.2f ms\n", avg_ms);          /* greppable by run_scaling_benchmark.sh */
    printf("  Total time: %.2f ms\n", total_ms);
    printf("  Throughput: %.0f scenarios/sec\n", thrpt);
    printf("  Argmax operations: %ld\n", (long) N * reps);
    printf("  Checksum: %.6f\n", checksum);                /* defeats dead-code elimination */
}

static void run_dump(int N, int M) {
    Bench b;
    int m, n, k;
    setup(&b, N, M);
    build_piCbarX(&b);

    printf("DUMP %d %d %d\n", N, M, K_RV);
    for (m = 0; m < M; m++) {
        printf("LAMBDA %d", m);
        for (k = 1; k <= K_RV; k++) printf(" %.12f", b.lambda->vals[m][k]);
        printf("\n");
    }
    for (m = 0; m < M; m++)
        printf("SIGMA %d %.12f %.12f\n", m, b.sigma->vals[m].pib, b.piCbarX[m]);
    for (n = 0; n < N; n++) {
        printf("OMEGA %d", n);
        for (k = 0; k < K_RV; k++) printf(" %.12f", b.scenarios[(size_t) n * K_RV + k]);
        printf("\n");
    }
    run_scenarios(&b, 1);   /* prints RESULT <n> <istar> <argmaxval> */
}

int main(int argc, char *argv[]) {
    int dump = 0, argi = 1;
    if (argc >= 2 && strcmp(argv[1], "--dump") == 0) { dump = 1; argi = 2; }

    int need = dump ? argi + 2 : argi + 2;   /* N M required; reps optional */
    if (argc < need) {
        printf("Usage: %s [--dump] <N_scenarios> <M_dual_vectors> [num_replications]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[argi]);
    int M = atoi(argv[argi + 1]);
    int reps = (argc > argi + 2) ? atoi(argv[argi + 2]) : DEFAULT_REPS;
    if (N <= 0 || M <= 0 || reps <= 0) { printf("Error: N, M, reps must be positive.\n"); return 1; }

    if (dump) {
        srand(DUMP_SEED);
        run_dump(N, M);
    } else {
        srand((unsigned) time(NULL));
        run_timing(N, M, reps);
    }
    return 0;
}
