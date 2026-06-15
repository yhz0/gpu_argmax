#ifndef MTSD_SOLVER_H_
#define MTSD_SOLVER_H_
/*
 * solver.h - CPLEX-free stub for the standalone twoSD argmax micro-benchmark.
 *
 * The real SD/src/solver.h pulls in <ilcplex/cpxconst.h>. The argmax path
 * extracted here (calcDelta, computeIstar, the calc/new/free pool routines) never
 * calls CPLEX; it only needs the LPptr and ENVptr typedefs that appear in unused
 * prototypes inside stoc.h. Replacing the real header with these two typedefs
 * severs the single CPLEX dependency.
 *
 * Origin: derived from the USC twoSD distribution (non-commercial). See LICENSE.USC.
 */
typedef void *LPptr;
typedef void *ENVptr;
#endif /* MTSD_SOLVER_H_ */
