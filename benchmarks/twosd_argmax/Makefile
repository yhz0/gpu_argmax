# Makefile for the standalone CPLEX-free twoSD argmax micro-benchmark.
#   make         -> bench_twosd        (optimized timing build: -O3 -march=native)
#   make check   -> bench_twosd_check  (-O0 -ffp-contract=off: IEEE-faithful, for --dump)
#   make clean
#   make shared  -> libtwosd.so for the matched SSN experiment
#
# No CPLEX / no external libraries beyond libm. The argmax path is pure C.
# -O3 -march=native (no -ffast-math on a double reduction) is deliberately CHARITABLE
# to the baseline vs twoSD's own build (its real object rule is -O0 -g3, SD/Makefile:44).

CC       = gcc
CFLAGS   = -O3 -march=native -I. -Wall
CHKFLAGS = -O0 -ffp-contract=off -I. -Wall
LDLIBS   = -lm
SRCS     = bench_main.c stocUpdate.c utility.c
TARGET   = bench_twosd

.PHONY: all check shared clean
all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDLIBS)

check: $(TARGET)_check
$(TARGET)_check: $(SRCS)
	$(CC) $(CHKFLAGS) -o $@ $(SRCS) $(LDLIBS)

shared: libtwosd.so
libtwosd.so: twosd_wrapper.c stocUpdate.c utility.c $(wildcard *.h)
	$(CC) $(CFLAGS) -fPIC -shared -Wl,-z,defs -o $@ $(filter %.c,$^) $(LDLIBS)

clean:
	rm -f $(TARGET) $(TARGET)_check libtwosd.so
