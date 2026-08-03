#!/bin/bash

# Comprehensive scaling benchmark for argmax operations
# Formula: N = 100 * 2^K, M = N/10
# Tests different implementations up to their practical limits

set -e

# Configuration
# Auto-detect the gpu_argmax project root as the parent dir of this script (scripts/..)
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS_DIR="$PWD/scaling_results_$(date +%Y%m%d_%H%M%S)"
# C baseline = the CPLEX-free twoSD argmax harness (see benchmarks/twosd_argmax/README.md)
C_BINARY="$PROJECT_ROOT/benchmarks/twosd_argmax/bench_twosd"

if { [ "$#" -ne 2 ] && [ "$#" -ne 4 ]; } || \
   [ "${1:-}" != "--column" ] || ! [[ "${2:-}" =~ ^(c|cpu|gpu|all)$ ]] || \
   { [ "$#" -eq 4 ] && { [ "${3:-}" != "--max-k" ] || ! [[ "${4:-}" =~ ^[0-9]+$ ]]; }; }; then
    echo "Usage: $0 --column {c|cpu|gpu|all} [--max-k K]" >&2
    exit 2
fi
COLUMN="$2"
MAX_K="${4:-}"

# Build the C baseline harness only when its column was requested.
if [[ "$COLUMN" == "c" || "$COLUMN" == "all" ]] && [ ! -x "$C_BINARY" ]; then
    make -C "$PROJECT_ROOT/benchmarks/twosd_argmax"
fi

# Create results directory
mkdir -p "$RESULTS_DIR"
cd "$RESULTS_DIR"

# Initialize CSV files
echo "Implementation,Device,K,N,M,Time_ms,Std_ms,Status,Notes" > scaling_results.csv

# Logging function
log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a benchmark.log
}

# Calculate N and M from K
calc_params() {
    local k=$1
    local n=$((100 * (2**k)))
    local m=$((n / 10))
    echo "$n $m"
}

last_k() {
    if [ -n "$MAX_K" ] && [ "$MAX_K" -lt "$1" ]; then
        echo "$MAX_K"
    else
        echo "$1"
    fi
}

# Test C Reference implementation
test_c_reference() {
    local k=$1
    local n=$2
    local m=$3
    
    log "Testing C Reference: K=$k, N=$n, M=$m"
    
    if [ ! -x "$C_BINARY" ]; then
        log "ERROR: C binary not found or not executable at $C_BINARY"
        echo "C Reference,CPU,$k,$n,$m,0,0,ERROR,Binary not found" >> scaling_results.csv
        return
    fi
    
    if /usr/bin/time -v -o "c_resources_k${k}.txt" \
        "$C_BINARY" "$n" "$m" 5 > "c_output_k${k}.txt" 2>&1; then
        # Parse output for timing
        local avg_time=$(grep "Average time:" "c_output_k${k}.txt" | awk '{print $3}')
        if [ -n "$avg_time" ]; then
            echo "C Reference,CPU,$k,$n,$m,$avg_time,0,SUCCESS," >> scaling_results.csv
            log "  ✓ C Reference completed: ${avg_time}ms"
        else
            echo "C Reference,CPU,$k,$n,$m,0,0,ERROR,Could not parse output" >> scaling_results.csv
            log "  ✗ C Reference failed to parse output"
        fi
    else
        echo "C Reference,CPU,$k,$n,$m,0,0,ERROR,Execution failed" >> scaling_results.csv
        log "  ✗ C Reference execution failed"
    fi
}

# Test PyTorch implementation
test_pytorch() {
    local device=$1
    local k=$2
    local n=$3
    local m=$4
    
    log "Testing PyTorch $device: K=$k, N=$n, M=$m"
    
    cd "$PROJECT_ROOT"

    local time_args=()
    if [ "$device" = "cpu" ]; then
        time_args=(/usr/bin/time -v -o "$RESULTS_DIR/pytorch_cpu_resources_k${k}.txt")
    fi
    
    if "${time_args[@]}" python run.py benchmark --n "$n" --m "$m" --device "$device" > "$RESULTS_DIR/pytorch_${device}_k${k}.txt" 2>&1; then
        # Parse output for full method timing 
        local core_time=$(grep "Full method:" "$RESULTS_DIR/pytorch_${device}_k${k}.txt" | awk -F'±' '{print $1}' | awk '{print $NF}')
        local core_std=$(grep "Full method:" "$RESULTS_DIR/pytorch_${device}_k${k}.txt" | awk -F'±' '{print $2}' | awk '{print $1}')
        
        if [ -n "$core_time" ] && [ -n "$core_std" ]; then
            echo "PyTorch (Full),${device^^},$k,$n,$m,$core_time,$core_std,SUCCESS," >> "$RESULTS_DIR/scaling_results.csv"
            log "  ✓ PyTorch $device completed: ${core_time}±${core_std}ms"
        else
            echo "PyTorch (Full),${device^^},$k,$n,$m,0,0,ERROR,Could not parse output" >> "$RESULTS_DIR/scaling_results.csv"
            log "  ✗ PyTorch $device failed to parse output"
        fi
    else
        echo "PyTorch (Full),${device^^},$k,$n,$m,0,0,ERROR,Execution failed" >> "$RESULTS_DIR/scaling_results.csv"
        log "  ✗ PyTorch $device execution failed"
    fi
    
    cd "$RESULTS_DIR"
}

# Main benchmark execution
main() {
    log "=== Starting Comprehensive Scaling Benchmark ==="
    log "Results directory: $RESULTS_DIR"
    
    # System information
    log "System Information:"
    log "  CPU: $(grep 'model name' /proc/cpuinfo | head -1 | cut -d':' -f2 | xargs)"
    log "  Memory: $(free -h | grep '^Mem:' | awk '{print $2}')"
    if command -v nvidia-smi &> /dev/null; then
        log "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    else
        log "  GPU: Not available"
    fi
    
    # Test canonical twoSD C baseline with five repetitions at every measured size
    # (K=0 to K=11, max N=204,800). This runner records measured values only.
    if [[ "$COLUMN" == "c" || "$COLUMN" == "all" ]]; then
        log "\n=== Testing C Reference Implementation ==="
        for k in $(seq 0 "$(last_k 11)"); do
            read n m <<< $(calc_params $k)
            if [ $n -le 204800 ]; then
                test_c_reference $k $n $m
            else
                log "Skipping C Reference K=$k (N=$n > 204,800 measured limit)"
                break
            fi
        done
    fi
    
    # Test PyTorch CPU (K=0 to K=14, max N=1,638,400)
    if [[ "$COLUMN" == "cpu" || "$COLUMN" == "all" ]]; then
        log "\n=== Testing PyTorch CPU Implementation ==="
        for k in $(seq 0 "$(last_k 14)"); do
            read n m <<< $(calc_params $k)
            if [ $n -le 1638400 ]; then
                test_pytorch "cpu" $k $n $m
            else
                log "Skipping PyTorch CPU K=$k (N=$n > 1,638,400 limit)"
                break
            fi
        done
    fi
    
    # Test PyTorch GPU (K=0 to K=14, max N=1,638,400)
    if [[ "$COLUMN" == "gpu" || "$COLUMN" == "all" ]] && command -v nvidia-smi &> /dev/null; then
        log "\n=== Testing PyTorch GPU Implementation ==="
        for k in $(seq 0 "$(last_k 14)"); do
            read n m <<< $(calc_params $k)
            if [ $n -le 2000000 ]; then
                test_pytorch "cuda" $k $n $m
            else
                log "Skipping PyTorch GPU K=$k (N=$n > 2,000,000 limit)"
                break
            fi
        done
    elif [[ "$COLUMN" == "gpu" || "$COLUMN" == "all" ]]; then
        log "\n=== Skipping PyTorch GPU (NVIDIA GPU not available) ==="
    fi
    
    log "\n=== Benchmark Complete ==="
    log "Results saved in: $RESULTS_DIR/"
    log "  - scaling_results.csv: Main results table"
    log "  - benchmark.log: Detailed execution log"
    log "  - *_output_k*.txt: Individual test outputs"
    log "  - *_resources_k*.txt: CPU utilization and peak RAM"
    
    # Generate summary
    log "\n=== Results Summary ==="
    if [ -f scaling_results.csv ]; then
        log "Total tests run: $(($(wc -l < scaling_results.csv) - 1))"
        log "Successful tests: $(grep -c SUCCESS scaling_results.csv)"
        log "Failed/timeout tests: $(grep -c -E "(ERROR|TIMEOUT)" scaling_results.csv)"
    fi
    
    echo ""
    echo "To analyze results, you can:"
    echo "  1. View CSV: cat $RESULTS_DIR/scaling_results.csv"
    echo "  2. Import to Python/Excel for plotting"
    echo "  3. Check individual outputs in $RESULTS_DIR/"
}

# Execute main function
main "$@"
