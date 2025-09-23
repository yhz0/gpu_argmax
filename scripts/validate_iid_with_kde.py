#!/usr/bin/env python3
"""
IID Validation with KDE Plot Script

Extracts a decision from a validation log file and validates it using IID samples
(without control variates), then plots the kernel density estimate of the
second-stage costs.

Usage:
    python scripts/validate_iid_with_kde.py <log_file> [--samples N] [--seed S]

Example:
    python scripts/validate_iid_with_kde.py logs/validation_unknown_20250922_193952.log --samples 10000
"""

import os
import sys
import re
import argparse
import time
import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import yaml

# Add project root to path
script_dir = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.append(project_root)

from src.smps_reader import SMPSReader
from src.parallel_second_stage_worker import ParallelSecondStageWorker

class IIDValidator:
    """IID Monte Carlo validator for stochastic programming solutions."""

    def __init__(self, smps_core_file: str, smps_time_file: str, smps_sto_file: str, num_workers: int = 192):
        """Initialize the IID validator with SMPS data."""
        self.logger = logging.getLogger('IIDValidator')

        # Load SMPS data
        self.logger.info("Loading SMPS data...")
        self.smps_reader = SMPSReader(smps_core_file, smps_time_file, smps_sto_file)
        self.smps_reader.load_and_extract()

        # Initialize parallel worker
        self.logger.info(f"Initializing parallel worker with {num_workers} workers...")
        self.parallel_worker = ParallelSecondStageWorker.from_smps_reader(
            reader=self.smps_reader,
            num_workers=num_workers
        )

        self.logger.info("IID Validator initialized successfully")

    def validate_solution_iid(self, x: np.ndarray, n_samples: int, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        """
        Validate solution using IID Monte Carlo sampling.

        Args:
            x: First-stage solution vector
            n_samples: Number of IID samples to generate
            seed: Random seed for reproducibility

        Returns:
            Tuple of (second_stage_costs, stats_dict)
        """
        start_time = time.time()

        if seed is not None:
            np.random.seed(seed)
            self.logger.info(f"Random seed set to {seed}")

        self.logger.info(f"Starting IID validation with {n_samples} samples...")

        # Generate IID scenarios
        self.logger.info("Generating IID scenario samples...")
        sampling_start = time.time()
        sample_rhs = self.smps_reader.sample_stochastic_rhs_batch(n_samples)
        short_delta_r = self.smps_reader.get_short_delta_r(sample_rhs)
        sampling_time = time.time() - sampling_start

        # Solve LP problems for all scenarios
        self.logger.info("Computing exact second-stage values...")
        lp_start = time.time()
        obj_values, _, _, _, _, _, _ = self.parallel_worker.solve_batch(
            x=x,
            short_delta_r_batch=short_delta_r,
            nontrivial_rc_only=False
        )
        lp_time = time.time() - lp_start

        # Filter out failed solves
        valid_mask = ~np.isnan(obj_values)
        valid_costs = obj_values[valid_mask].astype(np.float64)
        failed_count = np.sum(~valid_mask)

        if failed_count > 0:
            self.logger.warning(f"{failed_count} out of {n_samples} LP solves failed")

        if len(valid_costs) == 0:
            raise RuntimeError("All LP solves failed")

        # Calculate statistics
        mean_cost = np.mean(valid_costs)
        std_cost = np.std(valid_costs, ddof=1)
        se_cost = std_cost / np.sqrt(len(valid_costs))

        # 95% confidence interval
        alpha = 0.05
        if len(valid_costs) > 30:
            # Use normal distribution for large samples
            z_critical = stats.norm.ppf(1 - alpha/2)
            margin = z_critical * se_cost
        else:
            # Use t-distribution for small samples
            t_critical = stats.t.ppf(1 - alpha/2, df=len(valid_costs)-1)
            margin = t_critical * se_cost

        ci_lower = mean_cost - margin
        ci_upper = mean_cost + margin

        total_time = time.time() - start_time

        stats_dict = {
            'mean': mean_cost,
            'std': std_cost,
            'se': se_cost,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ci_width': ci_upper - ci_lower,
            'n_valid': len(valid_costs),
            'n_failed': failed_count,
            'n_total': n_samples,
            'sampling_time': sampling_time,
            'lp_time': lp_time,
            'total_time': total_time
        }

        self.logger.info(f"IID validation complete in {total_time:.2f}s")
        self.logger.info(f"Second-stage cost: {mean_cost:.6f} ± {se_cost:.6f}")
        self.logger.info(f"95% CI: [{ci_lower:.6f}, {ci_upper:.6f}] (width: {ci_upper - ci_lower:.6f})")
        self.logger.info(f"Valid samples: {len(valid_costs)}/{n_samples}")

        return valid_costs, stats_dict


def parse_x_incumbent_from_log(log_file: str) -> np.ndarray:
    """Extract x_incumbent vector from validation log file."""
    with open(log_file, 'r') as f:
        content = f.read()

    # Search for x_incumbent line
    match = re.search(r'x_incumbent: \[(.*?)\]', content, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find x_incumbent in log file: {log_file}")

    # Parse the array values
    values_str = match.group(1)
    # Split by comma and clean up whitespace
    values = [float(v.strip()) for v in values_str.split(',')]

    return np.array(values)


def load_config(config_file: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def get_smps_files_from_config(config: dict) -> Tuple[str, str, str]:
    """Extract SMPS file paths from config."""
    input_files = config['input_files']
    return (
        input_files['smps_core_file'],
        input_files['smps_time_file'],
        input_files['smps_sto_file']
    )


def plot_kde_distribution(costs: np.ndarray, stats_dict: dict, output_file: str):
    """Create KDE plot of second-stage costs."""
    plt.figure(figsize=(10, 6))

    # Create KDE plot
    sns.histplot(costs, kde=True, stat='density', alpha=0.6, bins=50)

    # Add vertical lines for statistics
    plt.axvline(stats_dict['mean'], color='red', linestyle='--', linewidth=2, label=f"Mean: {stats_dict['mean']:.4f}")
    plt.axvline(stats_dict['ci_lower'], color='orange', linestyle=':', alpha=0.8, label=f"95% CI: [{stats_dict['ci_lower']:.4f}, {stats_dict['ci_upper']:.4f}]")
    plt.axvline(stats_dict['ci_upper'], color='orange', linestyle=':', alpha=0.8)

    # Fill confidence interval
    plt.axvspan(stats_dict['ci_lower'], stats_dict['ci_upper'], alpha=0.2, color='orange')

    plt.xlabel('Second-Stage Cost Q(x,ω)')
    plt.ylabel('Density')
    plt.title(f'Distribution of Second-Stage Costs (n={stats_dict["n_valid"]:,})')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add statistics text box
    stats_text = f"""Statistics:
Mean: {stats_dict['mean']:.6f}
Std: {stats_dict['std']:.6f}
SE: {stats_dict['se']:.6f}
95% CI: [{stats_dict['ci_lower']:.6f}, {stats_dict['ci_upper']:.6f}]
CI Width: {stats_dict['ci_width']:.6f}
Samples: {stats_dict['n_valid']:,} / {stats_dict['n_total']:,}"""

    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             fontsize=9, fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"KDE plot saved to: {output_file}")


def run_iid_validation(log_file: str, config_file: str, samples: int, seed: Optional[int] = None,
                      workers: int = 192, output: Optional[str] = None):
    """Run IID validation from command line arguments."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    try:
        # Parse x_incumbent from log
        print(f"Parsing x_incumbent from: {log_file}")
        x_incumbent = parse_x_incumbent_from_log(log_file)
        print(f"Extracted x_incumbent with {len(x_incumbent)} variables")

        # Load config and get SMPS files
        print(f"Loading config from: {config_file}")
        config = load_config(config_file)
        smps_core, smps_time, smps_sto = get_smps_files_from_config(config)

        # Get problem name from config
        problem_name = config.get('metadata', {}).get('instance_name', 'unknown')
        print(f"Problem: {problem_name}")
        print(f"Using SMPS files: {smps_core}, {smps_time}, {smps_sto}")

        # Verify files exist
        for file_path in [smps_core, smps_time, smps_sto]:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"SMPS file not found: {file_path}")

        # Get workers from config if not specified
        if workers == 192:  # Default value
            workers = config.get('algorithm_parameters', {}).get('num_workers', 192)

        # Initialize validator
        validator = IIDValidator(smps_core, smps_time, smps_sto, num_workers=workers)

        # Run validation
        costs, stats = validator.validate_solution_iid(x_incumbent, samples, seed)

        # Generate output filename
        if output:
            output_file = output
        else:
            log_basename = os.path.splitext(os.path.basename(log_file))[0]
            output_file = f"{log_basename}_iid_kde_{samples}samples.png"

        # Create KDE plot
        plot_kde_distribution(costs, stats, output_file)

        print("\n=== IID Validation Results ===")
        print(f"Problem: {problem_name}")
        print(f"Second-stage cost: {stats['mean']:.6f} ± {stats['se']:.6f}")
        print(f"Standard deviation: {stats['std']:.6f}")
        print(f"95% Confidence interval: [{stats['ci_lower']:.6f}, {stats['ci_upper']:.6f}]")
        print(f"CI width: {stats['ci_width']:.6f}")
        print(f"Valid samples: {stats['n_valid']:,} / {stats['n_total']:,}")
        print(f"Total time: {stats['total_time']:.2f}s")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def main():
    """Command line interface for standalone usage."""
    parser = argparse.ArgumentParser(description='IID validation with KDE plot')
    parser.add_argument('log_file', help='Path to validation log file')
    parser.add_argument('config_file', help='Path to YAML config file')
    parser.add_argument('--samples', type=int, default=10000, help='Number of IID samples (default: 10000)')
    parser.add_argument('--seed', type=int, help='Random seed for reproducibility')
    parser.add_argument('--workers', type=int, default=192, help='Number of parallel workers (default: 192)')
    parser.add_argument('--output', help='Output filename for plot (default: auto-generated)')

    args = parser.parse_args()

    run_iid_validation(args.log_file, args.config_file, args.samples, args.seed, args.workers, args.output)


if __name__ == "__main__":
    main()