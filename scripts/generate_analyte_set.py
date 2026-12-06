from pathlib import Path
from copy import copy
from time import perf_counter, strftime
from typing import Optional
import json
import argparse
import os
import numpy as np
import torch
from botorch.acquisition.monte_carlo import MCAcquisitionObjective
from joblib import Parallel, delayed, parallel_config
from moses.simulator import Simulator
from moses.datatypes import LCGradient

# quick hacky fix
import sys
sys.path.append(str(Path(__file__).parent.parent))

from lcbo.data.config import HPLCOptimizationConfig
from lcbo.hplc_utils.analyte import Analyte, AnalyteSet
from lcbo.routines.initial_experiments import generate_seed_experiments
from lcbo.routines.experiment import run_simulation_experiment


def sample_analyte_set(
        num_compounds: int,
        ref_simulator: Simulator,
        max_run_time: float,
        log_k0_mean: float = 8.0,
        log_k0_std: float = 3.0,
        log_k0_bounds: tuple[float, float] = (2.0, 16.0),
        log_k1_mean: float = -1.0,
        log_k1_bounds: tuple[float, float] = (-5.0, 1.0),
        s_1_relative_std: float = 0.2,
        s_1_bounds: tuple[float, float] = (1.0, 100.0),
        s_2_mean: float = 1.0,
        s_2_relative_std: float = 0.5,
        s_2_bounds: tuple[float, float] = (0.0, 3.0),
        random_seed: int = 0,
        flow_rate: float = 0.4,
        max_attempts: int = 10000
) -> AnalyteSet:
    """
    Sample separable analytes from a synthetic Neue-Kuss prior.

    Proceeds as follows:
      1. Sample log_k0 from a bounded normal distribution.
      2. Sample S_2 independently from a bounded log-normal distribution.
      3. Sample S_1 from a log-normal distribution centered at (1 + S_2) * (log_k0 + 2 * log(1 + S_2) - log_k1_mean).
      4. Accept a compound if the following criteria are met:
         - The compound elutes within half of max_run_time at 100% B.
         - For each of the existing compounds, there is at least one isocratic gradient that separates the new compound
           from the existing compound by a resolution of >1.5 within half of max_run_time.

    Args:
        num_compounds (int): Number of analytes to sample.
        ref_simulator (Simulator): Reference simulator using the Neue-Kuss retention model.
        max_run_time (float): Maximum chromatographic run time in minutes.
        log_k0_mean (float): Mean of the normal proposal for log(k at 0% B).
        log_k0_std (float): Standard deviation of that proposal.
        log_k0_bounds (tuple[float, float]): Accepted log(k at 0% B) range.
        log_k1_mean (float): Mean of the normal proposal for log(k at 100% B).
        log_k1_bounds (tuple[float, float]): Accepted log(k at 100% B) range.
        s_1_relative_std (float): Coefficient of variation of the log-normal S_1 proposal.
        s_1_bounds (tuple[float, float]): Accepted S_1 value range.
        s_2_mean (float): Mean of the S_2 proposal..
        s_2_relative_std (float): Coefficient of variation of the log-normal S_2 proposal.
        s_2_bounds (tuple[float, float]): Accepted S_2 value range.
        random_seed (int): Random seed for reproducible sampling.
        flow_rate (float): Flow rate in mL/min for the separability checks.
        max_attempts (int): Maximum total candidate draws before reporting an infeasible sampling request.

    Returns:
        AnalyteSet: Sampled analytes satisfying parameter and pairwise separability checks.
    """
    all_isocratic_gradients = [
        LCGradient(f"{i}", [0, max_run_time], [i / 100, i / 100], flow_rate, eluents=("A", "B"))
        for i in range(101)
    ]
    retention_behavior = np.zeros((num_compounds, len(all_isocratic_gradients), 2))  # elution time, peak width

    cmpd_set = AnalyteSet()
    generator = torch.Generator(device="cpu").manual_seed(random_seed)
    rejections = dict(log_k0=0, S_2=0, S_1=0, log_k1=0, elution=0, resolution=0)

    def sample_positive_log_normal(mean: float, relative_std: float) -> float:
        sigma = np.sqrt(np.log1p(relative_std**2))
        z = torch.randn((), generator=generator, dtype=torch.float64).item()
        return float(mean * np.exp(sigma * z - 0.5 * sigma**2))

    for _ in range(max_attempts):

        # sample log_k_0 from the bounded normal distribution
        log_k0 = log_k0_mean + log_k0_std * torch.randn((), generator=generator, dtype=torch.float64).item()
        if not log_k0_bounds[0] <= log_k0 <= log_k0_bounds[1]:
            rejections["log_k0"] += 1
            continue

        # sample S_2 from the bounded log-normal distribution
        S_2 = sample_positive_log_normal(s_2_mean, s_2_relative_std)
        if not s_2_bounds[0] <= S_2 <= s_2_bounds[1]:
            rejections["S_2"] += 1
            continue

        # sample S_1 from a bounded distribution conditional on the sampled S_1 and S_2 values
        mean_S_1 = (1 + S_2) * (log_k0 + 2 * np.log1p(S_2) - log_k1_mean)
        if mean_S_1 <= 0:
            rejections["S_1"] += 1
            continue
        S_1 = sample_positive_log_normal(mean_S_1, s_1_relative_std)
        if not s_1_bounds[0] <= S_1 <= s_1_bounds[1] or S_1 < 2 * S_2 * (1 + S_2):
            rejections["S_1"] += 1
            continue
        log_k1 = log_k0 + 2 * np.log1p(S_2) - S_1 / (1 + S_2)
        if not log_k1_bounds[0] <= log_k1 <= log_k1_bounds[1]:
            rejections["log_k1"] += 1
            continue

        area = 20.0 + 30.0 * torch.rand(1, generator=generator, dtype=torch.float64).item()

        # calculate retention behavior for all isocratic gradients
        temp_cmpd = Analyte(log_k0=log_k0, S_1=S_1, S_2=S_2, area=area)
        for grad_idx, grad in enumerate(all_isocratic_gradients):
            ref_simulator.gradient = grad
            t_red, sigma, _ = ref_simulator.calculate_peak(**temp_cmpd.to_dict())
            retention_behavior[len(cmpd_set), grad_idx, 0] = t_red.item()
            retention_behavior[len(cmpd_set), grad_idx, 1] = sigma.item()

        # Validate elution time under 100% B
        if not np.all(np.isfinite(retention_behavior[len(cmpd_set), -1])) or retention_behavior[len(cmpd_set), -1, 0] > 0.5 * max_run_time:
            rejections["elution"] += 1
            continue

        # Validate resolution against existing compounds
        valid_resolution = []
        for existing_idx in range(len(cmpd_set)):
            with np.errstate(invalid="ignore"):
                diff = retention_behavior[len(cmpd_set), :, 0] - retention_behavior[existing_idx, :, 0]
            denom = 2 * (retention_behavior[len(cmpd_set), :, 1] + retention_behavior[existing_idx, :, 1])
            resolutions = np.abs(diff) / denom
            valid = (resolutions > 1.5) & (retention_behavior[len(cmpd_set), :, 0] < 0.5 * max_run_time) & (retention_behavior[existing_idx, :, 0] < 0.5 * max_run_time)
            valid_resolution.append(np.any(valid))
        if not all(valid_resolution):
            rejections["resolution"] += 1
            continue

        # If all criteria are met, add the compound
        cmpd_set.append(temp_cmpd)
        if len(cmpd_set) == num_compounds:
            return cmpd_set

    raise RuntimeError(f"Only sampled {len(cmpd_set)} of {num_compounds} analytes after {max_attempts} attempts. Rejections: {rejections}")


def test_separability(
        cmpd_set: AnalyteSet,
        simulator: Simulator,
        config: HPLCOptimizationConfig,
        num_gradients: int = 10000,
        gradients: Optional[list[LCGradient]] = None,
        objective: Optional[MCAcquisitionObjective] = None,
        progress_label: Optional[str] = None
) -> np.ndarray:
    """
    Test separability on all supplied gradients and return their performance scores.

    Args:
        cmpd_set (AnalyteSet): The set of analytes to test.
        simulator (Simulator): The HPLC experiment emulator to simulate experiments.
        config (HPLCOptimizationConfig): The configuration for the optimization benchmark.
        num_gradients (int): The number of gradients to generate when no fixed set of gradients is supplied.
        gradients (list[LCGradient], optional): The common set of gradients to test. If None, a new set of gradients
                                                will be generated.
        objective (MCAcquisitionObjective, optional): The hierarchical scoring objective.
        progress_label (str, optional): Candidate label for messages every 1,000 gradients.

    Returns:
        np.ndarray: An array of performance scores in gradient order.
    """
    if gradients is None:
        seed_config = copy(config)
        seed_config.budget = seed_config.seed_budget = num_gradients
        gradients = generate_seed_experiments(config=seed_config, random_seed=42)
    if objective is None:
        objective = config.get_optimization_objective()

    scores = np.empty(len(gradients), dtype=np.float32)

    start = perf_counter()

    for idx, grad in enumerate(gradients):

        experiment = run_simulation_experiment(
            simulator=simulator,
            compound_set=cmpd_set,
            gradient=grad,
            advanced_peak_detection=config.advanced_peak_detection,
            fidelity_level=1.0,
        )
        experiment.segment_based = config.segment_based
        scores[idx] = config.score_experiment(experiment, objective=objective)
        if progress_label is not None and (idx + 1) % 1000 == 0:
            log_progress(f"{progress_label}: scored {idx + 1}/{len(gradients)} gradients in {perf_counter() - start:.1f} s.")

    return scores


def log_progress(message: str) -> None:
    print(f"{strftime('%Y-%m-%d %H:%M:%S')}  -  {message}", flush=True)


def generate_and_evaluate_compound_sets(
        candidate_indices: range,
        num_candidates: int,
        simulator_config: dict,
        grad_config: HPLCOptimizationConfig,
        gradients: list[LCGradient],
        verbose: bool
) -> list[tuple[int, Optional[AnalyteSet], np.ndarray]]:
    """
    Single-threaded worker function to evaluate the separability of a set of candidate analyte sets. Uses a separate
    simulator instance for each worker, but a common set of gradients for all candidates.

    Args:
        candidate_indices (range): The indices of the candidate analyte sets to evaluate.
        num_candidates (int): The total number of candidate analyte sets being evaluated.
        simulator_config (dict): The configuration for the HPLC experiment simulator.
        grad_config (HPLCOptimizationConfig): The configuration for the optimization benchmark.
        gradients (list[LCGradient]): The common set of gradients to test.
        verbose (bool): Whether to log progress every 1,000 gradients per candidate.

    Returns:
        list[tuple[int, Optional[AnalyteSet], np.ndarray]]: A list of tuples containing the candidate index, the
                                                            sampled analyte set (or None if sampling failed), and the
                                                            array of performance scores for each gradient.
    """
    torch.set_num_threads(1)

    simulator = Simulator(**simulator_config)
    objective = grad_config.get_optimization_objective()

    results = []

    for candidate_idx in candidate_indices:
        label = f"Compound set {candidate_idx + 1}/{num_candidates}"
        log_progress(f"{label}: sampling.")
        start = perf_counter()
        try:
            cmpd_set = sample_analyte_set(
                num_compounds=grad_config.num_compounds,
                ref_simulator=simulator,
                max_run_time=grad_config.max_run_time,
                random_seed=candidate_idx + 1
            )
            log_progress(f"{label}: sampled in {perf_counter() - start:.1f} s. Screening {len(gradients)} gradients.")
            start = perf_counter()
            scores = test_separability(
                cmpd_set,
                simulator,
                grad_config,
                gradients=gradients,
                objective=objective,
                progress_label=label if verbose else None
            )

        except RuntimeError as error:
            log_progress(f"{label}: failed after {perf_counter() - start:.1f} s in the current stage. {error}")
            results.append((candidate_idx, None, np.full(len(gradients), np.nan, dtype=np.float32)))
            continue

        log_progress(f"{label}: Evaluated separability in {perf_counter() - start:.1f} s.")
        results.append((candidate_idx, cmpd_set, scores))

    return results


if __name__ == "__main__":

    NUM_COMPOUND_SETS = 2500
    NUM_COMPOUND_SETS_TO_KEEP = 50

    NUM_GRADIENTS = 10000
    SUCCESS_THRESHOLD = 2.0
    SEPARABILITY_THRESHOLD = 2.2
    MAX_RANDOM_HITS = 22  # 20% estimated probability that random search succeeds within 100 experiments.

    parser = argparse.ArgumentParser(description="Generate analyte sets for HPLC optimization benchmarks.")
    parser.add_argument("--num_compounds", type=int, help="Numbers of compounds to sample.")
    parser.add_argument("--max_run_time", type=int, help="Maximum run time for the HPLC experiment in minutes.")
    parser.add_argument("--num_compound_sets", type=int, default=NUM_COMPOUND_SETS, help="Number of candidate sets to screen.")
    parser.add_argument("--num_workers", type=int, default=os.environ.get("SLURM_CPUS_PER_TASK", "1"), help="Parallel workers. Defaults to SLURM_CPUS_PER_TASK or 1.")
    parser.add_argument("--verbose", action="store_true", help="Log progress every 1,000 gradients per candidate.")
    args = parser.parse_args()
    num_workers = min(args.num_workers, args.num_compound_sets)

    config_file = Path(__file__).parent / "configs" / "simulator_config.json"
    with open(config_file, "r") as f:
        simulator_config = json.load(f)

    grad_config = HPLCOptimizationConfig(
        num_compounds=args.num_compounds,
        num_segments=3,
        min_segment_length=0.5,
        segment_based=True,
        max_run_time=args.max_run_time,
        flow_rate=0.4,
        budget=NUM_GRADIENTS,
        seed_budget=NUM_GRADIENTS,
        advanced_peak_detection=True,
        seed_strategy="random"
    )

    torch.set_num_threads(1)
    log_progress(f"Generating {NUM_GRADIENTS} gradients for {args.num_compound_sets} candidate sets of {args.num_compounds} compounds at {args.max_run_time} min.")
    start = perf_counter()
    gradients = generate_seed_experiments(config=grad_config, random_seed=42)
    log_progress(f"Generated gradients in {perf_counter() - start:.1f} s. Screening with {num_workers} worker(s).")

    with parallel_config(backend="loky", inner_max_num_threads=1):
        batches = Parallel(n_jobs=num_workers)(
            delayed(generate_and_evaluate_compound_sets)(range(worker_idx, args.num_compound_sets, num_workers), args.num_compound_sets, simulator_config, grad_config, gradients, args.verbose)
            for worker_idx in range(num_workers)
        )

    cmpd_sets_unfiltered, cmpd_sets_filtered = [], []
    too_easy, too_difficult, failed = 0, 0, 0
    stats = np.empty((args.num_compound_sets, NUM_GRADIENTS), dtype=np.float32)
    for candidate_idx, cmpd_set, scores in sorted((result for batch in batches for result in batch), key=lambda result: result[0]):
        stats[candidate_idx] = scores
        if cmpd_set is None:
            failed += 1
            continue
        finite_scores = scores[np.isfinite(scores)]
        if np.count_nonzero(finite_scores >= SUCCESS_THRESHOLD) > MAX_RANDOM_HITS:
            too_easy += 1
        elif not np.any(finite_scores >= SEPARABILITY_THRESHOLD):
            too_difficult += 1
        elif len(cmpd_sets_filtered) < NUM_COMPOUND_SETS_TO_KEEP:
            cmpd_sets_filtered.append(cmpd_set)

        if len(cmpd_sets_unfiltered) < NUM_COMPOUND_SETS_TO_KEEP:
            cmpd_sets_unfiltered.append(cmpd_set)

    log_progress(f"Finished sampling. Accepted {len(cmpd_sets_filtered)} compound sets, {too_easy} too easy, {too_difficult} too difficult, {failed} failed candidates.")

    # Store the generated compound sets
    hash_val = hash(tuple(cmpd_sets_filtered)) % (10 ** 6)
    data_dir = Path.cwd() / "compound_sets" / "filtered" / f"{len(cmpd_sets_filtered)}x{args.num_compounds}C_{args.max_run_time}min_{hash_val}"
    data_dir.mkdir(parents=True, exist_ok=True)

    for idx, cmpd_set in enumerate(cmpd_sets_filtered):
        file_path = data_dir / f"compound_set_{idx}.json"
        cmpd_set.to_json(file_path)

    np.savez(data_dir / "compound_set_stats.npz", stats=stats, too_easy=too_easy, too_difficult=too_difficult)

    hash_val = hash(tuple(cmpd_sets_unfiltered)) % (10 ** 6)
    data_dir = Path.cwd() / "compound_sets" / "unfiltered" / f"{len(cmpd_sets_unfiltered)}x{args.num_compounds}C_{args.max_run_time}min_{hash_val}"
    data_dir.mkdir(parents=True, exist_ok=True)

    for idx, cmpd_set in enumerate(cmpd_sets_unfiltered):
        file_path = data_dir / f"compound_set_{idx}.json"
        cmpd_set.to_json(file_path)

    np.savez(data_dir / "compound_set_stats.npz", stats=stats, too_easy=too_easy, too_difficult=too_difficult)
