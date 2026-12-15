#NEEDED LIBRARIES
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.ndimage import map_coordinates
from astropy import units as u
from astropy.cosmology import Planck18
# for FMM+IPM
import gzip
import re
# Feature ordering is defined at module scope so every worker uses the same schema.
FEATURE_NAMES = (
    "mean_mag",
    "abs_slope",
    "std_detrended",
    "iqr_detrended",
    "mean_abs_first_derivative",
    "mean_abs_second_derivative",
    "max_detrended",
    "min_detrended",
    "waviness",
)

# Read-only arrays shared with workers through fork/copy-on-write on Linux.
_FEATURE_WORKER_X = None
_FEATURE_WORKER_LABELS = None
_FEATURE_WORKER_TIME = None
_FEATURE_WORKER_KWARGS = None

#======================================================================================================================
#LIGHT CURVES LOADING
def load_dataset(filename: str = "glot_microlensing_training_toy.npz"):
    with np.load(filename, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}
#=====================================================================================================================

#local derivates
def calculate_local_derivatives(time: np.ndarray,magnitudes: np.ndarray,window_points: int = 5,gap_threshold: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate first and second derivatives using local quadratic polynomial regression.
    Returns
    -------
    first_derivative : ndarray
        Estimated first derivative dm/dt at each usable point.

    second_derivative : ndarray
        Estimated second derivative d²m/dt² at each usable point.

    gap_edge_mask : ndarray of bool
        True for observations immediately before or after detected
        gaps. These points remain usable, but their local fits cannot
        cross the gap.

    Notes
    -----
    Derivatives are estimated using actual observation times, so
    irregular sampling is supported.

    Points belonging to segments with fewer than three observations
    cannot support a quadratic fit and receive NaN derivative values.
    """

    t = np.asarray(time, dtype=np.float64)
    m = np.asarray(magnitudes, dtype=np.float64)
    #Mostly all possible errors from the input data
    if t.ndim != 1 or m.ndim != 1:
        raise ValueError("time and magnitudes must be 1D arrays.")

    if len(t) != len(m):
        raise ValueError("time and magnitudes must have equal lengths.")

    if window_points < 3 or window_points % 2 == 0:
        raise ValueError("window_points must be an odd integer >= 3.")

    if gap_threshold is not None and gap_threshold <= 0:
        raise ValueError("gap_threshold must be positive.")

    if len(t) < 3:
        raise ValueError("At least three observations are needed for quadratic fits.")

    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(m)):
        raise ValueError("Pass only finite observations to this function.")

    if np.any(np.diff(t) <= 0):
        raise ValueError("Observation times must be strictly increasing.")

    n = len(t)
    first_derivative = np.full(n, np.nan, dtype=np.float64)
    second_derivative = np.full(n, np.nan, dtype=np.float64)
    gap_edge_mask = np.zeros(n, dtype=bool)
    # ---------------------------------------------------------
    #Detect temporal gaps and identify their edge points
    if gap_threshold is None:
        gap_indices = np.array([], dtype=int)
    else:
        gap_indices = np.flatnonzero(np.diff(t) > gap_threshold)

    # Mark the final observation before each gap and the first observation after it.
    gap_edge_mask[gap_indices] = True
    gap_edge_mask[gap_indices + 1] = True
    # Split the curve immediately after each gap's left endpoint.
    segments = np.split(np.arange(n),gap_indices + 1)

    #Fit local quadratic polynomials within each segment
    for segment in segments:
        n_segment = len(segment)
        # A quadratic polynomial requires at least 3 observations.
        if n_segment < 3:
            continue
        # Short segments use the largest available odd window.
        window = min(window_points, n_segment)
        if window % 2 == 0:
            window -= 1
        if window < 3:
            continue
        half_window = window // 2
        for local_i, global_i in enumerate(segment):
            # Choose a window centered on the current point when
            # possible, or a one-sided window near a segment edge.
            start = local_i - half_window
            start = max(0,min(start, n_segment - window))
            local_indices = segment[start:start + window]
            # Shift time to the evaluation point and scale it to improve numerical conditioning.
            dt = t[local_indices] - t[global_i]
            time_scale = np.max(np.abs(dt))
            if time_scale <= 0:
                continue
            u = dt / time_scale
            coefficients = np.polynomial.polynomial.polyfit(u,m[local_indices],deg=2)
            first_derivative[global_i] = (coefficients[1] / time_scale)
            second_derivative[global_i] = (2.0* coefficients[2]/ time_scale**2)

    return (first_derivative, second_derivative, gap_edge_mask)

#Feature extraction from light curves

def extract_lightcurve_features(magnitudes: np.ndarray,time: np.ndarray | None = None,k_levels: int = 8,level_step: float = 0.1,
    noise_present: bool = False,
    derivative_window_points: int | None = None,
    clean_window_points: int = 5,
    noisy_window_points: int = 7,
    gap_threshold: float | None = None,) -> dict[str, float]:
    """
    Features:
        1. Mean magnitude
        2. Absolute linear slope
        3. Standard deviation of detrended curve
        4. Interquartile range of detrended curve
        5 1st local derivative (mean absolute value)
        6 2nd local derivative (mean absolute value)
        7. Maximum of detrended curve
        8. Minimum of detrended curve
        9. Waviness of detrended curve
    """
    #Prepare light curve

    m = np.asarray(magnitudes, dtype=np.float64).ravel()

    if time is None:
        t = np.linspace(0.0, 1.0, len(m))
    else:
        t = np.asarray(time, dtype=np.float64).ravel()
        if len(t) != len(m):
            raise ValueError("time and magnitudes must have the same length.")

    # Remove invalid observations, if any.
    valid = np.isfinite(t) & np.isfinite(m)
    t = t[valid]
    m = m[valid]

    if len(m) < 2:
        raise ValueError(
            "At least two valid observations are required."
        )

    if np.any(np.diff(t) <= 0):
        raise ValueError(
            "Observation times must be strictly increasing.")

    if k_levels < 1:
        raise ValueError("k_levels must be positive.")

    if level_step <= 0:
        raise ValueError("level_step must be positive.")

    #Mean magnitude
    mean_mag = np.mean(m)

    #Fit a linear trend and detrend
    slope, intercept = np.polyfit(t, m, deg=1)
    abs_slope = abs(slope)
    m_detrended = m - (slope * t + intercept)

    # Center the residuals for the calculation of moments.
    residuals = m_detrended - np.mean(m_detrended)

    # Std of detrended curve
    mu2 = np.mean(residuals**2)
    std_detrended = np.sqrt(mu2)

    # Interquartile range of the detrended light curve.
    q25, q75 = np.percentile(m_detrended,[25, 75])
    iqr_detrended = q75 - q25

    # Maximum and minimum of detrended curve
    max_detrended = np.max(m_detrended)
    min_detrended = np.min(m_detrended)

    # Waviness
    # Construct k levels above the minimum, separated by level_step magnitudes.
    levels = (min_detrended + level_step * np.arange(1, k_levels + 1))

    total_crossings = 0

    for level in levels:
        # A crossing occurs when consecutive points lie on
        # opposite sides of the selected magnitude level.
        below_before = m_detrended[:-1] < level
        below_after = m_detrended[1:] < level
        crossings = np.count_nonzero(below_before != below_after)
        total_crossings += crossings

    # Normalize
    waviness = total_crossings / k_levels
    
    #Configure derivate windows
    if derivative_window_points is None:
        if noise_present:
            derivative_window_points = noisy_window_points
        else:
            derivative_window_points = clean_window_points

    if derivative_window_points < 3:
        raise ValueError("derivative_window_points must be at least 3.")

    if derivative_window_points % 2 == 0:
        raise ValueError("derivative_window_points must be odd.")

    #Calculate local derivatives without crossing gaps

    first_derivative, second_derivative, gap_edge_mask = (
        calculate_local_derivatives(
            time=t,
            magnitudes=m_detrended,
            window_points=derivative_window_points,
            gap_threshold=gap_threshold))

    valid_d1 = np.isfinite(first_derivative)
    valid_d2 = np.isfinite(second_derivative)

    if not np.any(valid_d1) or not np.any(valid_d2):
        raise ValueError("Insufficient observations within continuous segments to estimate both derivatives.")

    mean_abs_first_derivative = np.mean(np.abs(first_derivative[valid_d1]))
    mean_abs_second_derivative = np.mean(np.abs(second_derivative[valid_d2]))

    return {
        "mean_mag": float(mean_mag),
        "abs_slope": float(abs_slope),
        "std_detrended": float(std_detrended),
        "iqr_detrended": float(iqr_detrended),
        "mean_abs_first_derivative": float(mean_abs_first_derivative),
        "mean_abs_second_derivative": float(mean_abs_second_derivative),
        "max_detrended": float(max_detrended),
        "min_detrended": float(min_detrended),
        "waviness": float(waviness)}

def _get_time_matrix(dataset: dict, X: np.ndarray, time: np.ndarray | None = None) -> np.ndarray:
    """Return time coordinates as a 2D matrix matching X.

    A shared 1D time axis is broadcast without copying. A 2D array
    supports individual times and NaN-padded curves.
    """
    if time is None:
        time = dataset.get("time")

    n_curves, n_samples = X.shape

    if time is None:
        common_time = np.linspace(0.0, 1.0, n_samples)
        return np.broadcast_to(common_time, X.shape)

    time = np.asarray(time, dtype=np.float64)

    if time.ndim == 1:
        if len(time) != n_samples:
            raise ValueError(
                "The 1D time array must match the number of columns in X."
            )
        return np.broadcast_to(time, X.shape)

    if time.ndim == 2:
        if time.shape != X.shape:
            raise ValueError(
                "The 2D time array must have the same shape as X."
            )
        return time

    raise ValueError("time must be a 1D or 2D array.")


def _initialize_feature_worker(
    light_curves: np.ndarray,
    labels: np.ndarray,
    time_data: np.ndarray,
    feature_kwargs: dict,
) -> None:
    """Initialize each process with read-only references to the input arrays."""
    global _FEATURE_WORKER_X
    global _FEATURE_WORKER_LABELS
    global _FEATURE_WORKER_TIME
    global _FEATURE_WORKER_KWARGS

    _FEATURE_WORKER_X = light_curves
    _FEATURE_WORKER_LABELS = labels
    _FEATURE_WORKER_TIME = time_data
    _FEATURE_WORKER_KWARGS = feature_kwargs

    # Avoid accidental writes to arrays inherited from the parent process.
    _FEATURE_WORKER_X.flags.writeable = False
    _FEATURE_WORKER_LABELS.flags.writeable = False
    if _FEATURE_WORKER_TIME is not None:
        _FEATURE_WORKER_TIME.flags.writeable = False


def _extract_one_source_size(task: tuple[int, float]) -> tuple[int, np.ndarray, int]:
    """Extract features for every curve belonging to one source size."""
    if _FEATURE_WORKER_X is None or _FEATURE_WORKER_LABELS is None:
        raise RuntimeError("Feature-extraction worker was not initialized.")

    group_index, source_size = task
    curve_indices = np.flatnonzero(
        np.isclose(_FEATURE_WORKER_LABELS, source_size, rtol=1e-7, atol=1e-9)
    )

    if curve_indices.size == 0:
        raise RuntimeError(
            f"No light curves found for source size {source_size}."
        )

    feature_block = np.empty(
        (curve_indices.size, len(FEATURE_NAMES)),
        dtype=np.float32,
    )

    for local_index, curve_index in enumerate(curve_indices):
        curve = _FEATURE_WORKER_X[curve_index]

        if _FEATURE_WORKER_TIME is None:
            curve_time = None
        elif _FEATURE_WORKER_TIME.ndim == 1:
            curve_time = _FEATURE_WORKER_TIME
        else:
            curve_time = _FEATURE_WORKER_TIME[curve_index]

        try:
            features = extract_lightcurve_features(
                magnitudes=curve,
                time=curve_time,
                **_FEATURE_WORKER_KWARGS,
            )
        except Exception as exc:
            raise RuntimeError(
                "Feature extraction failed for original curve index "
                f"{curve_index}, R_half={source_size}: {exc}"
            ) from exc

        feature_block[local_index] = [
            features[name] for name in FEATURE_NAMES
        ]

    return group_index, feature_block, curve_indices.size


def parametrize_training_dataset(
    dataset: dict,
    k_levels: int = 8,
    level_step: float = 0.1,
    noise_present: bool = False,
    derivative_window_points: int | None = None,
    clean_window_points: int = 5,
    noisy_window_points: int = 7,
    gap_threshold: float | None = None,
    n_workers: int = 10,
) -> dict:
    """Extract light-curve features in parallel, grouping by source size.

    One process is assigned to each unique source-size label, up to
    ``n_workers`` processes. Each process handles every light curve for
    its assigned R_half value. Results are restored to the original row
    order, so labels and metadata remain aligned with the feature matrix.

    The input light-curve and time arrays are shared read-only between
    Linux forked processes (copy-on-write); only the comparatively small
    feature blocks are returned to the parent process.
    """
    light_curves = np.asarray(dataset["X"])
    if light_curves.ndim != 2:
        raise ValueError(
            "dataset['X'] must have shape (N_curves, N_samples)."
        )

    # The generator currently writes labels as uppercase Y. Accept lowercase y
    # as well for compatibility with older datasets.
    if "Y" in dataset:
        labels = np.asarray(dataset["Y"], dtype=np.float64).reshape(-1)
    elif "y" in dataset:
        labels = np.asarray(dataset["y"], dtype=np.float64).reshape(-1)
    else:
        raise KeyError(
            "Dataset must contain source-size labels under 'Y' or 'y'. "
            "Parallel grouping requires a source-size label for each curve."
        )

    if labels.size != light_curves.shape[0]:
        raise ValueError(
            "The number of source-size labels must equal the number of light curves."
        )
    if not np.all(np.isfinite(labels)):
        raise ValueError("Source-size labels must all be finite.")
    if n_workers < 1:
        raise ValueError("n_workers must be at least 1.")

    # Store a shared 1D time vector when possible; for seasonal-gap or
    # independently sampled datasets this will normally be 2D and NaN-padded.
    time_data = dataset.get("time")
    if time_data is not None:
        time_data = np.asarray(time_data, dtype=np.float64)
        if time_data.ndim == 1:
            if time_data.size != light_curves.shape[1]:
                raise ValueError(
                    "The 1D time array must match the number of light-curve samples."
                )
        elif time_data.ndim == 2:
            if time_data.shape != light_curves.shape:
                raise ValueError(
                    "The 2D time array must have the same shape as X."
                )
        else:
            raise ValueError("time must be a 1D or 2D array.")

    # Preserve the existing seasonal-gap threshold convention.
    if gap_threshold is None:
        gap_duration = dataset.get("seasonal_gap_duration")
        if gap_duration is not None:
            gap_threshold = 0.5 * float(gap_duration)

    if derivative_window_points is not None:
        selected_window = derivative_window_points
    else:
        selected_window = (
            noisy_window_points if noise_present else clean_window_points
        )

    if selected_window < 3 or selected_window % 2 == 0:
        raise ValueError("The derivative window must be an odd integer >= 3.")

    feature_kwargs = {
        "k_levels": k_levels,
        "level_step": level_step,
        "noise_present": noise_present,
        "derivative_window_points": derivative_window_points,
        "clean_window_points": clean_window_points,
        "noisy_window_points": noisy_window_points,
        "gap_threshold": gap_threshold,
    }

    source_sizes = np.unique(labels)
    worker_count = min(int(n_workers), len(source_sizes))
    if worker_count == 0:
        raise ValueError("No source-size groups found in the dataset.")

    print("\nPARALLEL FEATURE EXTRACTION")
    print("----------------------------------------")
    print(f"Number of light curves: {light_curves.shape[0]}")
    print(f"Unique source sizes:    {len(source_sizes)}")
    print(f"CPU workers:            {worker_count}")
    print(f"Features per curve:     {len(FEATURE_NAMES)}")
    print(f"Derivative window:      {selected_window}")
    print(f"Gap threshold:          {gap_threshold}")

    # Spawn-safe fallback: on Linux/HPC, fork lets workers inherit large arrays
    # without serializing a full copy to each process.
    available_methods = mp.get_all_start_methods()
    start_method = "fork" if "fork" in available_methods else "spawn"
    context = mp.get_context(start_method)

    tasks = [
        (group_index, float(source_size))
        for group_index, source_size in enumerate(source_sizes)
    ]

    feature_matrix = np.full(
        (light_curves.shape[0], len(FEATURE_NAMES)),
        np.nan,
        dtype=np.float32,
    )

    start_time = time.perf_counter()
    completed_curves = 0

    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=_initialize_feature_worker,
        initargs=(light_curves, labels, time_data, feature_kwargs),
    ) as executor:
        futures = {
            executor.submit(_extract_one_source_size, task): task
            for task in tasks
        }

        for future in as_completed(futures):
            group_index, feature_block, count = future.result()
            source_size = source_sizes[group_index]
            indices = np.flatnonzero(
                np.isclose(labels, source_size, rtol=1e-7, atol=1e-9)
            )

            if len(indices) != len(feature_block):
                raise RuntimeError(
                    f"Returned feature count does not match curve count for R_half={source_size}."
                )

            feature_matrix[indices] = feature_block
            completed_curves += count

            print(
                f"Completed R_half={source_size:.6g}: "
                f"{count} curves ({completed_curves}/{len(labels)} total)."
            )

    if completed_curves != len(labels) or not np.all(np.isfinite(feature_matrix)):
        raise RuntimeError(
            "Parallel feature extraction did not produce a complete finite feature matrix."
        )

    elapsed = time.perf_counter() - start_time
    print("----------------------------------------")
    print(f"Feature extraction completed in {elapsed:.2f} seconds.")

    result = dataset.copy()
    result["features"] = feature_matrix
    result["feature_names"] = np.asarray(FEATURE_NAMES)
    result["feature_extraction_workers"] = worker_count
    result["feature_extraction_seconds"] = elapsed
    result["derivative_window_points"] = selected_window
    result["derivative_gap_threshold"] = (
        np.nan if gap_threshold is None else float(gap_threshold)
    )
    result["derivative_noise_present"] = bool(noise_present)

    return result

#====================================================================================================================================
#SAVE
def save_dataset(dataset: dict, filename: str = "glot_microlensing_training_features_toy.npz"):
    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)
#====================================================================================================================================
#MAIN
def main():
    dataset = load_dataset(
        "light_curve_output/test50000LC.npz"
    )
    print("LIGHT CURVES LOADED")

    dataset_features = parametrize_training_dataset(
        dataset,
        k_levels=8,
        level_step=0.1,
        noise_present=bool(np.asarray(dataset.get("noise", False)).item()),
        derivative_window_points=None,
        clean_window_points=5,
        noisy_window_points=7,
        gap_threshold=None,
        n_workers=10,
    )

    print("LIGHT CURVES PARAMETRIZED")
    save_dataset(
        dataset_features,
        "features_extraction_output/glot_microlensing_training_features_toy.npz",
    )
    print("FEATURES EXTRACTED AND SAVED")

if __name__ == "__main__":
    main()