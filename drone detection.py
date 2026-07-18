# main.py
"""
Drone Detection via LED Frequency and Motion-Capture Data
---------------------------------------------------------

Implements a Python-based drone detection algorithm using:
- Motion-capture trajectories (3D position over time)
- LED intensity signals from high-speed camera

Features:
- LED frequency analysis to identify each drone by its unique blink frequency.
- Handling of LED occlusion and signal gaps using interpolation and robust matching.
- Robust assignment of LED tracks to mocap drone IDs in multi-drone scenarios.
- Output of per-time-step assignment and basic plots for validation.

Intended usage:
- Run offline on recorded mocap + LED datasets from the FOCAS lab.
- Supports multiple drones with different LED blink frequencies.

Author: (Your Name), FOCAS Lab, IISc Bangalore
"""

import os
import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.interpolate import interp1d

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import config


# --------------------------
# Helper functions
# --------------------------

def ensure_dirs():
    """Create output directories if they don't exist."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.PLOTS_DIR, exist_ok=True)


def load_mocap_data() -> pd.DataFrame:
    """Load motion-capture CSV data."""
    df = pd.read_csv(config.MOCAP_FILE)
    # Ensure sorted by time
    df = df.sort_values(by=[config.MOCAP_TIME_COL, config.MOCAP_ID_COL]).reset_index(drop=True)
    return df


def load_led_data() -> pd.DataFrame:
    """Load LED CSV data."""
    df = pd.read_csv(config.LED_FILE)
    df = df.sort_values(by=[config.LED_TIME_COL, config.LED_TRACK_ID_COL]).reset_index(drop=True)
    return df


def detrend_and_normalize(signal: np.ndarray) -> np.ndarray:
    """Remove mean and normalize amplitude for robust frequency analysis."""
    if len(signal) == 0:
        return signal
    s = signal.astype(float)
    s = s - np.mean(s)
    max_abs = np.max(np.abs(s))
    if max_abs > 0:
        s = s / max_abs
    return s


def estimate_dominant_frequency(
    times: np.ndarray, values: np.ndarray, fs_est: float
) -> Tuple[float, float]:
    """
    Estimate dominant frequency in the LED signal using Welch's method.

    Returns:
        (dominant_freq_hz, peak_to_mean_power_ratio)
    """
    if len(values) < 10:
        return 0.0, 0.0

    signal = detrend_and_normalize(values)
    # Use Welch to get PSD
    freqs, psd = welch(signal, fs=fs_est, nperseg=min(len(signal), 256))

    # Ignore DC (0 Hz)
    valid_idx = freqs > 0
    freqs = freqs[valid_idx]
    psd = psd[valid_idx]
    if len(freqs) == 0:
        return 0.0, 0.0

    # Dominant peak
    peak_idx = np.argmax(psd)
    peak_freq = freqs[peak_idx]
    peak_power = psd[peak_idx]
    mean_power = np.mean(psd) if np.mean(psd) > 0 else 1e-9

    return float(peak_freq), float(peak_power / mean_power)


def group_led_tracks(df_led: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Group LED data by track ID.

    Returns:
        dict: led_track_id -> DataFrame with [time, intensity]
    """
    tracks = {}
    for track_id, group in df_led.groupby(config.LED_TRACK_ID_COL):
        g = group[[config.LED_TIME_COL, config.LED_INTENSITY_COL]].copy()
        g = g.sort_values(by=config.LED_TIME_COL)
        tracks[str(track_id)] = g.reset_index(drop=True)
    return tracks


def interpolate_occlusions(times: np.ndarray, values: np.ndarray, max_gap_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Handle occlusions by linearly interpolating small gaps in the signal.

    times, values: original arrays
    max_gap_sec: maximum gap (in seconds) that we allow to interpolate

    Returns:
        (new_times, new_values) with small gaps filled.
    """
    if len(times) < 2:
        return times, values

    # Find gaps
    diffs = np.diff(times)
    large_gaps = diffs > max_gap_sec

    if not np.any(large_gaps):
        # no large gaps, just interpolate to a uniform grid for FFT
        t_uniform = np.arange(times[0], times[-1], 1.0 / config.LED_SAMPLE_RATE_HZ)
        f = interp1d(times, values, kind="linear", fill_value="extrapolate")
        v_uniform = f(t_uniform)
        return t_uniform, v_uniform

    # For simplicity, we only interpolate if all gaps are smaller than max_gap_sec
    # If there's a large gap, we treat as two separate segments and take the longest.
    segments = []
    start_idx = 0
    for i, is_large in enumerate(large_gaps):
        if is_large:
            segments.append((start_idx, i + 1))
            start_idx = i + 1
    segments.append((start_idx, len(times)))

    # Choose the longest segment
    best_seg = max(segments, key=lambda s: s[1] - s[0])
    seg_times = times[best_seg[0]: best_seg[1]]
    seg_values = values[best_seg[0]: best_seg[1]]

    if len(seg_times) < 2:
        return seg_times, seg_values

    t_uniform = np.arange(seg_times[0], seg_times[-1], 1.0 / config.LED_SAMPLE_RATE_HZ)
    f = interp1d(seg_times, seg_values, kind="linear", fill_value="extrapolate")
    v_uniform = f(t_uniform)
    return t_uniform, v_uniform


def match_track_to_drone(peak_freq: float) -> int:
    """
    Match LED dominant frequency to a drone ID using DRONE_LED_FREQUENCIES.
    Returns:
        drone_id (int) or -1 if no good match.
    """
    best_drone = -1
    best_diff = float("inf")
    for drone_id, f_expected in config.DRONE_LED_FREQUENCIES.items():
        diff = abs(peak_freq - f_expected)
        if diff < best_diff:
            best_diff = diff
            best_drone = drone_id
    if best_diff <= config.FREQ_TOLERANCE_HZ:
        return best_drone
    else:
        return -1


# --------------------------
# Main pipeline
# --------------------------

def analyze_led_tracks(df_led: pd.DataFrame) -> Dict[str, Dict]:
    """
    Analyze each LED track:
      - handle occlusions
      - estimate dominant frequency
      - match to drone ID

    Returns:
        track_info: dict[track_id] = {
            "peak_freq": float,
            "peak_ratio": float,
            "assigned_drone_id": int
        }
    """
    track_groups = group_led_tracks(df_led)
    track_info = {}

    for track_id, g in track_groups.items():
        times = g[config.LED_TIME_COL].values
        values = g[config.LED_INTENSITY_COL].values

        # Handle occlusions and interpolate to uniform sampling
        times_uniform, values_uniform = interpolate_occlusions(
            times, values, config.MAX_OCCLUSION_GAP_SEC
        )

        if len(times_uniform) < 10:
            peak_freq, ratio = 0.0, 0.0
        else:
            peak_freq, ratio = estimate_dominant_frequency(
                times_uniform, values_uniform, config.LED_SAMPLE_RATE_HZ
            )

        # Assign to drone based on frequency
        if ratio >= config.MIN_PEAK_POWER_RATIO:
            drone_id = match_track_to_drone(peak_freq)
        else:
            drone_id = -1

        track_info[track_id] = {
            "peak_freq": peak_freq,
            "peak_ratio": ratio,
            "assigned_drone_id": drone_id,
        }

    return track_info


def create_time_grid(df_mocap: pd.DataFrame, df_led: pd.DataFrame) -> np.ndarray:
    """
    Create a unified time grid across mocap and LED data for assignment.

    Strategy:
      - min common time to max common time
      - step based on mocap time resolution
    """
    t_mocap = df_mocap[config.MOCAP_TIME_COL].values
    t_led = df_led[config.LED_TIME_COL].values
    t_min = max(np.min(t_mocap), np.min(t_led))
    t_max = min(np.max(t_mocap), np.max(t_led))

    if t_max <= t_min:
        raise ValueError("No overlapping time region between mocap and LED data.")

    # Mocap step estimate
    mocap_diffs = np.diff(np.unique(t_mocap))
    dt = np.median(mocap_diffs) if len(mocap_diffs) > 0 else 0.01

    return np.arange(t_min, t_max, dt)


def assign_led_tracks_to_times(
    df_led: pd.DataFrame, track_info: Dict[str, Dict], time_grid: np.ndarray
) -> pd.DataFrame:
    """
    Build a time-aligned table of which drone (if any) each LED track indicates at each time.

    Returns:
        DataFrame with columns:
            time, drone_id, led_track_id
    """
    rows = []
    # Filter only tracks that have a valid drone assignment
    valid_tracks = {tid: info for tid, info in track_info.items() if info["assigned_drone_id"] != -1}
    if not valid_tracks:
        print("No valid LED tracks assigned to any drone. Check thresholds or data.")
        return pd.DataFrame(columns=["time", "drone_id", "led_track_id"])

    for track_id, info in valid_tracks.items():
        d_id = info["assigned_drone_id"]
        g = df_led[df_led[config.LED_TRACK_ID_COL] == track_id].copy()
        g_times = g[config.LED_TIME_COL].values
        g_int = g[config.LED_INTENSITY_COL].values

        if len(g_times) < 2:
            continue

        # Interpolate intensity for each time in the grid within track range
        f_int = interp1d(g_times, g_int, bounds_error=False, fill_value=0.0)
        t_min, t_max = g_times[0], g_times[-1]

        for t in time_grid:
            if t < t_min or t > t_max:
                continue
            rows.append({
                "time": t,
                "drone_id": d_id,
                "led_track_id": track_id,
                "intensity": float(f_int(t))
            })

    df_assign = pd.DataFrame(rows)
    if len(df_assign) == 0:
        return df_assign

    # For each time and drone, keep the track with highest intensity (if multiple)
    df_assign = df_assign.sort_values(by=["time", "drone_id", "intensity"], ascending=[True, True, False])
    df_assign = df_assign.drop_duplicates(subset=["time", "drone_id"], keep="first")
    df_assign = df_assign.reset_index(drop=True)
    return df_assign


def join_with_mocap(df_mocap: pd.DataFrame, df_led_assign: pd.DataFrame, time_grid: np.ndarray) -> pd.DataFrame:
    """
    Join LED-based drone assignments with mocap trajectories on a time grid.

    Outputs a per-time-step table summarizing presence per drone.
    """
    rows = []
    drone_ids = sorted(df_mocap[config.MOCAP_ID_COL].unique())

    # Prepare mocap interpolation for each drone
    mocap_interps = {}
    for d_id in drone_ids:
        g = df_mocap[df_mocap[config.MOCAP_ID_COL] == d_id].copy()
        t = g[config.MOCAP_TIME_COL].values
        x = g[config.MOCAP_X_COL].values
        y = g[config.MOCAP_Y_COL].values
        z = g[config.MOCAP_Z_COL].values
        if len(t) < 2:
            continue
        mocap_interps[d_id] = {
            "x": interp1d(t, x, bounds_error=False, fill_value="extrapolate"),
            "y": interp1d(t, y, bounds_error=False, fill_value="extrapolate"),
            "z": interp1d(t, z, bounds_error=False, fill_value="extrapolate"),
        }

    for t in time_grid:
        row = {"time": t}
        # For each drone, find if LED says it's visible/active at this time
        visible_drones = df_led_assign[df_led_assign["time"] == t]["drone_id"].unique()
        for d_id in drone_ids:
            vis = int(d_id in visible_drones)
            row[f"drone_{d_id}_visible"] = vis
            # Optionally also store estimated mocap position
            if d_id in mocap_interps:
                row[f"drone_{d_id}_x"] = float(mocap_interps[d_id]["x"](t))
                row[f"drone_{d_id}_y"] = float(mocap_interps[d_id]["y"](t))
                row[f"drone_{d_id}_z"] = float(mocap_interps[d_id]["z"](t))
        rows.append(row)

    return pd.DataFrame(rows)


def plot_example_track(track_id: str, g: pd.DataFrame, peak_freq: float, output_path: str):
    """Optional: plot LED intensity over time with estimated frequency."""
    if plt is None:
        return
    times = g[config.LED_TIME_COL].values
    values = g[config.LED_INTENSITY_COL].values

    plt.figure(figsize=(8, 4))
    plt.plot(times, values, label="LED intensity")
    plt.xlabel("Time [s]")
    plt.ylabel("Intensity")
    plt.title(f"LED Track {track_id}, peak freq ~ {peak_freq:.2f} Hz")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    ensure_dirs()
    print("[INFO] Loading data...")
    df_mocap = load_mocap_data()
    df_led = load_led_data()

    print("[INFO] Analyzing LED tracks (frequency & occlusion handling)...")
    track_info = analyze_led_tracks(df_led)

    # Optional: plot a few tracks for sanity check
    if config.GENERATE_PLOTS and plt is not None:
        track_groups = group_led_tracks(df_led)
        for track_id, info in list(track_info.items())[:5]:
            if track_id in track_groups:
                out_path = os.path.join(config.PLOTS_DIR, f"led_track_{track_id}.png")
                plot_example_track(track_id, track_groups[track_id], info["peak_freq"], out_path)

    # Print summary
    print("\n[INFO] Track summary:")
    for tid, info in track_info.items():
        print(f"  Track {tid}: peak_freq={info['peak_freq']:.2f} Hz, "
              f"ratio={info['peak_ratio']:.2f}, assigned_drone={info['assigned_drone_id']}")

    print("\n[INFO] Building time grid and assigning LED tracks over time...")
    time_grid = create_time_grid(df_mocap, df_led)

    df_assign = assign_led_tracks_to_times(df_led, track_info, time_grid)

    print("[INFO] Joining LED assignments with mocap trajectories...")
    df_time = join_with_mocap(df_mocap, df_assign, time_grid)

    print("[INFO] Saving drone assignments to:", config.DRONE_ASSIGNMENTS_FILE)
    df_time.to_csv(config.DRONE_ASSIGNMENTS_FILE, index=False)

    print("[INFO] Done.")


if __name__ == "__main__":
    main()