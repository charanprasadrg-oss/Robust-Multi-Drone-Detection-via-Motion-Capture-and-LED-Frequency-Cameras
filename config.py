import os

# --------------------------
# Paths
# --------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

MOCAP_FILE = os.path.join(DATA_DIR, "mocap_data.csv")
LED_FILE = os.path.join(DATA_DIR, "led_data.csv")

DRONE_ASSIGNMENTS_FILE = os.path.join(OUTPUT_DIR, "drone_assignments.csv")

# --------------------------
# CSV Column names
# --------------------------
MOCAP_TIME_COL = "timestamp_sec"
MOCAP_ID_COL = "drone_id"
MOCAP_X_COL = "x"
MOCAP_Y_COL = "y"
MOCAP_Z_COL = "z"

LED_TIME_COL = "timestamp_sec"
LED_TRACK_ID_COL = "led_track_id"
LED_INTENSITY_COL = "intensity"

# --------------------------
# LED signal processing
# --------------------------
# Sampling rate of LED data (approx, Hz). Adjust to your camera frame rate.
LED_SAMPLE_RATE_HZ = 100.0

# Expected LED blink frequencies for each drone [Hz].
# Example: drone 1 => 10 Hz, drone 2 => 15 Hz, etc.
# In real experiments, these are chosen so each drone has a unique frequency.
DRONE_LED_FREQUENCIES = {
    1: 10.0,
    2: 15.0,
    3: 20.0,
}

# Frequency tolerance when matching LED track to drone frequency [Hz]
FREQ_TOLERANCE_HZ = 1.0

# Minimum signal power (or dominance) threshold to accept frequency as valid
MIN_PEAK_POWER_RATIO = 3.0  # peak / mean_power must exceed this

# --------------------------
# Occlusion handling
# --------------------------
# Maximum allowed time gap (seconds) for which LED can be occluded
# but still considered the same track (interpolation allowed)
MAX_OCCLUSION_GAP_SEC = 0.2

# --------------------------
# Misc
# --------------------------
# If True, will generate some debug plots (requires matplotlib)
GENERATE_PLOTS = True