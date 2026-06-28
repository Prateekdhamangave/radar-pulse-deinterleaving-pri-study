import numpy as np

def compute_toa_differences(toa: np.ndarray) -> np.ndarray:
    """
    Given a sorted array of Time of Arrival values,
    compute consecutive differences (raw PRI sequence).
    toa: shape (n_pulses,)
    returns: shape (n_pulses - 1,)
    """
    return np.diff(toa)

def pri_mean(toa: np.ndarray) -> float:
    """Mean PRI — core emitter rhythm identifier."""
    diffs = compute_toa_differences(toa)
    return float(np.median(diffs))

def pri_variance(toa: np.ndarray) -> float:
    """PRI variance — distinguishes fixed vs jittered emitters."""
    diffs = compute_toa_differences(toa)
    return float(np.std(diffs))

def pri_coefficient_of_variation(toa: np.ndarray) -> float:
    """
    Normalised jitter measure — std/mean.
    Scale-independent: works regardless of PRI magnitude.
    """
    diffs = compute_toa_differences(toa)
    mean = np.median(diffs)
    if mean == 0:
        return 0.0
    return float(np.std(diffs) / mean)

def pri_modulation_type(toa: np.ndarray) -> int:
    """
    Rule-based PRI modulation type classifier.
    Returns:
        0 = Fixed PRI (very low variance)
        1 = Jittered PRI (moderate variance)
        2 = Staggered PRI (multi-modal differences)
        3 = Unknown / complex
    """
    diffs = compute_toa_differences(toa)
    cv = pri_coefficient_of_variation(toa)

    if cv < 0.02:
        return 0  # Fixed

    # Check for stagger: are there 2-3 distinct PRI values?
    rounded = np.round(diffs, decimals=-1)
    unique_vals = np.unique(rounded)
    if 2 <= len(unique_vals) <= 5:
        return 2  # Staggered

    if cv < 0.3:
        return 1  # Jittered

    return 3  # Unknown / complex

def rf_stability(rf: np.ndarray) -> float:
    """
    Standard deviation of Centre Frequency within a window.
    Low value = frequency-stable emitter.
    High value = frequency-agile emitter.
    """
    return float(np.std(rf))

def pw_consistency(pw: np.ndarray) -> float:
    """
    Coefficient of variation of Pulse Width within a window.
    Low value = consistent PW (characteristic of one emitter).
    """
    mean = np.mean(pw)
    if mean == 0:
        return 0.0
    return float(np.std(pw) / mean)

def aoa_concentration(aoa: np.ndarray) -> float:
    """
    Variance of Angle of Arrival within a window.
    Low value = pulses arriving from a consistent direction (one emitter).
    """
    return float(np.std(aoa))

def extract_all_features(window: np.ndarray) -> np.ndarray:
    """
    Given a PDW window of shape (n_pulses, 5),
    columns assumed: [ToA, CF, PW, AoA, Amplitude]
    Returns a 1D feature vector of 8 PRI-derived features.
    """
    toa = window[:, 0]
    cf  = window[:, 1]
    pw  = window[:, 2]
    aoa = window[:, 3]

    features = np.array([
        pri_mean(toa),
        pri_variance(toa),
        pri_coefficient_of_variation(toa),
        float(pri_modulation_type(toa)),
        rf_stability(cf),
        pw_consistency(pw),
        aoa_concentration(aoa),
    ])
    return features