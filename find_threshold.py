import sys
sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import v_measure_score
import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain
from turing_deinterleaving_challenge.features.feature_engineering import (
    pri_coefficient_of_variation
)

win_length = 1024
min_emitters = 2
n_windows = 50

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

THRESHOLDS = [3.0, 5.0, 8.0, 15.0, 50.0, 999.0]

results = {t: [] for t in THRESHOLDS}
baseline_scores = []

print(f"Sweeping thresholds across {n_windows} windows...")

for i in range(n_windows):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(pt_data)
    clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
    predicted = clusterer.fit_predict(X_scaled)

    baseline_scores.append(v_measure_score(emitter_l, predicted))

    for threshold in THRESHOLDS:
        validated = predicted.copy()
        for cluster_id in [c for c in np.unique(predicted) if c != -1]:
            mask = predicted == cluster_id
            cluster_toa = np.sort(pt_data[mask, 0])
            if len(cluster_toa) < 4:
                validated[mask] = -1
                continue
            cv = pri_coefficient_of_variation(cluster_toa)
            if cv > threshold:
                validated[mask] = -1
        results[threshold].append(v_measure_score(emitter_l, validated))

print()
print("="*55)
print("THRESHOLD SWEEP RESULTS")
print("="*55)
print(f"Baseline (no PRI validation): {np.mean(baseline_scores):.4f}")
print("-"*55)
print(f"{'Threshold':<12} {'Mean V':>10} {'vs Baseline':>12}")
for t in THRESHOLDS:
    mv = np.mean(results[t])
    diff = mv - np.mean(baseline_scores)
    print(f"{t:<12} {mv:>10.4f} {diff:>+12.4f}")