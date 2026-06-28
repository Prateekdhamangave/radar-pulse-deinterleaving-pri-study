import sys
sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import v_measure_score, adjusted_rand_score
import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain
from turing_deinterleaving_challenge.features.feature_engineering import (
    pri_coefficient_of_variation
)

win_length = 1024
min_emitters = 2
n_windows = 100
PRI_CV_THRESHOLD = 2.0

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

v_baseline = []
v_validated = []
ari_baseline = []
ari_validated = []

print(f"Running post-cluster PRI validation on {n_windows} windows...")
print("="*60)

for i in range(n_windows):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    # Step 1: cluster on scaled PDWs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(pt_data)
    clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
    predicted = clusterer.fit_predict(X_scaled)

    # Step 2: for each cluster, check PRI consistency
    validated = predicted.copy()
    unique_clusters = [c for c in np.unique(predicted) if c != -1]

    for cluster_id in unique_clusters:
        mask = predicted == cluster_id
        cluster_toa = np.sort(pt_data[mask, 0])  # ToA column

        if len(cluster_toa) < 4:
            # too few pulses to compute PRI reliably
            validated[mask] = -1
            continue

        cv = pri_coefficient_of_variation(cluster_toa)

        if cv > PRI_CV_THRESHOLD:
            # PRI is too irregular — likely a mixed cluster
            # mark as noise, let it be unassigned
            validated[mask] = -1

    # Step 3: evaluate both
    v_b = v_measure_score(emitter_l, predicted)
    v_v = v_measure_score(emitter_l, validated)
    a_b = adjusted_rand_score(emitter_l, predicted)
    a_v = adjusted_rand_score(emitter_l, validated)

    v_baseline.append(v_b)
    v_validated.append(v_v)
    ari_baseline.append(a_b)
    ari_validated.append(a_v)

    if (i+1) % 10 == 0:
        print(f"  Completed {i+1}/{n_windows} windows")

print()
print("="*60)
print("POST-CLUSTER PRI VALIDATION RESULTS")
print("="*60)
print(f"{'Method':<25} {'Mean V':>10} {'Median V':>10} {'Mean ARI':>10}")
print("-"*55)
print(f"{'Scaled HDBSCAN (baseline)':<25} {np.mean(v_baseline):>10.4f} {np.median(v_baseline):>10.4f} {np.mean(ari_baseline):>10.4f}")
print(f"{'+ PRI Validation':<25} {np.mean(v_validated):>10.4f} {np.median(v_validated):>10.4f} {np.mean(ari_validated):>10.4f}")
print()
improvement = np.mean(v_validated) - np.mean(v_baseline)
print(f"V-measure change from PRI validation: {improvement:+.4f}")