import os
from dotenv import load_dotenv
import numpy as np
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import v_measure_score, adjusted_rand_score

import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain

load_dotenv()

win_length = 1024
min_emitters = 2
n_windows_to_test = 100  # small sample for now

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

print("Total valid windows available:", len(tdc_stare))

v_measures = []
aris = []
true_emitter_counts = []

for i in range(n_windows_to_test):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    scaler = StandardScaler()
    pt_data_scaled = scaler.fit_transform(pt_data)

    clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
    predicted_labels = clusterer.fit_predict(pt_data_scaled)

    v = v_measure_score(emitter_l, predicted_labels)
    a = adjusted_rand_score(emitter_l, predicted_labels)
    v_measures.append(v)
    aris.append(a)
    true_emitter_counts.append(len(np.unique(emitter_l)))

    print(f"Window {i}: true_emitters={len(np.unique(emitter_l))}, "
          f"pred_clusters={len(np.unique(predicted_labels))}, V={v:.3f}, ARI={a:.3f}")

print()
print("=== Summary over", n_windows_to_test, "windows ===")
print("Mean V-measure:", np.mean(v_measures))
print("Median V-measure:", np.median(v_measures))
print("Mean ARI:", np.mean(aris))
print("Median ARI:", np.median(aris))
print()
print("=== Emitter count distribution across these windows ===")
unique_counts, counts_freq = np.unique(true_emitter_counts, return_counts=True)
for uc, cf in zip(unique_counts, counts_freq):
    print(f"{uc} emitters: {cf} windows")