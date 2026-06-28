import sys
sys.path.insert(0, "src")
import numpy as np
import csv
from pathlib import Path
from sklearn.cluster import HDBSCAN
from sklearn.metrics import v_measure_score, adjusted_rand_score
import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain
from ablation_features import get_feature_matrix

win_length = 1024
min_emitters = 2
n_windows = 100

tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/test_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

CONFIGS = ['raw', 'scaled', 'pri_only', 'augmented']
results = {c: {'v': [], 'ari': []} for c in CONFIGS}

print(f"Running ablation study on {n_windows} windows...")
print("="*60)

for i in range(n_windows):
    file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[i]
    end_pulse_idx = start_pulse_idx + win_length
    data_file = tdc_stare.data_files[file_idx]

    pulse_train = PulseTrain.load(data_file)
    pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
    emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx].flatten()

    for config in CONFIGS:
        try:
            X = get_feature_matrix(pt_data, config)
            clusterer = HDBSCAN(cluster_selection_epsilon=0.0)
            predicted = clusterer.fit_predict(X)
            v = v_measure_score(emitter_l, predicted)
            a = adjusted_rand_score(emitter_l, predicted)
        except Exception:
            v, a = 0.0, 0.0
        results[config]['v'].append(v)
        results[config]['ari'].append(a)

    if (i+1) % 10 == 0:
        print(f"  Completed {i+1}/{n_windows} windows")

print()
print("="*60)
print("ABLATION STUDY RESULTS")
print("="*60)
print(f"{'Config':<12} {'Mean V':>10} {'Median V':>10} {'Mean ARI':>10}")
print("-"*45)
for config in CONFIGS:
    mv  = np.mean(results[config]['v'])
    mdv = np.median(results[config]['v'])
    ma  = np.mean(results[config]['ari'])
    print(f"{config:<12} {mv:>10.4f} {mdv:>10.4f} {ma:>10.4f}")

with open('ablation_results.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['config', 'mean_v', 'median_v', 'mean_ari'])
    for config in CONFIGS:
        writer.writerow([
            config,
            round(np.mean(results[config]['v']), 4),
            round(np.median(results[config]['v']), 4),
            round(np.mean(results[config]['ari']), 4)
        ])

print()
print("Results saved to ablation_results.csv")