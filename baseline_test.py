import os
from dotenv import load_dotenv
import numpy as np
import pandas as pd
from pathlib import Path

import turing_deinterleaving_challenge as tdc
from turing_deinterleaving_challenge.data.structure import PulseTrain

load_dotenv()

win_length = 1024
min_emitters = 2

# Point directly at our downloaded stare validation folder
tdc_stare = tdc.DeinterleavingChallengeDataset(
    local_path=Path("../data/stare/val_stare/"),
    window_length=win_length,
    min_emitters=min_emitters
)

print("Number of valid windows:", len(tdc_stare))

# PATCHED: manually fetch data + labels ourselves, bypassing the buggy __getitem__
file_idx, start_pulse_idx = tdc_stare.start_files_and_indices[0]
end_pulse_idx = start_pulse_idx + win_length
data_file = tdc_stare.data_files[file_idx]

pulse_train = PulseTrain.load(data_file)
pt_data = pulse_train.data[start_pulse_idx:end_pulse_idx]
emitter_l = pulse_train.labels[start_pulse_idx:end_pulse_idx]

print("pt_data shape:", pt_data.shape)
print("emitter_l shape:", emitter_l.shape)
print("Unique emitters in this window:", len(np.unique(emitter_l)))