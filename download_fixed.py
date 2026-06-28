from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
import os

load_dotenv()
token = os.getenv("HUGGING_FACE_TOKEN")

save_dir = Path("../data")

# Download just the small validation sets for both stare and scan
# val sets are 250 files each — still large, so we restrict further with allow_patterns

result = snapshot_download(
    repo_id="egunn-turing/turing-deinterleaving-challenge",
    repo_type="dataset",
    local_dir=save_dir,
    allow_patterns=[
        "stare/val_stare/config_1.h5",
        "stare/val_stare/config_2.h5",
        "scan/val_scan/config_1.h5",
        "scan/val_scan/config_2.h5",
    ],
    token=token,
    max_workers=2,
)

print("Download finished:", result)