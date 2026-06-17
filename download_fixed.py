from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
import os

load_dotenv()
token = os.getenv("HUGGING_FACE_TOKEN")

save_dir = Path("../data")

result = snapshot_download(
    repo_id="egunn-turing/turing-deinterleaving-challenge",
    repo_type="dataset",
    local_dir=save_dir,
    allow_patterns=[
        "stare/test_stare/config_1.h5",
        "stare/test_stare/config_2.h5",
        "stare/test_stare/config_3.h5",
        "stare/test_stare/config_4.h5",
        "stare/test_stare/config_5.h5",
    ],
    token=token,
    max_workers=2,
)

print("Download finished:", result)