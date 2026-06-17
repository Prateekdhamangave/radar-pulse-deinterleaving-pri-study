from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()
hf_token = os.getenv("HUGGING_FACE_TOKEN")

from turing_deinterleaving_challenge import download_dataset

save_dir = Path("../data")

download_dataset(
    save_dir=save_dir,
    subsets=["test"],
    hf_token=hf_token,
)

print("Download finished")