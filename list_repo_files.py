from huggingface_hub import HfApi
from dotenv import load_dotenv
import os

load_dotenv()
token = os.getenv("HUGGING_FACE_TOKEN")

api = HfApi()
info = api.dataset_info("egunn-turing/turing-deinterleaving-challenge", token=token)

# Just print unique top-level folder prefixes, not every single file
prefixes = set()
for f in info.siblings:
    parts = f.rfilename.split("/")
    if len(parts) >= 2:
        prefixes.add("/".join(parts[:2]))

for p in sorted(prefixes):
    print(p)