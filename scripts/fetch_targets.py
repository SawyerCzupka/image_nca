# scripts/fetch_targets.py
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/googlefonts/noto-emoji/"
    "main/png/128/emoji_u1f98e.png"
)
dest = Path("targets/lizard.png")
dest.parent.mkdir(exist_ok=True)
urllib.request.urlretrieve(URL, dest)
print(f"Saved to {dest}")
