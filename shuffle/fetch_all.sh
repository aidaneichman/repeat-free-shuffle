#!/bin/sh
# Download the 100 Million Playlist Dataset slices listed in data/slices.txt from a public mirror,
# reduce each to per-playlist artist counts (data/slices/*.npz), and delete the raw JSON.
# The dataset itself is not redistributed here.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}
BASE="https://huggingface.co/datasets/jaxliu/Spotify_Million_Playlist_Dataset_Challenge/resolve/main"
DL=$(mktemp -d)
mkdir -p data/slices
while read -r f; do
  name=$(basename "$f" .json)
  [ -f "data/slices/$name.npz" ] && continue
  curl -sfL --retry 3 -o "$DL/cur.json" "$BASE/$f" || { echo "FAIL $f"; continue; }
  $PY -I shuffle/reduce_slice.py "$DL/cur.json" "data/slices/$name.npz" data/artist_map.json
  rm -f "$DL/cur.json"
done < data/slices.txt
rmdir "$DL"
