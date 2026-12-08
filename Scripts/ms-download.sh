#!/usr/bin/env bash
# Download a ModelScope model repo with aria2c (multi-connection, resumable).
# huggingface.co is slow or unreachable from here; ModelScope mirrors most
# mlx-community / Qwen repos under the same id.
#
#   Scripts/ms-download.sh <org/repo> [dest-root]   (default /Volumes/Samsung768/Models)
#
# Files land in <dest-root>/<org/repo>/ with the repo's own paths. Re-running
# resumes partial files and skips finished ones (aria2c -c + --auto-file-renaming=false).
set -euo pipefail

repo="${1:?usage: $0 <org/repo> [dest-root]}"
root="${2:-/Volumes/Samsung768/Models}"
dest="$root/$repo"
api="https://www.modelscope.cn/api/v1/models/$repo/repo/files?Recursive=true"
base="https://www.modelscope.cn/models/$repo/resolve/master"

command -v aria2c >/dev/null || { echo "aria2c not found (brew install aria2)" >&2; exit 1; }
mkdir -p "$dest"
list="$(mktemp)"
trap 'rm -f "$list"' EXIT

# One aria2c input entry per blob: URL, then indented out= and dir= options.
curl -fsSL --max-time 60 "$api" | python3 -c '
import json, sys, urllib.parse
base, dest = sys.argv[1], sys.argv[2]
data = json.load(sys.stdin)
if data.get("Code") != 200:
    sys.exit("ModelScope API error: %s" % data.get("Message"))
for f in data["Data"]["Files"]:
    if f.get("Type") != "blob":
        continue
    path = f["Path"]
    print(base + "/" + urllib.parse.quote(path))
    print("  out=" + path)
    print("  dir=" + dest)
' "$base" "$dest" > "$list"

echo "==> $repo -> $dest ($(grep -c '^http' "$list") files)"
aria2c -i "$list" -c -x16 -s16 -j4 -k1M --file-allocation=none \
    --auto-file-renaming=false --allow-overwrite=false \
    --console-log-level=warn --summary-interval=30 --retry-wait=5 --max-tries=20
echo "DONE $repo"
