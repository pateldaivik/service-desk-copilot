#!/usr/bin/env bash
# Copy three GitLab handbook folders into data/handbook (gitignored).
# Run: bash scripts/fetch_handbook.sh
set -euo pipefail

REPO=https://gitlab.com/gitlab-com/content-sites/handbook.git
FOLDERS=(security people-group eta)  # eta = Enterprise Technology & AI
CACHE=data/.handbook-repo
OUT=data/handbook

if [ ! -d "$CACHE" ]; then
  git clone --depth 1 --filter=blob:none --sparse "$REPO" "$CACHE"
fi
git -C "$CACHE" sparse-checkout set "${FOLDERS[@]/#/content/handbook/}"

rm -rf "$OUT" && mkdir -p "$OUT"
for f in "${FOLDERS[@]}"; do
  cp -R "$CACHE/content/handbook/$f" "$OUT/$f"
done
echo "pages: $(find "$OUT" -name '*.md' | wc -l)"
