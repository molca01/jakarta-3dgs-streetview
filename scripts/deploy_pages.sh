#!/usr/bin/env bash
# Publish the viewer to GitHub Pages (gh-pages branch of origin): https://<owner>.github.io/<repo>/
#
#   bash scripts/deploy_pages.sh              # no API keys in the public bundle (plain globe, no Google 3D tiles)
#   WITH_KEYS=1 bash scripts/deploy_pages.sh  # embed viewer/.env keys: restrict the Google key to the Pages URL first
#
# Ships viewer/public/corridors (generated, gitignored) and leaves out viewer/public/bench (test models).
set -euo pipefail
cd "$(dirname "$0")/../viewer"
remote=$(git remote get-url origin)
repo=$(basename "$remote" .git)
out=$(mktemp -d)
export MSYS_NO_PATHCONV=1 VITE_BASE="/$repo/"
if [ -z "${WITH_KEYS:-}" ]; then export VITE_GOOGLE_MAPS_API_KEY= VITE_CESIUM_ION_TOKEN=; fi
npx vite build --outDir "$(cd "$out" && pwd -W 2>/dev/null || pwd)" --emptyOutDir
rm -rf "$out/bench"
touch "$out/.nojekyll"
src=$(git rev-parse --short HEAD)
cd "$out"
git init -q -b gh-pages
git add -A
git -c core.autocrlf=false commit -q -m "Viewer build from $src"
git push -q -f "$remote" gh-pages
echo "pushed $src -> $remote gh-pages"
