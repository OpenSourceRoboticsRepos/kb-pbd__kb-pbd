#!/usr/bin/env bash
# Runs the authors' scripts unchanged in a temporary copy. main.py stops at an import, before any training.
set -uo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
cp -r "$repo/grasp_recognition_lstm" "$repo/dataset" "$work/"
cd "$work/grasp_recognition_lstm" || exit 1
echo "== A. released scripts, unchanged =="
if [ -d dataloader ]; then
  echo "main.py: training code present, not run"
else
  python main.py 2>&1 | tail -1 | sed 's/^/main.py: /'
fi
for rec in idle index_finger_extension tripod small_diameter tip_pinch; do
  python data_parser.py "$work/dataset/$rec" frame_count 50 "$work/parsed_$rec" > "$work/log" 2>&1
  code=$?
  sizes="$(find "$work/parsed_$rec" -name '*_data.txt' -exec wc -l {} \; | awk '{print $1}' | sort -n | uniq -c | awk '{printf "%s files of %s rows; ", $1, $2}')"
  echo "data_parser.py $rec: exit $code; ${sizes}$(tail -1 "$work/log" | cut -c1-90)"
done
rm -rf "$work"
