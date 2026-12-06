#!/usr/bin/env bash
# Usage: ./run_partB.sh /path/to/phh-dataset/data/pluribus
# (git clone https://github.com/uoftcprg/phh-dataset)
set -euo pipefail
D="$1"; R="$(dirname "$0")/../results"; mkdir -p "$R"
python3 -I load_pluribus.py "$D" "$R/partB_hands.json"
python3 -I analyze.py "$R/partB_hands.json" > "$R/partB_raw_stats.txt"
python3 -I allin_ev.py "$R/partB_hands.json" "$R/partB_allin_ev.json"
python3 -I hole_card_luck.py "$R/partB_hands.json" "$R/partB_allin_ev.json" "$R/partB_holecard.json"
python3 -I behavior.py "$R/partB_hands.json" "$R/partB_behavior.json"
