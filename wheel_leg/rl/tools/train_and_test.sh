#!/bin/bash
# Long unattended run on the practice robots: train, then pass-test the checkpoints from 1/3 of the way on plus the
# final policy, and pick the best (no falls first, then the lowest score: shake and wag, standing and moving, against
# their limits). Robots: ROBOT=real2 (default, scored for smooth driving) or real1 (run d's scoring).
#   tools/train_and_test.sh <name> <steps> [more train.py arguments]
#   SKIP_TRAIN=1 tools/train_and_test.sh <name>      only the tests (for example after the laptop slept mid-run)
# Start it detached and kept awake, so it survives a closed terminal and a dark screen (keep the lid open, on power):
#   ( nohup caffeinate -ims tools/train_and_test.sh ppo_real1_d 150e6 > runs/ppo_real1_d.log 2>&1 & )
set -u
cd "$(dirname "$0")/.."
NAME=$1
STEPS=${2:-0}
shift 2 2>/dev/null || shift $#
PASS=${PASS:-}            # more pass_test.py arguments, for example PASS="--play 4.5" (looseness at each wheel, deg)
PY="uv run --no-project --python 3.12 --with-requirements requirements.txt python"
echo "== $(date '+%F %T') start $NAME"
if [ -z "${SKIP_TRAIN:-}" ]; then
  $PY train.py --name "$NAME" --robot "${ROBOT:-real2}" --steps "$STEPS" "$@" || echo "== training stopped early"
fi
echo "== $(date '+%F %T') pass tests"
OUT=pass_results/$NAME
mkdir -p "$OUT"
TOTAL=$(python3 -c "import json;print(json.load(open('runs/$NAME/config.json'))['steps'])")
for z in runs/$NAME/checkpoints/ppo_*_steps.zip; do
  n=$(basename "$z" | sed 's/ppo_\([0-9]*\)_steps.zip/\1/')
  [ "$n" -lt $((TOTAL / 3)) ] && continue
  [ -f "$OUT/ckpt_$n.json" ] && continue
  $PY export_policy.py "$z" > /dev/null && \
    $PY pass_test.py "${z%.zip}.npz" --firmware $PASS --out "$OUT/ckpt_$n.json" | grep VERDICT
done
if [ -f runs/$NAME/policy.npz ] && [ ! -f "$OUT/final.json" ]; then
  $PY pass_test.py runs/$NAME/policy.npz --firmware $PASS --out "$OUT/final.json" | grep VERDICT
fi
python3 - "$NAME" <<'EOF'
import json, glob, os, sys, shutil
name = sys.argv[1]; rows = []
for f in glob.glob('pass_results/%s/*.json' % name):
    v = json.load(open(f))['verdict']; tag = os.path.basename(f)[:-5]
    if 'score' not in v: continue                       # (results from before driving was scored)
    rows.append((v['falls'] + v['skid_touches'], v['score'], tag, v))
rows.sort(key=lambda r: (r[0], r[1]))
lines = ['%-20s falls+skid %4d  score %.2f  shake: stand %3.0f, drive %3.0f, turn %3.0f, recorded %3.0f  %s' % (
         t, f, s, v['ai_stand_shake_median'], *[v['moving'][k]['shake'] for k in ('drive 0.20', 'turn 1.0', "recorded driving")],
         'PASS' if v.get('pass') else '') for f, s, t, v in rows]
best = rows[0][2] if rows else None
if best:
    src = 'runs/%s/policy.npz' % name if best == 'final' else 'runs/%s/checkpoints/ppo_%s_steps.npz' % (name, best[5:])
    shutil.copy(src, 'runs/%s/best_policy.npz' % name)
    lines.append('best: %s -> runs/%s/best_policy.npz' % (best, name))
open('pass_results/%s/summary.txt' % name, 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
EOF
echo "== $(date '+%F %T') done"
