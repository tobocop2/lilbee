#!/bin/bash
# l-des-2080c: run docs/acceptance/2080b/accept_chat_window.py as committed on design/2080b at the
# merge-base and at the PR head, with the rule's arms at the head, the script of 565322bb at the head
# as the control for its 8 reds, and the proposed tests of the fix round at the head.
# No gate step, no product change. Usage: job-2080c.sh (no arguments).
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONUNBUFFERED=1
J=/home/jobs/l-des-2080c
M=L-DES-2080C-DONE
BASE=6526f95544f3242748406e17a651192aafcc4e7d
HEAD=26c50f83ba749465b60924944fe723d680be55ef
OLD_DESIGN=565322bb0621c505f0e40b9ee2a79c2bc1f84dd2
A=docs/acceptance/2080b
export UV_PYTHON_INSTALL_DIR=$J/python
export UV_PYTHON_PREFERENCE=only-managed
export TMPDIR=$J/tmp
export TIKTOKEN_CACHE_DIR=$J/tiktoken
mkdir -p $J/out $J/tmp $J/tiktoken
df -h /home | tail -1
echo "LOAD $(cut -d' ' -f1-3 /proc/loadavg)"
if [ ! -d $J/base/.git ]; then
  timeout 900 git clone -q https://github.com/tobocop2/lilbee.git $J/base < /dev/null || { echo "$M rc=11"; exit 11; }
fi
cd $J/base || { echo "$M rc=12"; exit 12; }
timeout 300 git fetch -q origin $BASE $HEAD design/2080b < /dev/null || { echo "$M rc=16"; exit 16; }
DESIGN=$(git ls-remote origin refs/heads/design/2080b < /dev/null | cut -f1)
[ -n "$DESIGN" ] || { echo "$M rc=19"; exit 19; }
git checkout -q -f $BASE
[ "$(git rev-parse HEAD)" = "$BASE" ] || { echo "$M rc=13"; exit 13; }
tree() {  # tree <dir> <sha>: a detached worktree of the clone at <sha>
  if [ ! -d $J/$1 ]; then
    git -C $J/base worktree add -q --detach $J/$1 $2 < /dev/null || return 1
  fi
  git -C $J/$1 checkout -q -f $2 && [ "$(git -C $J/$1 rev-parse HEAD)" = "$2" ]
}
tree head $HEAD || { echo "$M rc=14"; exit 14; }
tree headtests $HEAD || { echo "$M rc=15"; exit 15; }
tree design $DESIGN || { echo "$M rc=17"; exit 17; }
echo "TREES base=$(git -C $J/base rev-parse HEAD) head=$(git -C $J/head rev-parse HEAD) design=$(git -C $J/design rev-parse HEAD)"
echo "SCRIPT-BLOB $(git -C $J/design rev-parse HEAD:$A/accept_chat_window.py)"
echo "PYPROJECT-SAME $(git -C $J/base diff --quiet $BASE $HEAD -- pyproject.toml uv.lock && echo yes || echo no)"
if [ ! -x $J/base/.venv/bin/python ]; then
  timeout 600 uv python install 3.12 < /dev/null > $J/out/py.log 2>&1
  PY=$(ls -d $J/python/cpython-3.12*/bin/python3.12 | head -1)
  timeout 1800 uv sync -q --locked --all-extras --python $PY < /dev/null > $J/out/sync.log 2>&1
  echo "STEP_RESULT name=sync rc=$?"
fi
V=$J/base/.venv/bin/python
echo "VENV $(readlink -f $V)"
case "$(readlink -f $V)" in $J/*) ;; *) echo "$M rc=18"; exit 18 ;; esac
export UV_NO_SYNC=1
export ACC_PINS=$J/out/pins.json
D=$J/design/$A
git -C $J/design show $OLD_DESIGN:$A/accept_chat_window.py > $J/out/accept_old.py
git -C $J/design show $OLD_DESIGN:$A/pins-chat-window.json > $J/out/pins-old.json
$V -m py_compile $D/accept_chat_window.py $D/pinscmp.py $D/proposed/test_2080c_chat_screen_prune.py \
  $D/proposed/test_2080c_window_dense_latin.py > $J/out/compile.log 2>&1 || { tail -5 $J/out/compile.log; echo "$M rc=21"; exit 21; }
echo "COMPILED $J/out/compile.log"
run() {  # run <tree> <label> <script> [args...]
  local tree=$1 label=$2 script=$3
  shift 3
  ( cd $J/$tree && PYTHONPATH=$J/$tree/src timeout 2400 $V $script "$@" < /dev/null > $J/out/$label.log 2>&1 )
  echo "STEP_RESULT name=$label rc=$?"
}
run base record $D/accept_chat_window.py --record
grep -E '^(LILBEE|CLASSES|SUMMARY|PINS)' $J/out/record.log | cut -c1-300
$V $D/pinscmp.py $J/out/pins-old.json $J/out/pins.json
echo "STEP_RESULT name=pinscmp rc=$?"
run base base $D/accept_chat_window.py &
run head head $D/accept_chat_window.py &
( export ACC_PINS=$J/out/pins-old.json; run head head-old $J/out/accept_old.py ) &
run base base-arm-ref $D/accept_chat_window.py --arm ref &
for arm in ref count-first refuse-by-bound bound-evicts no-count-chars latin-grows; do
  run head head-arm-$arm $D/accept_chat_window.py --arm $arm &
done
wait
for f in base head head-old; do
  echo "== $f rows=$(grep -c '^ROW ' $J/out/$f.log)"
  grep -E '^(LILBEE|SUMMARY|RED-)' $J/out/$f.log | cut -c1-1400
done
echo "== head rows of the new groups"
grep -E '^ROW (S-tui-(llama|mlx)-kitchen|S-share-llama-kitchen|H-plain-(llama|mlx)-kitchen-(hex|code)|C-due-kitchen)' $J/out/head.log | cut -c1-260
echo "== base rows of the new groups"
grep -E '^ROW (S-tui-(llama|mlx)-kitchen|H-plain-(llama|mlx)-kitchen-(hex|code)|C-due-kitchen)' $J/out/base.log | cut -c1-260
for f in $J/out/*-arm-*.log; do
  echo "== $(basename $f)"
  grep -E '^(LILBEE|SUMMARY|ARM-VERDICT)' $f | cut -c1-500
done
cp $D/proposed/test_2080c_chat_screen_prune.py $D/proposed/test_2080c_window_dense_latin.py $J/headtests/tests/
cd $J/headtests || { echo "$M rc=31"; exit 31; }
echo "PYTEST-LILBEE $(PYTHONPATH=$J/headtests/src $V -c 'import lilbee; print(lilbee.__file__)' < /dev/null)"
PYTHONPATH=$J/headtests/src timeout 900 $V -m pytest tests/test_2080c_chat_screen_prune.py tests/test_2080c_window_dense_latin.py \
  -p no:cacheprovider -q -rfE -o addopts="" < /dev/null > $J/out/proposed.log 2>&1
echo "STEP_RESULT name=proposed-tests-at-head rc=$? (red is the expected result)"
grep -E '^(FAILED|ERROR) |^E +(assert|TypeError|AssertionError)| (passed|failed|error)' $J/out/proposed.log | cut -c1-240 | sort | uniq -c | head -60
PYTHONPATH=$J/headtests/src timeout 900 $V -m pytest "tests/test_chat_embedder_adopt.py::TestStreamResponseDispatch" tests/test_compaction.py \
  -p no:cacheprovider -q -o addopts="" < /dev/null > $J/out/control.log 2>&1
echo "STEP_RESULT name=control-existing-tests-at-head rc=$?"
grep -E ' (passed|failed|error)' $J/out/control.log | cut -c1-200
echo "HEADTESTS-STATUS $(git -C $J/headtests status --porcelain | tr '\n' ' ')"
echo "TREE-KEEP $J: l-des-2080c result files are fetched after the marker; the fix lane reuses base and its venv"
echo "GATE-SKIP lint: design lane, no product code changed"
echo "GATE-SKIP license-check: design lane, no product code changed"
echo "GATE-SKIP format-check: design lane, no product code changed"
echo "GATE-SKIP typecheck: design lane, no product code changed"
echo "GATE-SKIP test: design lane, no product code changed"
echo "GATE-SKIP test-presets: design lane, no product code changed"
echo "GATE-SKIP test-shell: design lane, no product code changed"
echo "$M rc=0 gate=partial:7"
