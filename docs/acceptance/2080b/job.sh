#!/bin/bash
# l-des-2080b: run acceptance/2080/accept_chat_window.py at the base 5c5b8d08 and the PR head 2f371237,
# plus the rule's reference arm and one broken arm per rule on each tree. No gate step, no product change.
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
export PYTHONUNBUFFERED=1
J=/home/jobs/l-des-2080b
M=L-DES-2080B-DONE
BASE=5c5b8d0888835a7b98e34ddc253235e818218dc2
HEAD=2f3712376a6d8b140cc1549feead55b6ceddd684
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
timeout 300 git fetch -q origin $BASE $HEAD < /dev/null
git checkout -q -f $BASE
[ "$(git rev-parse HEAD)" = "$BASE" ] || { echo "$M rc=13"; exit 13; }
if [ ! -d $J/head ]; then
  git worktree add -q --detach $J/head $HEAD < /dev/null || { echo "$M rc=14"; exit 14; }
fi
( cd $J/head && git checkout -q -f $HEAD )
[ "$(cd $J/head && git rev-parse HEAD)" = "$HEAD" ] || { echo "$M rc=15"; exit 15; }
echo "TREES base=$(git -C $J/base rev-parse HEAD) head=$(git -C $J/head rev-parse HEAD)"
echo "PYPROJECT-SAME $(git -C $J/base diff --quiet $BASE $HEAD -- pyproject.toml uv.lock && echo yes || echo no)"
if [ ! -x $J/base/.venv/bin/python ]; then
  timeout 600 uv python install 3.12 < /dev/null > $J/out/py.log 2>&1
  PY=$(ls -d $J/python/cpython-3.12*/bin/python3.12 | head -1)
  timeout 1800 uv sync -q --locked --all-extras --python $PY < /dev/null > $J/out/sync.log 2>&1
  echo "STEP_RESULT name=sync rc=$?"
fi
V=$J/base/.venv/bin/python
echo "VENV $(readlink -f $V)"
export UV_NO_SYNC=1
export ACC_PINS=$J/out/pins.json
cp $J/accept_chat_window.py $J/out/accept_chat_window.py
$V -m py_compile $J/out/accept_chat_window.py > $J/out/compile.log 2>&1 || { tail -5 $J/out/compile.log; echo "$M rc=21"; exit 21; }
echo "COMPILED $J/out/compile.log"
run() {  # run <tree> <label> [args...]
  local tree=$1 label=$2
  shift 2
  ( cd $J/$tree && PYTHONPATH=$J/$tree/src timeout 1500 $V $J/out/accept_chat_window.py "$@" < /dev/null > $J/out/$label.log 2>&1 )
  echo "STEP_RESULT name=$label rc=$?"
}
run base record --record
grep -E '^(LILBEE|CLASSES|SUMMARY|PINS)' $J/out/record.log | cut -c1-300
for tree in base head; do
  run $tree $tree &
  for arm in ref count-first refuse-by-bound bound-evicts no-count-chars latin-grows; do
    run $tree $tree-arm-$arm --arm $arm &
  done
done
wait
for f in base head; do
  grep -E '^(LILBEE|SUMMARY|RED-)' $J/out/$f.log | cut -c1-1200
done
for f in $J/out/*-arm-*.log; do
  echo "== $(basename $f)"
  grep -E '^(LILBEE|SUMMARY|ARM-VERDICT)' $f | cut -c1-400
done
echo "TREE-KEEP $J/base: l-des-2080b reruns until the lane report is read"
echo "GATE-SKIP lint: design lane, no product code changed"
echo "GATE-SKIP license-check: design lane, no product code changed"
echo "GATE-SKIP format-check: design lane, no product code changed"
echo "GATE-SKIP typecheck: design lane, no product code changed"
echo "GATE-SKIP test: design lane, no product code changed"
echo "GATE-SKIP test-shell: design lane, no product code changed"
echo "$M rc=0 gate=partial:6"
