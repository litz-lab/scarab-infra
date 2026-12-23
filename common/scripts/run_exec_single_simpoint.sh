#!/bin/bash
source utilities.sh

#set -x #echo on

#echo "Running on $(hostname)"

WORKLOAD_HOME="$1"
SCENARIO="$2"
SCARABPARAMS="$3"
SEGSIZE="$4"
SCARABARCH="$5"
WARMUP="$6"
SCARABHOME="$7"
SEGMENT_ID="$8"
ENVVAR="$9"
BINCMD="${10}"
CLIENT_BINCMD="${11}"
SCARAB_BIN="${12}"

for token in $ENVVAR;
do
  export $token
done

SIMHOME=$SCENARIO/$WORKLOAD_HOME
mkdir -p $SIMHOME
OUTDIR=$SIMHOME

segID=$SEGMENT_ID
#echo "SEGMENT ID: $segID"
mkdir -p $OUTDIR/$segID
PARAMS_FILE="$SCARABHOME/src/PARAMS.$SCARABARCH"
if [[ "$SCARAB_BIN" =~ ^scarab_([0-9a-fA-F]+) ]]; then
  HASH="${BASH_REMATCH[1]}"
  PARAMS_BY_HASH="$SCARABHOME/src/PARAMS.$SCARABARCH.$HASH"
  if [ -f "$PARAMS_BY_HASH" ]; then
    PARAMS_FILE="$PARAMS_BY_HASH"
  fi
fi
cp "$PARAMS_FILE" "$OUTDIR/$segID/PARAMS.in"
LAUNCHER_DIR="$SCARABHOME/bin"
[ -n "$HASH" ] && [ -d "$SCARABHOME/bin.$HASH" ] && LAUNCHER_DIR="$SCARABHOME/bin.$HASH"  # the binary's own launcher

PIN_EXEC="$SCARABHOME/src/pin/pin_exec/obj-intel64/pin_exec_${SCARAB_BIN}.so"
IN_PIN_ARG=""
if [ "${SCARAB_IN_PIN:-0}" = "1" ]; then  # the default (config "scarab_in_pin"): scarab runs inside the PIN tool
  PIN_EXEC="$SCARABHOME/src/pin/pin_exec/obj-intel64/pin_exec_in_pin_${SCARAB_BIN}.so"
  IN_PIN_ARG="--scarab_in_pin"
  if [ ! -f "$PIN_EXEC" ]; then
    echo "ERROR: $PIN_EXEC not found. A scarab without the in_pin target needs \"scarab_in_pin\": false."
    exit 1
  fi
fi
ln -sfn "$PIN_EXEC" "$OUTDIR/$segID/pin_exec.so"

cd $OUTDIR/$segID

# Run each simpoint in a PRIVATE, node-local run dir so the benchmark never
# writes into the shared app tree, which is bind-mounted read-only from NFS
# (writes there fail, and concurrent simpoints/users would otherwise clobber
# each other's output files). SPEC binary_cmd embeds ABSOLUTE paths for the
# binary, its inputs AND its outputs (e.g. gcc_r's `-o .../foo.s`), so
# redirecting cwd alone is not enough: we make a private copy of the reference
# run dir and rewrite the command's reference-dir prefix to it, so every output
# lands locally. A real copy (not symlinks) is required because the shared tree
# is often polluted with prior-run output files: a symlink to such a file is a
# link to a read-only NFS target, and overwriting it fails. The copy is
# removed on exit. Overlayfs/bind copy-on-
# write would avoid the copy but needs root; the benchmark runs unprivileged.

# workloads_db stores paths with a literal $tmpdir; expand it (as the eval
# below and the container env would) before we can match/rewrite the prefix.
[ -n "$tmpdir" ] && BINCMD="${BINCMD//\$tmpdir/$tmpdir}"
REFDIR=$(dirname ${BINCMD%% *})
# fixed-length PID: this path's length shifts the app's initial stack
RUNDIR="${SCARAB_RUN_LOCAL_TMP:-/tmp}/scarab_run_${SCARAB_BIN}_$(printf %08d $$)_${segID}"
rm -rf "$RUNDIR"
mkdir -p "$RUNDIR"
# Real local copy (dereferencing any source symlinks): every file becomes a
# writable local file owned by us, so the benchmark can create/overwrite its
# outputs. Preserve timestamps but not ownership (we may not be the owner).
# Files over 64 MB (x264's 1.7 GB input) are copied with direct I/O: Slurm counts the page cache of a plain
# copy as job memory. Not symlinks: apps size their reads by the file system's block size, so NFS changes the run.
(cd "$REFDIR" && find -L . -type d -print0) | (cd "$RUNDIR" && xargs -0 mkdir -p)
(cd "$REFDIR" && find -L . -type f ! -size +64M -exec cp -L --preserve=timestamps --parents -t "$RUNDIR" {} +)
(cd "$REFDIR" && find -L . -type f -size +64M \
  -exec dd if={} of="$RUNDIR/{}" bs=4M iflag=nocache oflag=direct status=none \; \
  -exec cp -L --attributes-only --preserve=mode,timestamps {} "$RUNDIR/{}" \;)
chmod -R u+rwX "$RUNDIR"
# Point the command's binary/inputs/outputs at the private RUNDIR.
BINCMD="${BINCMD//$REFDIR/$RUNDIR}"
# Unlink the simdir below before dropping $RUNDIR.
# `-type l` tests the link itself and `-lname` globs the link's stored target.
# Matching by target keeps an unrelated symlink in the simdir safe.
trap 'find "$OUTDIR/$segID" -maxdepth 1 -type l -lname "$RUNDIR/*" -delete; rm -rf "$RUNDIR"' EXIT

# The program runs under Pin with CWD=simdir ($OUTDIR/$segID), NOT $RUNDIR, as scarab_launch.py
# passes run_dir=--simdir. For workloads that open inputs by a hard-coded relative path, symlink
# the private run dir's entries into the simdir so those reads resolve without a second copy of
# the data. Gated by the workload's env variable, set via env_vars.
if [ "${SCARAB_COPY_LOCAL_RUNDIR:-0}" = "1" ]; then
  link_local_rundir "$RUNDIR" "$OUTDIR/$segID"
fi

cd "$RUNDIR"
# the app inherits the environment; these vary by experiment name / in-PIN and shift its stack
unset OLDPWD SCARAB_IN_PIN

# Warmup means the same in every mode: WARMUP instructions simulated, stats
# discarded, immediately before the fixed measured segment. A segment near program
# start has fewer instructions in front of it, so WARMUP is clipped there.
roiStart=$(( $segID * $SEGSIZE + 1 ))
roiEnd=$(( $segID * $SEGSIZE + $SEGSIZE ))

if [ "$roiStart" -gt "$WARMUP" ]; then
  roiStart=$(( $roiStart - $WARMUP ))
else
  echo "WARN: warmup $WARMUP requested, but the program runs $(( roiStart - 1 )) instructions before the measured region; using $(( roiStart - 1 ))."
  WARMUP=$(( $roiStart - 1 ))
  roiStart=1
fi

instLimit=$(( $roiEnd - $roiStart + 1 ))

scarabCmd="python3 $LAUNCHER_DIR/scarab_launch.py --program=\"$BINCMD\" \
  --scarab=\"$SCARABHOME/src/$SCARAB_BIN\" \
  --frontend_pin_tool=\"$OUTDIR/$segID/pin_exec.so\" \
  --simdir=\"$SIMHOME/$SCENARIONUM/$segID\" \
  --pintool_args=\"-hyper_fast_forward_count $roiStart\" \
  --scarab_args=\"--use_fetched_count 1 --uop_cache_insert_only_onpath 1 --inst_limit $instLimit --full_warmup $WARMUP $SCARABPARAMS\" \
  --scarab_stdout=\"$SIMHOME/$SCENARIONUM/$segID/scarab.out\" \
  --scarab_stderr=\"$SIMHOME/$SCENARIONUM/$segID/scarab.err\" \
  --pin_stdout=\"$SIMHOME/$SCENARIONUM/$segID/pin.out\" \
  --pin_stderr=\"$SIMHOME/$SCENARIONUM/$segID/pin.err\" \
  $IN_PIN_ARG"

printf '%q ' "${scarabCmd[@]}" > $SIMHOME/launch_cmd.txt

# Counts the whole launcher subtree: python, PIN and the benchmark as well as
# Scarab itself.
PERF_PREFIX=$(perf_stat_prefix "$OUTDIR/$segID/perf_stat.txt") || exit 1
eval $PERF_PREFIX $scarabCmd &
wait $!
rc=$?
perf_record_report "$OUTDIR/$segID"
exit $rc
