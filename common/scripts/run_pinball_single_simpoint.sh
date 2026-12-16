#!/bin/bash
source utilities.sh

# Exec-driven simulation of one simpoint by replaying its SDE pinball (recorded by
# the pinball_extraction trace flow) with scarab inside the PIN tool. The workload
# binary itself never runs: the pinball is the program, the same on every host.

WORKLOAD_HOME="$1"
SCENARIO="$2"
SCARABPARAMS="$3"
SEGSIZE="$4"
SCARABARCH="$5"
WARMUP="$6"
SCARABHOME="$7"
segID="$8"
SCARAB_BIN="$9"

# Segments recorded ahead of the target one: warmup_segs in pinball_extraction()
WARMUP_SEGS=5

OUTDIR=$SCENARIO/$WORKLOAD_HOME/$segID
mkdir -p "$OUTDIR"
PARAMS_FILE="$SCARABHOME/src/PARAMS.$SCARABARCH"
LAUNCHER_DIR="$SCARABHOME/bin"
if [[ "$SCARAB_BIN" =~ ^scarab_([0-9a-fA-F]+) ]]; then  # the binary's own PARAMS and launcher
  HASH="${BASH_REMATCH[1]}"
  [ -f "$PARAMS_FILE.$HASH" ] && PARAMS_FILE="$PARAMS_FILE.$HASH"
  [ -d "$SCARABHOME/bin.$HASH" ] && LAUNCHER_DIR="$SCARABHOME/bin.$HASH"
fi
cp "$PARAMS_FILE" "$OUTDIR/PARAMS.in"

PIN_EXEC="$SCARABHOME/src/pin/pin_exec/obj-intel64/pin_exec_in_pin_pinplay_${SCARAB_BIN}.so"
PINBALL="$trace_home/$WORKLOAD_HOME/traces/pinballs/$segID/test"
if [ ! -f "$PIN_EXEC" ]; then
  echo "ERROR: $PIN_EXEC not found (the in_pin tool linked with PinPlay)."
  exit 1
fi
if [ ! -f "$PINBALL.address" ]; then
  echo "ERROR: no pinball for segment $segID at $PINBALL.*; record it with trace_type pinball_extraction."
  exit 1
fi
ln -sfn "$PIN_EXEC" "$OUTDIR/pin_exec.so"
cd "$OUTDIR"

# The recording caps the warmup; segments near program start have less ahead of them.
availWarmup=$(( (segID < WARMUP_SEGS ? segID : WARMUP_SEGS) * SEGSIZE ))
if [ "$WARMUP" -gt "$availWarmup" ]; then
  echo "WARN: warmup $WARMUP exceeds the $availWarmup instructions recorded ahead of segment $segID; using $availWarmup"
  WARMUP=$availWarmup
fi
instLimit=$(( WARMUP + SEGSIZE ))

# A region that holds the program's exit (last simpoint) ends before inst_limit.
# Scarab counts a rep once, SDE every iteration, so subtract the rep iterations;
# PinPlay cannot replay the final ~10K instructions before exit and Pin runs ahead
# of Scarab's retire, so stop 1M short. memtrace ends at trace end the same way.
inscount=$(awk '/^inscount:/ {print $2; exit}' "$PINBALL.0.result")
repcount=$(awk '/^internal_repcount:/ {print $2; exit}' "$PINBALL.0.result")
recorded=$(( inscount - ${repcount:-0} - 1000000 ))
if [ "$recorded" -lt "$instLimit" ]; then
  newWarmup=$(( recorded * WARMUP / instLimit ))
  echo "WARN: the pinball holds only $recorded Scarab instructions (inscount=$inscount repcount=${repcount:-0});"
  echo "      capping inst_limit $instLimit -> $recorded, warmup $WARMUP -> $newWarmup"
  instLimit=$recorded
  WARMUP=$newWarmup
fi

CPUID_ARG=""
[ -f "$PINBALL.cpuid.def" ] && CPUID_ARG="-cpuid_in $PINBALL.cpuid.def"

# No -replay:addr_trans: -reserve_memory (unlocked by -xyzzy) keeps the recorded
# addresses free, so pages are restored in place, as pin_exec's fs: rewrite needs.
scarabCmd="python3 $LAUNCHER_DIR/scarab_launch.py \
  --pin=\"$PIN_ROOT/pin -xyzzy -reserve_memory $PINBALL.address\" \
  --program=\"$(dirname "$PIN_ROOT")/intel64/nullapp\" \
  --scarab=\"$SCARABHOME/src/$SCARAB_BIN\" \
  --frontend_pin_tool=\"$OUTDIR/pin_exec.so\" \
  --simdir=\"$OUTDIR\" \
  --pintool_args=\"-replay -replay:basename $PINBALL $CPUID_ARG -pinplay:msgfile $OUTDIR/pinplay -xsave 0 -replay:forced_exit 0 -replay:injection 0 -emit-illegal-insts 0\" \
  --scarab_args=\"--use_fetched_count 1 --uop_cache_insert_only_onpath 1 --inst_limit $instLimit --full_warmup $WARMUP $SCARABPARAMS\" \
  --scarab_stdout=\"$OUTDIR/scarab.out\" \
  --scarab_stderr=\"$OUTDIR/scarab.err\" \
  --pin_stdout=\"$OUTDIR/pin.out\" \
  --pin_stderr=\"$OUTDIR/pin.err\" \
  --scarab_in_pin"

printf '%q ' "${scarabCmd[@]}" > "$SCENARIO/$WORKLOAD_HOME/launch_cmd.txt"

# Counts the whole launcher subtree: python, PIN and Scarab itself.
PERF_PREFIX=$(perf_stat_prefix "$OUTDIR/perf_stat.txt") || exit 1
eval $PERF_PREFIX $scarabCmd &
wait $!
rc=$?
perf_record_report "$OUTDIR"
exit $rc
