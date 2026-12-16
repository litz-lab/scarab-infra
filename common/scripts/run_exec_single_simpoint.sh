#!/bin/bash
source utilities.sh

#set -x #echo on

# exec-driven simulation of one simpoint by replaying its SDE pinball (recorded
# by the pinball_extraction trace flow) through pin_exec. The workload binary
# itself never runs: the pinball is the program, which makes the run identical
# on every host. The argument list is unchanged so the runners need no change;
# BINCMD and CLIENT_BINCMD are simply unused.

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

# Segments the recording holds ahead of the target one: warmup_segs in
# pinball_extraction(), the same 5 as warmup_chunks in the DynamoRIO flow.
warmup_chunks=5

for token in $ENVVAR;
do
  export $token
done

SIMHOME=$SCENARIO/$WORKLOAD_HOME
mkdir -p $SIMHOME
OUTDIR=$SIMHOME

segID=$SEGMENT_ID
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
if [ "${SCARAB_IN_PIN:-0}" = "1" ]; then  # config "scarab_in_pin": scarab runs inside the PIN tool
  PIN_EXEC="$SCARABHOME/src/pin/pin_exec/obj-intel64/pin_exec_in_pin_${SCARAB_BIN}.so"
  IN_PIN_ARG="--scarab_in_pin"
fi
if [ ! -f "$PIN_EXEC" ]; then
  echo "ERROR: $PIN_EXEC not found (scarab_in_pin needs scarab's 'make in_pin', cached as pin_exec_in_pin_*)."
  exit 1
fi
# A tool built without SCARAB_ENABLE_PINPLAY=1 has no sde_init and rejects the
# replay knobs; catch a stale cached one here rather than deep in pin.err.
if ! grep -q sde_init "$PIN_EXEC"; then
  echo "ERROR: $PIN_EXEC was built without SCARAB_ENABLE_PINPLAY=1 and cannot replay a pinball."
  echo "Remove the cached pin_exec_* and scarab_* for this binary under scarab_builds/ and rebuild."
  exit 1
fi
ln -sfn "$PIN_EXEC" "$OUTDIR/$segID/pin_exec.so"

PINBALL="$trace_home/$WORKLOAD_HOME/traces/pinballs/$segID/test"
if [ ! -f "$PINBALL.address" ]; then
  echo "ERROR: no pinball for segment $segID at $PINBALL.*"
  echo "Record it with a trace descriptor of trace_type=pinball_extraction."
  exit 1
fi

cd $OUTDIR/$segID
unset OLDPWD SCARAB_IN_PIN

# The replay starts at segment (segID - warmup_chunks), so the recording -- not
# the descriptor -- caps the warmup. Early segments hold less.
availWarmup=$(( warmup_chunks * SEGSIZE ))
[ "$segID" -lt "$warmup_chunks" ] && availWarmup=$(( segID * SEGSIZE ))
if [ "$WARMUP" -gt "$availWarmup" ]; then
  echo "WARN: warmup $WARMUP exceeds the $availWarmup recorded ahead of segment $segID; using $availWarmup"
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
  echo "WARN: pinball holds only $recorded Scarab instructions (inscount=$inscount repcount=${repcount:-0});"
  echo "      capping inst_limit $instLimit -> $recorded, warmup $WARMUP -> $newWarmup"
  instLimit=$recorded
  WARMUP=$newWarmup
fi

# No -replay:addr_trans: pages are restored at their recorded addresses by
# pin -reserve_memory <pinball>.address, which the fs:-operand rewrite in
# pin_exec.cpp relies on (PinPlay restores the segment base into Pin's CONTEXT
# only, not into the hardware). -xyzzy unlocks -reserve_memory.
CPUID_ARG=""
[ -f "$PINBALL.cpuid.def" ] && CPUID_ARG="-cpuid_in $PINBALL.cpuid.def"

scarabCmd="python3 $LAUNCHER_DIR/scarab_launch.py \
  --pin \"$PIN_ROOT/pin -xyzzy -reserve_memory $PINBALL.address\" \
  --program \"$(dirname $PIN_ROOT)/intel64/nullapp\" \
  --frontend_pin_tool \"$OUTDIR/$segID/pin_exec.so\" \
  --pintool_args \"-replay -replay:basename $PINBALL $CPUID_ARG -pinplay:msgfile $OUTDIR/$segID/pinplay -xsave 0 -replay:forced_exit 0 -replay:injection 0 -emit-illegal-insts 0\" \
  --scarab \"$SCARABHOME/src/$SCARAB_BIN\" \
  --scarab_args \"--use_fetched_count 1 --uop_cache_insert_only_onpath 1 --inst_limit $instLimit --full_warmup $WARMUP $SCARABPARAMS\" \
  --simdir \"$OUTDIR/$segID\" \
  --scarab_stdout \"$OUTDIR/$segID/scarab.out\" \
  --scarab_stderr \"$OUTDIR/$segID/scarab.err\" \
  --pin_stdout \"$OUTDIR/$segID/pin.out\" \
  --pin_stderr \"$OUTDIR/$segID/pin.err\" \
  $IN_PIN_ARG"

printf '%q ' "${scarabCmd[@]}" > $SIMHOME/launch_cmd.txt

# Counts the whole launcher subtree: python, PIN and Scarab itself.
PERF_PREFIX=$(perf_stat_prefix "$OUTDIR/$segID/perf_stat.txt") || exit 1
eval $PERF_PREFIX $scarabCmd &
wait $!
rc=$?
perf_record_report "$OUTDIR/$segID"
exit $rc
