#!/bin/bash
source utilities.sh

#set -x #echo on

#echo "Running on $(hostname)"

WORKLOAD_HOME="$1"
SCENARIO="$2"
SCARABPARAMS="$3"
SCARABARCH="$4"
WARMUP="$5"
SCARABHOME="$6"
SCARAB_BIN="$7"
SEGSIZE="$8"
TRACE_WARMUP="$9"
SEGMENT_ID=0

PARAMS_FILE="$SCARABHOME/src/PARAMS.$SCARABARCH"
if [[ "$SCARAB_BIN" =~ ^scarab_([0-9a-fA-F]+) ]]; then
  HASH="${BASH_REMATCH[1]}"
  PARAMS_BY_HASH="$SCARABHOME/src/PARAMS.$SCARABARCH.$HASH"
  if [ -f "$PARAMS_BY_HASH" ]; then
    PARAMS_FILE="$PARAMS_BY_HASH"
  fi
fi

if [ "$SEGMENT_ID" != "0" ]; then
  echo -e "PT trace simulation does not support simpoints currently. cluster id should always be 0."
  exit
fi

SIMHOME=$SCENARIO/$WORKLOAD_HOME
mkdir -p $SIMHOME
traceMap="trace.gz"

cd $SIMHOME
OUTDIR=$SIMHOME

segID=$SEGMENT_ID
#echo "SEGMENT ID: $segID"
mkdir -p $OUTDIR/$segID
cp "$PARAMS_FILE" "$OUTDIR/$segID/PARAMS.in"
cd $OUTDIR/$segID

# Warmup means the same in every mode: WARMUP instructions simulated, stats
# discarded, immediately before a fixed measured region. For a pt trace the region
# is the SEGSIZE instructions after its first TRACE_WARMUP. A larger WARMUP is
# clipped to TRACE_WARMUP; a smaller one skips the first TRACE_WARMUP - WARMUP.
WARMUP_EFF=$(( WARMUP < TRACE_WARMUP ? WARMUP : TRACE_WARMUP ))
if [ "$WARMUP_EFF" -lt "$WARMUP" ]; then
  echo "WARN: warmup $WARMUP requested, but the trace holds $TRACE_WARMUP instructions before the measured region; using $WARMUP_EFF."
fi
WARMUP=$WARMUP_EFF
SKIP=$(( TRACE_WARMUP - WARMUP ))
FF_ARGS=""
[ "$SKIP" -gt 0 ] && FF_ARGS="--fast_forward=1 --fast_forward_trace_ins=$SKIP"

scarabCmd="$SCARABHOME/src/$SCARAB_BIN $FF_ARGS --full_warmup $WARMUP --inst_limit $(( WARMUP + SEGSIZE )) --frontend pt --cbp_trace_r0=$trace_home/$WORKLOAD_HOME/traces/pt/${traceMap} $SCARABPARAMS > scarab.out 2> scarab.err"

#echo "simulating clusterID ${clusterID}, segment $segID..."
#echo "command: ${scarabCmd}"
PERF_PREFIX=$(perf_stat_prefix "$OUTDIR/$segID/perf_stat.txt") || exit 1
eval $PERF_PREFIX $scarabCmd &
wait $!
rc=$?
perf_record_report "$OUTDIR/$segID"
exit $rc
