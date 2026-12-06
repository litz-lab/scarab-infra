#!/bin/bash
source utilities.sh

#set -x #echo on

#echo "Running on $(hostname)"

# TODO: for other apps?
WORKLOAD_HOME="$1"
SCENARIO="$2"
SCARABPARAMS="$3"
# this is fixed/settled for NON trace post-processing flow.
# for trace post-processing flow, SEGSIZE is read from file
SEGSIZE="$4"
SCARABARCH="$5"
WARMUP="$6"
TRACE_WARMUP="$7"
TRACE_TYPE="$8"
SCARABHOME="$9"
SEGMENT_ID="${10}"
TRACEFILE="${11}"
SCARAB_BIN="${12}"

PARAMS_FILE="$SCARABHOME/src/PARAMS.$SCARABARCH"
if [[ "$SCARAB_BIN" =~ ^scarab_([0-9a-fA-F]+) ]]; then
  HASH="${BASH_REMATCH[1]}"
  PARAMS_BY_HASH="$SCARABHOME/src/PARAMS.$SCARABARCH.$HASH"
  if [ -f "$PARAMS_BY_HASH" ]; then
    PARAMS_FILE="$PARAMS_BY_HASH"
  fi
fi

SIMHOME=$SCENARIO/$WORKLOAD_HOME
mkdir -p $SIMHOME
OUTDIR=$SIMHOME

segID=$SEGMENT_ID
#echo "SEGMENT ID: $segID"
mkdir -p $OUTDIR/$segID
cp "$PARAMS_FILE" "$OUTDIR/$segID/PARAMS.in"
cd $OUTDIR/$segID

# SEGMENT_ID = -1 represents whole trace simulation
# SEGMENT_ID >= 0 represents segmented trace (simpoint) simulation
if [ "$SEGMENT_ID" == "-1" ]; then
  traceMap=$(ls $trace_home/$WORKLOAD_HOME/traces/whole/)
  scarabCmd="$SCARABHOME/src/$SCARAB_BIN \
  --frontend memtrace \
  --cbp_trace_r0=$trace_home/$WORKLOAD_HOME/traces/whole/${traceMap} \
  $SCARABPARAMS > scarab.out 2> scarab.err"
else
  TRACEFILE=$trace_home/$WORKLOAD_HOME/traces/simp/$segID.zip

  # Warmup means the same in every mode (exec, pt, memtrace): WARMUP instructions
  # simulated, stats discarded (--full_warmup), immediately before a FIXED measured
  # region of SEGSIZE instructions. The region never moves with WARMUP.
  #
  # HOLD is how many instructions the trace holds in front of the region. A larger
  # WARMUP is clipped to HOLD (exec clips at program start the same way); a smaller
  # one skips the first HOLD - WARMUP instructions of the trace.
  case "$TRACE_TYPE" in
    iterative_trace)
      HOLD=0 ;;                 # the whole file is the measured region
    capped_iterative_trace)
      HOLD=$TRACE_WARMUP ;;     # segID is a core index, not a segment offset
    *)
      # simpoint traces: a segment near program start has less in front of it
      segStart=$(( segID * SEGSIZE ))
      HOLD=$(( segStart < TRACE_WARMUP ? segStart : TRACE_WARMUP )) ;;
  esac
  WARMUP_EFF=$(( WARMUP < HOLD ? WARMUP : HOLD ))
  SKIP=$(( HOLD - WARMUP_EFF ))
  if [ "$WARMUP_EFF" -lt "$WARMUP" ]; then
    echo "WARN: warmup $WARMUP requested, but the trace holds $HOLD instructions before the measured region; using $WARMUP_EFF."
  fi
  WARMUP=$WARMUP_EFF
  instLimit=$(( WARMUP + SEGSIZE ))
  FF_ARGS=""
  [ "$SKIP" -gt 0 ] && FF_ARGS="--fast_forward=1 --fast_forward_trace_ins=$SKIP"

  if [ "$TRACE_TYPE" == "iterative_trace" ]; then
    # The whole file is simulated and measured (HOLD is 0, so WARMUP is 0).
    numChunk=$(unzip -l "$TRACEFILE" 2>/dev/null | grep "chunk." | wc -l)
    instLimit=$((numChunk * 10000000))

    scarabCmd="$SCARABHOME/src/$SCARAB_BIN \
    --frontend memtrace \
    --cbp_trace_r0=$TRACEFILE \
    --inst_limit=$instLimit \
    --full_warmup=$WARMUP \
    --use_fetched_count=0 \
    $SCARABPARAMS \
    > scarab.out 2> scarab.err"
  elif [ "$TRACE_TYPE" == "capped_iterative_trace" ]; then
    # Core-sharded traces (google_v2): each "simpoint" is a whole core's stream,
    # 350M-16.3B instructions, too long to run to the end. The measured region is
    # the SEGSIZE instructions after the first TRACE_WARMUP of the stream.
    # Short cores just run to the end of the file.
    numChunk=$(unzip -l "$TRACEFILE" 2>/dev/null | grep "chunk." | wc -l)
    wholeFileLimit=$(( numChunk * 10000000 - SKIP ))
    if [ "$numChunk" -gt 0 ] && [ "$instLimit" -gt "$wholeFileLimit" ]; then
      instLimit=$wholeFileLimit
    fi

    scarabCmd="$SCARABHOME/src/$SCARAB_BIN \
    --frontend memtrace \
    --cbp_trace_r0=$TRACEFILE \
    $FF_ARGS \
    --inst_limit=$instLimit \
    --full_warmup=$WARMUP \
    --use_fetched_count=0 \
    $SCARABPARAMS \
    > scarab.out 2> scarab.err"
  elif [ "$TRACE_TYPE" == "trace_then_cluster" ]; then
    # minimize_trace.sh zips chunk 0 of the program, then the warmup chunks, then
    # the segment. A segment within TRACE_WARMUP of program start is instead stored
    # as chunks 0..segment, so there is no extra leading chunk.
    lead=$(( segID * SEGSIZE > TRACE_WARMUP ? SEGSIZE : 0 ))
    scarabCmd="$SCARABHOME/src/$SCARAB_BIN \
    --frontend memtrace \
    --cbp_trace_r0=$TRACEFILE \
    --memtrace_roi_begin=$(( lead + SKIP + 1 )) \
    --memtrace_roi_end=$(( lead + HOLD + SEGSIZE )) \
    --inst_limit=$instLimit \
    --full_warmup=$WARMUP \
    --use_fetched_count=1 \
    $SCARABPARAMS \
    > scarab.out 2> scarab.err"
  elif [ "$TRACE_TYPE" == "cluster_then_trace" ]; then
    # Each simpoint is traced from HOLD instructions before the segment.
    scarabCmd="$SCARABHOME/src/$SCARAB_BIN \
    --frontend memtrace \
    --cbp_trace_r0=$TRACEFILE \
    $FF_ARGS \
    --inst_limit=$instLimit \
    --full_warmup=$WARMUP \
    --use_fetched_count=1 \
    $SCARABPARAMS \
    > scarab.out 2> scarab.err"
  fi
fi

#echo "simulating clusterID ${clusterID}, segment $segID..."
#echo "command: ${scarabCmd}"
PERF_PREFIX=$(perf_stat_prefix "$OUTDIR/$segID/perf_stat.txt") || exit 1
eval $PERF_PREFIX $scarabCmd &
wait $!
rc=$?
perf_record_report "$OUTDIR/$segID"
exit $rc
