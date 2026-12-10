#!/bin/bash

# functions
wait_for () {
  # ref: https://askubuntu.com/questions/674333/how-to-pass-an-array-as-function-argument
  # 1: procedure name
  # 2: task list
  local procedure="$1"
  shift
  local taskPids=("$@")
  echo "${taskPids[@]}"
  echo "wait for all $procedure to finish..."
  # ref: https://stackoverflow.com/a/29535256
  for taskPid in ${taskPids[@]}; do
    echo "wait for $taskPid $procedure process"
    if wait $taskPid; then
      echo "$procedure process $taskPid success"
    else
      echo "$procedure process $taskPid fail"
      exit
    fi
  done
}

report_time () {
  # 1: procedure name
  # 2: start
  # 3: end
  local procedure="$1"
  local start="$2"
  local end="$3"
  local runtime=$((end-start))
  local hours=$((runtime / 3600));
  local minutes=$(( (runtime % 3600) / 60 ));
  local seconds=$(( (runtime % 3600) % 60 ));
  echo "$procedure Runtime: $hours:$minutes:$seconds (hh:mm:ss)"
}

wait_for_non_child () {
  # ref: https://askubuntu.com/questions/674333/how-to-pass-an-array-as-function-argument
  # 1: procedure name
  # 2: task list
  local procedure="$1"
  shift
  local taskPids=("$@")
  echo "${taskPids[@]}"
  echo "wait for all $procedure to finish..."
  # ref: https://stackoverflow.com/a/29535256
  for taskPid in ${taskPids[@]}; do
    echo "wait for $taskPid $procedure process"
    while [ -d "/proc/$taskPid" ]; do
      sleep 10 & wait $!
    done
  done
}

link_local_rundir () {
  # 1: src:  private, node-local copy of the run dir ($RUNDIR)
  # 2: dest: simdir, which is the program's CWD under Pin
  # Symlink each top-level entry of <src> into <dest>, so a workload that opens an input by a
  # hard-coded CWD-relative path resolves it without a second copy of the data.
  # Linking is safe here because the targets are the private copy, not the shared app tree.
  local src="$1" dest="$2" path name
  mkdir -p "$dest"
  for path in "$src"/*; do
    [ -e "$path" ] || continue
    name=$(basename "$path")
    case "$name" in
      PARAMS.in|pin_exec.so|scarab.out|scarab.err|pin.out|pin.err|launch_cmd.txt) continue ;;
    esac
    ln -sfn "$path" "$dest/$name"
  done
}

perf_stat_prefix () {
  # Prefix that makes `perf stat` count the host instructions a simulation
  # retires, written to $1. Wall-clock speed (KIPS) tracks machine load as much
  # as Scarab; the instruction count does not, so it is what CI regresses on.
  # Prints nothing when perf cannot count here (no perf, restrictive
  # perf_event_paranoid), so the simulation still runs -- just unmeasured.
  local out="$1"
  local perf_bin
  perf_bin=$(command -v perf 2>/dev/null)
  # The image's /usr/bin/perf is a wrapper that refuses to run when it finds no
  # perf for the running kernel; the versioned linux-tools binary works anyway.
  if [ -z "$perf_bin" ] || ! "$perf_bin" --version >/dev/null 2>&1; then
    perf_bin=$(ls -d /usr/lib/linux-tools-*/perf 2>/dev/null | head -1)
  fi
  # With REQUIRE_PERF_STAT=1 (descriptor "perf_stat": true) a node that cannot
  # count fails the run instead of leaving it unmeasured.
  local fail=0
  [ "${REQUIRE_PERF_STAT:-0}" = 1 ] && fail=1
  if [ -z "$perf_bin" ] || [ ! -x "$perf_bin" ]; then
    [ $fail = 1 ] && echo "ERROR: perf_stat required but no perf binary on $(uname -n)" >&2
    return $fail
  fi
  # User-mode only: kernel counting needs perf_event_paranoid <= 1, and syscall
  # instructions are noise here.
  if ! "$perf_bin" stat -e instructions:u -x, -o /dev/null -- true >/dev/null 2>&1; then
    [ $fail = 1 ] && echo "ERROR: perf_stat required but perf cannot count instructions:u on $(uname -n) (perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null))" >&2
    return $fail
  fi
  # Descriptor "perf_stat": "topdown" also counts the Intel events of the TMA level 1 breakdown.
  local events=instructions:u,cycles:u
  [ "${PERF_STAT_TOPDOWN:-0}" = 1 ] && events="$events,idq_uops_not_delivered.core:u,uops_issued.any:u,uops_retired.retire_slots:u,int_misc.recovery_cycles:u"
  printf '%s stat -e %s -x, -o %q --' "$perf_bin" "$events" "$out"
  # Descriptor "perf_record": true also samples the run's user cycles (perf_record_report). -m 4: the default
  # buffer is ~512 KB per CPU, so one run would use the user's whole perf mlock budget and concurrent runs fail.
  case "${PERF_RECORD:-0}" in
    1) printf ' %s record -m 4 -F 999 -e cycles:u -o %q --' "$perf_bin" "$(dirname "$out")/perf.data" ;;
    callgraph) printf ' %s record -m 4 -F 199 -e cycles:u --call-graph dwarf,8192 -o %q --' "$perf_bin" "$(dirname "$out")/perf.data" ;;
    instructions) printf ' %s record -m 4 -F 199 -e instructions:u --call-graph dwarf,8192 -o %q --' "$perf_bin" "$(dirname "$out")/perf.data" ;;
  esac
  return 0
}

perf_record_report () {
  # Where the run's host cycles went (perf.data from perf_stat_prefix), by process and binary, then by symbol.
  [ -f "$1/perf.data" ] || return 0
  local perf_bin
  perf_bin=$(ls -d /usr/lib/linux-tools-*/perf 2>/dev/null | head -1)
  [ -x "$perf_bin" ] || perf_bin=perf
  {
    "$perf_bin" report -i "$1/perf.data" --stdio --no-children --sort comm,dso 2>/dev/null | grep -v '^#' | grep -v '^$' | head -20
    echo "--- symbols"
    "$perf_bin" report -i "$1/perf.data" --stdio --no-children --sort comm,dso,sym 2>/dev/null | grep -v '^#' | grep -v '^$' | head -80
  } > "$1/perf_report.txt"
  # With call stacks: inclusive time per symbol, and who calls the allocator
  if "$perf_bin" report -i "$1/perf.data" --header-only 2>/dev/null | grep -qi 'callchain'; then
    {
      "$perf_bin" report -i "$1/perf.data" --stdio --children --sort sym -g none 2>/dev/null | grep -v '^#' | grep -v '^$' | head -150
      echo "--- allocator callers"
      "$perf_bin" report -i "$1/perf.data" --stdio --no-children --sort sym -g caller,0.5,callee,function,percent \
        --symbols=malloc,__libc_malloc,_int_malloc,free,cfree,_int_free,operator\ new,operator\ delete 2>/dev/null |
        grep -v '^#' | grep -v '^$' | head -400
    } > "$1/perf_callgraph.txt"
  fi
}
