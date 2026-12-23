#!/usr/bin/python3

# 01/27/2025 Surim Oh | utilities.py

import json
import os
import subprocess
import re
import hashlib
import shlex
import shutil
from collections import deque
from pathlib import Path
import sys
from typing import Dict, Iterator, Optional, Tuple

try:
    import docker
except ImportError:  # pragma: no cover - docker is optional for some commands
    docker = None

# Add the project root to sys.path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import workloads.collect_trace_sizes as collect_trace_sizes

from scripts.image_identity import image_content_hash, image_context_pathspec, image_tag_for

DEFAULT_CONDA_ENV = "scarabinfra"
_docker_client = None
BASE_MEMORY_BY_MODE_KEY = "base_memory_mb_by_mode"
VALID_SIMULATION_MODES = ("memtrace", "pt", "exec")

# The container-side scarab-infra scripts are not baked into the images. Every
# container instead gets the host checkout bind-mounted read-only here, and
# root_entrypoint.sh publishes the scripts into /usr/local/bin as symlinks. So a
# script edit takes effect on the next run with no image rebuild, and every
# Slurm job runs the scripts of the checkout that submitted it.
#
# This relies on infra_dir resolving to the same absolute path on every compute
# node, which is already a hard requirement today: the generated sbatch scripts
# embed infra_dir literally and execute on the nodes. In practice the checkout
# lives on NFS.
#
# This is the value actually handed to `docker run --mount`, so it is the one
# that decides where the mount lands. Two other places name the same path and
# must be changed with it: `ENV INFRA_HOME` in common/Dockerfile.common (plus
# .oss/.tailbench), and the ${INFRA_HOME:-...} default in
# common/scripts/root_entrypoint.sh. Changing either of those alone would not
# move the mount, and root_entrypoint.sh would then look in the wrong place.
INFRA_MOUNT_TARGET = "/scarab_infra"

# root_entrypoint.sh itself lives in the mount, so it has to be invoked through
# its mounted path; it symlinks everything else (including utilities.sh and the
# per-workload entrypoints) into /usr/local/bin, which is why the many absolute
# /usr/local/bin/... references elsewhere keep working untouched.
ROOT_ENTRYPOINT = f"{INFRA_MOUNT_TARGET}/common/scripts/root_entrypoint.sh"


def infra_mount_arg(infra_dir):
    """Return the `docker --mount` spec exposing the host scarab-infra checkout."""
    return f"type=bind,source={infra_dir},target={INFRA_MOUNT_TARGET},readonly=true"


# Apptainer mode, for clusters without docker/root (e.g. Hummingbird). Docker is used
# whenever a docker daemon runs on the host, even if apptainer is also installed;
# apptainer only where there is no daemon (a socket symlink the user cannot reach counts
# as none). Images are ~/sif/<image_name>.sif.
APPTAINER_SIF_DIR = os.path.expanduser("~/sif")
USER_ENTRYPOINT = f"{INFRA_MOUNT_TARGET}/common/scripts/user_entrypoint.sh"


def use_apptainer():
    return not os.path.exists("/var/run/docker.sock") and shutil.which("apptainer") is not None


def apptainer_exec_prefix(docker_prefix):
    """apptainer exec + the PATH that root_entrypoint.sh's /usr/local/bin symlinks provide under docker.
    Absolute apptainer path: sbatch scripts do not see the scarabinfra conda env."""
    return (f"{shutil.which('apptainer') or 'apptainer'} exec --cleanenv",
            f"{APPTAINER_SIF_DIR}/{docker_prefix}.sif",
            f"export PATH={INFRA_MOUNT_TARGET}/common/scripts:{INFRA_MOUNT_TARGET}/scripts:"
            f"{INFRA_MOUNT_TARGET}/workloads/{docker_prefix}:$PATH && source {USER_ENTRYPOINT}")


def require_aslr_disabled(dbg_lvl=1):
    if use_apptainer():
        raise RuntimeError("Exec-driven simulation and tracing need ASLR disabled, which requires root; "
                           "not supported with Apptainer. Only trace-driven simulation is supported here.")

def get_docker_client():
    global _docker_client
    if docker is None:
        return None
    if _docker_client is None:
        try:
            _docker_client = docker.from_env()
        except Exception:
            _docker_client = None
    return _docker_client

# Print an error message if on right debugging level
def err(msg: str, level: int):
    if level >= 1:
        print("ERR:", msg)

# Print warning message if on right debugging level
def warn(msg: str, level: int):
    if level >= 2:
        print("WARN:", msg)

# Print info message if on right debugging level
def info(msg: str, level: int):
    if level >= 3:
        print("INFO:", msg)

# Print a non-warning informational message at default debug levels
def note(msg: str, level: int):
    if level >= 2:
        print("INFO:", msg)


def get_default_simulation_mode(workload_entry: dict) -> Optional[str]:
    simulation = workload_entry.get("simulation")
    if not isinstance(simulation, dict):
        return None
    prioritized = simulation.get("prioritized_mode")
    if prioritized in VALID_SIMULATION_MODES and prioritized in simulation:
        return prioritized
    for candidate in VALID_SIMULATION_MODES:
        if candidate in simulation:
            return candidate
    return None


def get_mode_specific_base_memory(entry: dict, sim_mode: Optional[str], workload_entry: Optional[dict] = None):
    if not isinstance(entry, dict):
        return None

    normalized_mode = sim_mode if sim_mode in VALID_SIMULATION_MODES else None
    by_mode = entry.get(BASE_MEMORY_BY_MODE_KEY)
    if isinstance(by_mode, dict):
        if normalized_mode is not None:
            return by_mode.get(normalized_mode)

        default_mode = get_default_simulation_mode(workload_entry or entry)
        if default_mode is not None:
            return by_mode.get(default_mode)

    return None


def set_mode_specific_base_memory(entry: dict, sim_mode: Optional[str], base_memory_mb, workload_entry: Optional[dict] = None) -> Optional[str]:
    if not isinstance(entry, dict):
        return None

    normalized_mode = sim_mode if sim_mode in VALID_SIMULATION_MODES else None
    if normalized_mode is None:
        normalized_mode = get_default_simulation_mode(workload_entry or entry)
    if normalized_mode is None:
        return None

    by_mode = entry.get(BASE_MEMORY_BY_MODE_KEY)
    if not isinstance(by_mode, dict):
        by_mode = {}
        entry[BASE_MEMORY_BY_MODE_KEY] = by_mode
    by_mode[normalized_mode] = round(base_memory_mb)

    return normalized_mode

# json descriptor reader
def read_descriptor_from_json(filename="experiment.json", dbg_lvl = 1):
    # Read the descriptor data from a JSON file
    try:
        with open(filename, 'r') as json_file:
            descriptor_data = json.load(json_file)
        return descriptor_data
    except FileNotFoundError:
        err(f"File '{filename}' not found.", dbg_lvl)
        return None
    except json.JSONDecodeError as e:
        err(f"Error decoding JSON in file '{filename}': {e}", dbg_lvl)
        return None

def keep_top_simpoints(data, count = 3):
    # Keep the `count` highest-weight simpoints of every workload and renormalize their weights
    if isinstance(data, dict):
        simpoints = data.get("simpoints")
        if isinstance(simpoints, list):
            simpoints = sorted([sp for sp in simpoints if sp.get("weight") is not None],
                               key = lambda sp: sp["weight"], reverse = True)[:count]
            total = sum(sp["weight"] for sp in simpoints)
            if total:
                for sp in simpoints:
                    sp["weight"] = sp["weight"] / total
            data["simpoints"] = simpoints
        for value in data.values():
            keep_top_simpoints(value, count)
    elif isinstance(data, list):
        for item in data:
            keep_top_simpoints(item, count)

# workloads database reader
def read_workloads_db(infra_dir, top_simpoint = False, dbg_lvl = 1):
    # Read workloads_db.json, reduced to the top simpoints when the descriptor asks for them
    workloads_data = read_descriptor_from_json(f"{infra_dir}/workloads/workloads_db.json", dbg_lvl)
    if workloads_data is not None and top_simpoint:
        keep_top_simpoints(workloads_data)
    return workloads_data

# json descriptor writer
def write_json_descriptor(filename, descriptor_data, dbg_lvl = 1):
    # Write the descriptor data to a JSON file
    try:
        with open(filename, 'w') as json_file:
            json.dump(descriptor_data, json_file, indent=2, separators=(",", ":"))
    except TypeError as e:
            print(f"TypeError: {e}")
    except UnicodeEncodeError as e:
            print(f"UnicodeEncodeError: {e}")
    except OverflowError as e:
            print(f"OverflowError: {e}")
    except ValueError as e:
            print(f"ValueError: {e}")
    except json.JSONDecodeError as e:
            print(f"JSONDecodeError: {e}")

def run_on_node(cmd, node=None, immediate=5, **kwargs):
    command = list(cmd)
    if node != None:
        # Use fast-fail scheduling for management commands so they do not
        # block behind busy-node resource allocation. Callers can disable the
        # immediate flag when they want to retry and wait briefly instead.
        command = [
            "srun",
            f"--nodelist={node}",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=1",
            "--mem=64M",  # not DefMemPerCPU: a node whose memory is all reserved still takes it
            "--time=5",  # slurm ends the job itself if srun is killed mid-step
        ]
        if immediate is not None:
            command.append(f"--immediate={immediate}")
        command += list(cmd)
    return subprocess.run(command, **kwargs)

def validate_simulation(workloads_data, simulations, dbg_lvl = 2):
    simulations = normalize_simulations(simulations)
    for simulation in simulations:
        suite = simulation["suite"]
        subsuite = simulation["subsuite"]
        workload = simulation["workload"]
        cluster_id = simulation["cluster_id"]
        sim_mode = simulation["simulation_type"]
        sim_warmup = simulation["warmup"]
        # Any non-negative warmup is valid: the run script clips it to what the
        # trace holds before the measured region (see resolve_warmup).
        if sim_warmup is not None and (isinstance(sim_warmup, bool) or not isinstance(sim_warmup, int) or sim_warmup < 0):
            err(f"warmup must be null or a non-negative integer, got {sim_warmup!r}.", dbg_lvl)
            exit(1)

        if suite == None:
            err(f"Suite field cannot be null.", dbg_lvl)
            exit(1)

        if suite not in workloads_data.keys():
            err(f"Suite '{suite}' is not valid.", dbg_lvl)
            exit(1)

        if subsuite != None and subsuite not in workloads_data[suite].keys():
            err(f"Subsuite '{subsuite}' is not valid in Suite '{suite}'.", dbg_lvl);
            exit(1)

        if workload == None and cluster_id != None:
            err(f"If you want to run all the workloads within '{suite}', empty 'workload' and 'cluster_id'.", dbg_lvl)
            exit(1)

        if workload == None:
            if subsuite == None:
                for subsuite_ in workloads_data[suite].keys():
                    for workload_ in workloads_data[suite][subsuite_].keys():
                        if not isinstance(workloads_data[suite][subsuite_][workload_], dict):
                            continue
                        predef_mode = workloads_data[suite][subsuite_][workload_]["simulation"]["prioritized_mode"]
                        sim_mode_ = sim_mode
                        if sim_mode_ == None:
                            sim_mode_ = predef_mode
                        if sim_mode_ not in workloads_data[suite][subsuite_][workload_]["simulation"].keys():
                            err(f"{sim_mode_} is not a valid simulation mode for workload {workload_}.", dbg_lvl)
                            exit(1)

            else:
                for workload_ in workloads_data[suite][subsuite].keys():
                    if not isinstance(workloads_data[suite][subsuite][workload_], dict):
                        continue
                    predef_mode = workloads_data[suite][subsuite][workload_]["simulation"]["prioritized_mode"]
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = predef_mode
                    if sim_mode_ not in workloads_data[suite][subsuite][workload_]["simulation"].keys():
                        err(f"{sim_mode_} is not a valid simulation mode for workload {workload_}.", dbg_lvl)
                        exit(1)
        else:
            if subsuite == None:
                found = False
                for subsuite_ in workloads_data[suite].keys():
                    if workload not in workloads_data[suite][subsuite_].keys():
                        continue
                    found = True
                    predef_mode = workloads_data[suite][subsuite_][workload]["simulation"]["prioritized_mode"]
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = predef_mode
                    if sim_mode_ not in workloads_data[suite][subsuite_][workload]["simulation"].keys():
                        err(f"{sim_mode_} is not a valid simulation mode for workload {workload}.", dbg_lvl)
                        exit(1)
                if not found:
                    err(f"Workload '{workload}' is not valid in suite {suite}", dbg_lvl)
                    exit(1)
            else:
                if workload not in workloads_data[suite][subsuite].keys():
                    err(f"Workload '{workload}' is not valid in suite {suite} and subsuite {subsuite}.", dbg_lvl)
                    exit(1)
                predef_mode = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
                sim_mode_ = sim_mode
                if sim_mode_ == None:
                    sim_mode_ = predef_mode
                if sim_mode_ not in workloads_data[suite][subsuite][workload]["simulation"].keys():
                    err(f"{sim_mode_} is not a valid simulation mode for workload {workload}.", dbg_lvl)
                    exit(1)

            if cluster_id != None:
                if "simpoints" not in workloads_data[suite][subsuite][workload].keys():
                    err(f"Simpoints are not available for workload {workload}. Choose 'null' for cluster id.", dbg_lvl)
                    exit(1)
                if cluster_id > 0:
                    found = False
                    for simpoint in workloads_data[suite][subsuite][workload]["simpoints"]:
                        if cluster_id == simpoint["cluster_id"]:
                            found = True
                            break
                    if not found:
                        err(f"Cluster ID {cluster_id} is not valid for workload '{workload}'.", dbg_lvl)
                        exit(1)
                elif cluster_id < 0:
                    err(f"Cluster ID should be greater than 0. {cluster_id} is not valid.", dbg_lvl)
                    exit(1)

        print(f"[{suite}, {subsuite}, {workload}, {cluster_id}, {sim_mode}] is a valid simulation option.")


import os
import fcntl
import stat
import errno
import time
from contextlib import contextmanager

@contextmanager
def file_lock(lock_path):
    """
    Simple blocking file lock using fcntl.flock.
    Ensures only one process at a time holds the lock.
    """
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    fd = None
    for _ in range(50):
        try:
            # fs.protected_regular denies O_CREAT on another user's file in sticky /tmp, so open an existing one without it
            flags = os.O_RDWR if os.path.exists(lock_path) else os.O_CREAT | os.O_RDWR
            fd = os.open(lock_path, flags)
            break
        except OSError as e:
            if e.errno == errno.EACCES:
                # Another process may have created this file with restrictive
                # permissions and has not yet relaxed them.
                time.sleep(0.1)
                continue
            raise
    if fd is None:
        raise PermissionError(f"Timed out opening lock file: {lock_path}")
    try:
        # Ensure other users can use the same lock file.
        try:
            os.fchmod(
                fd,
                stat.S_IRUSR
                | stat.S_IWUSR
                | stat.S_IRGRP
                | stat.S_IWGRP
                | stat.S_IROTH
                | stat.S_IWOTH,
            )
        except OSError as e:
            # If this process does not own the file, chmod may be denied.
            if e.errno not in (errno.EPERM, errno.EACCES):
                raise
        fcntl.flock(fd, fcntl.LOCK_EX)  # blocks until lock acquired
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

# Prepare the docker image on each node
# Inputs:   docker_prefix - docker image name
#           image_tag - image name with the tag to build
#           latest_image_tag - the latest pre-built image name with the tag
#           diff_output - diff of two git hashes in the directories that change the docker image
# Output: list of nodes where the docker image is ready
def prepare_docker_image(docker_prefix, image_tag, dbg_lvl=1):
    if use_apptainer():
        sif = f"{APPTAINER_SIF_DIR}/{docker_prefix}.sif"
        if not os.path.isfile(sif):
            err(f"Apptainer image {sif} not found. Create it with:\n"
                f"  apptainer pull {sif} docker://ghcr.io/litz-lab/scarab-infra/{image_tag}", dbg_lvl)
            exit(1)
        return

    # Fast path: image already exists → nothing to do
    if image_exist(image_tag):
        return

    # Derive a lock path that is unique per image tag
    safe_tag = image_tag.replace("/", "_").replace(":", "_")
    lock_path = f"/tmp/docker_build_{safe_tag}.lock"

    with file_lock(lock_path):
        # Once we hold the lock, re-check: another job may have built the image already.
        if image_exist(image_tag):
            return

        try:
            sci_path = os.path.join(project_root, "sci")
            print(f"Invoking {sci_path} --build-image {docker_prefix}")
            # Ensure stdout is streamed for visibility when running locally.
            subprocess.run([sci_path, "--build-image", docker_prefix], check=True)
        except subprocess.CalledProcessError as e:
            err(f"sci --build-image failed with return code {e.returncode}", dbg_lvl)
            failure_stdout = getattr(e, "stdout", None)
            if failure_stdout:
                err(failure_stdout.decode(), dbg_lvl)

            # After failure, check one more time: maybe another process succeeded
            # in the meantime (if you ever relax the lock to non-blocking).
            if not image_exist(image_tag):
                err(f"Still couldn't find image {image_tag} after attempting to build.", dbg_lvl)
                exit(1)

# Locally builds scarab using docker. No caching or skipping logic
def own_container_name(base: str) -> str:
    """A container name nobody else's run shares.

    Build and lint containers used to be named just <image>_<user>_scarab_build,
    and every run began by force-removing that name. Two builds by the same user
    therefore destroyed each other's container, and the loser's `make` died
    mid-compile with no error text at all -- only a truncated log.
    """
    return f"{base}_{os.getpid()}"


def remove_stale_containers(base: str, dbg_lvl: int = 1) -> None:
    """Remove leftovers of runs that were killed before their cleanup ran.

    Only ones whose pid is gone: a sibling run's container must survive, which
    is the whole point of the pid suffix.
    """
    try:
        names = subprocess.run(
            ["docker", "ps", "-a", "--filter", f"name=^{base}_[0-9]+$",
             "--format", "{{.Names}}"],
            check=True, capture_output=True, text=True).stdout.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return
    for name in names:
        pid = name.rsplit("_", 1)[-1]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)
            continue  # still running: not ours to remove
        except PermissionError:
            continue  # someone else's live process
        except OSError:
            pass
        info(f"Removing stale container {name} (pid {pid} is gone)", dbg_lvl)
        subprocess.run(["docker", "rm", "-f", name], check=False,
                       capture_output=True, text=True)


# Scarab trees with an in_pin target also build the PIN tool with scarab inside it (obj-in-pin/pin_exec.so),
# for exec simulations (see scarab_in_pin).
IN_PIN_BUILD = "if grep -q '^in_pin:' Makefile; then make in_pin -j{jobs}; fi"
# The same tool linked with PinPlay, for configurations with "pinball": true. It has its own object directory and
# cache name: a PinPlay tool cannot run a live program, so one experiment may need both.
PINPLAY_BUILD = ("SCARAB_ENABLE_PINPLAY=1 make -C pin/pin_exec SCARAB_DIR=$PWD SCARAB_IN_PIN_LIB=$PWD/build/in_pin "
                 "OBJDIR=obj-in-pin-pinplay/ pin_exec -j{jobs}")
# Cache name prefix -> object directory in scarab's src/pin/pin_exec
IN_PIN_TOOLS = {"pin_exec_in_pin": "obj-in-pin", "pin_exec_in_pin_pinplay": "obj-in-pin-pinplay"}
# Trees whose pin tool records the Pin kit it was built with (PIN_KIT_ID) rebuild only what changed; older
# trees' dependency files name the previous kit's headers, so they still start clean.
PIN_CLEAN = "{ grep -q PIN_KIT_ID pin/pin_exec/makefile.rules || make clean_pin_exec; }"
# Compiler cache on the mounted home, shared by every build container (scarab uses it where installed).
CCACHE_ENV = "export CCACHE_DIR=$HOME/.cache/ccache CCACHE_MAXSIZE=30G"


def scarab_in_pin(config, scarab_build):
    """Whether a configuration's exec runs have scarab inside the PIN tool: the default, except for dbg, as
    the in_pin target always builds opt."""
    return bool(config.get("scarab_in_pin", scarab_build != "dbg"))


def in_pin_tools(descriptor, workloads_data):
    """The IN_PIN_TOOLS that a descriptor's exec simulations need."""
    configs = {k: c for k, c in (descriptor.get("configurations") or {}).items() if isinstance(c, dict)}
    in_pin = {k for k, c in configs.items() if scarab_in_pin(c, descriptor.get("scarab_build"))}
    pinball = {k for k, c in configs.items() if c.get("pinball")}
    if pinball - in_pin:
        raise ValueError(f'"pinball" needs "scarab_in_pin": true (the default, except for dbg): {sorted(pinball - in_pin)}')
    tools = list(IN_PIN_TOOLS) if pinball else ["pin_exec_in_pin"] if in_pin else []
    for sim in normalize_simulations(descriptor["simulations"]):
        modes = {sim["simulation_type"]}
        if modes == {None}:
            modes = {workload["simulation"]["prioritized_mode"]
                     for subsuite, workloads in workloads_data[sim["suite"]].items() if sim["subsuite"] in (None, subsuite)
                     for name, workload in workloads.items() if sim["workload"] in (None, name) and isinstance(workload, dict)}
        if "exec" in modes:
            return tools
    return []


def _build_cmd(scarab_build, jobs, src_root, in_pin):
    # Paths relative to the checkout, so a worktree (built at its host path) hits what /scarab builds cached
    cmd = (f"{CCACHE_ENV} CCACHE_BASEDIR={src_root} CCACHE_NOHASHDIR=1 && cd {src_root}/src && {PIN_CLEAN} && "
           f"make {scarab_build} -j{jobs}")
    if in_pin:
        cmd += f" && {IN_PIN_BUILD.format(jobs=jobs)}"
    if "pin_exec_in_pin_pinplay" in in_pin:
        cmd += f" && {PINPLAY_BUILD.format(jobs=jobs)}"
    return cmd


def _git_common_dir(scarab_path):
    """A worktree's shared .git (its .git is a file pointing there), else None. The build runs git in the
    container, so a worktree and its shared .git are both mounted at their host paths: git records relative
    paths (submodule core.worktree), which are only right for the host if computed from the same place."""
    if not os.path.isfile(os.path.join(scarab_path, ".git")):
        return None
    return subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                   cwd=scarab_path, text=True).strip()


def _cache_in_pin_tools(scarab_path, infra_dir, in_pin, bin_name, dbg_lvl):
    """Caches the scarab-in-PIN tools named in in_pin (see IN_PIN_TOOLS) for bin_name, if they were built."""
    for tool in in_pin:
        built = Path(scarab_path) / "src" / "pin" / "pin_exec" / IN_PIN_TOOLS[tool] / "pin_exec.so"
        if not built.is_file():
            continue
        _copy_atomic(built, Path(infra_dir) / "scarab_builds" / f"{tool}_{bin_name}")
        info(f"Cached scarab-in-PIN tool as {tool}_{bin_name}", dbg_lvl)


def build_scarab_binary(user, scarab_path, scarab_build, docker_home, docker_prefix, infra_dir, dbg_lvl=1, stream_build=False,
                        in_pin=()):
    local_uid = os.getuid()
    local_gid = os.getgid()

    exception = None

    scarab_bin = f"{scarab_path}/src/build/{scarab_build}/scarab"
    info(f"Scarab binary at '{scarab_bin}', building it first, please wait...", dbg_lvl)
    if use_apptainer():
        exe, sif, setup = apptainer_exec_prefix(docker_prefix)
        common = _git_common_dir(scarab_path)
        git_bind = f"--bind {common}:{common} --bind {scarab_path}:{scarab_path} " if common else ""
        result = subprocess.run(
            f"{exe} --home {docker_home}:/home/{user} --bind {scarab_path}:/scarab {git_bind}"
            f"--bind {infra_dir}:{INFRA_MOUNT_TARGET}:ro {sif} /bin/bash -c "
            f"'{setup} && {_build_cmd(scarab_build, os.cpu_count(), scarab_path if common else '/scarab', in_pin)}'",
            shell=True)
        if result.returncode != 0:
            raise RuntimeError("Scarab build returned with non-zero code")
        return
    docker_container_name = own_container_name(f"{docker_prefix}_{user}_scarab_build")
    # A leftover of the same name makes `docker run` fail with a bare exit 125 and no
    # explanation, and the finally below does not cover a SIGTERM'd sci (slurm timeout,
    # CI kill, or a wrapper timeout) because Python does not unwind on SIGTERM. Clear
    # only dead runs' containers -- never a concurrent build's.
    remove_stale_containers(f"{docker_prefix}_{user}_scarab_build", dbg_lvl)
    common = _git_common_dir(scarab_path)
    git_mount = [m for d in (common, scarab_path) if common
                 for m in ("--mount", f"type=bind,source={d},target={d},readonly=false")]
    try:
        subprocess.run(
                ["docker", "run", "-e", f"user_id={local_uid}",
                 "-e", f"group_id={local_gid}",
                 "-e", f"username={user}",
                 "-dit", "--rm", "--name", f"{docker_container_name}",
                 "--mount", f"type=bind,source={docker_home},target=/home/{user},readonly=false",
                 "--mount", f"type=bind,source={scarab_path},target=/scarab,readonly=false",
                 *git_mount,
                 "--mount", infra_mount_arg(infra_dir),
                 "-e", f"APP_GROUPNAME={docker_prefix}",
                 image_tag_for(docker_prefix, infra_dir), "/bin/bash"], check=True, capture_output=True, text=True)
        subprocess.run(
                ["docker", "exec", "--privileged", f"{docker_container_name}", "/bin/bash", "-c", ROOT_ENTRYPOINT],
                check=True, capture_output=True, text=True)

        info(f"Building scarab with image {image_tag_for(docker_prefix, infra_dir)}...", dbg_lvl)
        build_cmd = [
                "docker",
                    "exec",
                    f"--user={user}",
                    f"--workdir=/home/{user}",
                    f"{docker_container_name}",
                    "/bin/bash",
                    "-c",
                    _build_cmd(scarab_build, os.cpu_count(), scarab_path if common else "/scarab", in_pin)
            ]

        if stream_build:
            build_result = subprocess.run(build_cmd, text=True)
        else:
            build_result = subprocess.run(build_cmd, capture_output=True, text=True)

        if build_result.returncode != 0:
            if stream_build:
                exception = RuntimeError("Scarab build returned with non-zero code")
                err("Scarab build failed. See output above for details.", dbg_lvl)
            else:
                exception = RuntimeError("Scarab build returned with non-zero code")
                err(f"Build stdout: {build_result.stdout}", dbg_lvl)
                err(f"Build stderr: {build_result.stderr}", dbg_lvl)

    except Exception as e:
        exception = e
    finally:
        # Always clean up build container. check=False because with --rm the daemon may
        # have reaped it already; raising here would replace the real build exception
        # with a misleading "No such container" failure.
        subprocess.run(["docker", "rm", "-f", f"{docker_container_name}"], check=False, capture_output=True, text=True)

    if exception != None:
        raise exception


def lint_scarab_binary(user, scarab_path, scarab_build, docker_home, docker_prefix, infra_dir, dbg_lvl=1):
    """Run clang-tidy inside the scarab build container against the compile DB
    produced by the latest scarab build.

    Enabled checks, excluded directories, and the clang-tidy version itself
    are defined here so every caller (CI, local dev) sees identical results.

    Prerequisites:
    - The caller has already built scarab (e.g. via build_scarab_binary), so
      {scarab_path}/src/build/{scarab_build}/compile_commands.json exists.
      This is guaranteed when src/CMakeLists.txt contains
      `set(CMAKE_EXPORT_COMPILE_COMMANDS ON)`.

    Returns: 0 on clean, 1 on any finding or infra failure.
    """
    local_uid = os.getuid()
    local_gid = os.getgid()
    build_mode = scarab_build if scarab_build else "opt"
    docker_container_name = own_container_name(f"{docker_prefix}_{user}_scarab_lint")

    # Keep the enabled check set narrow. Expand intentionally by editing this
    # list; every consumer of --lint-scarab picks up the change automatically.
    checks = "-*,cppcoreguidelines-pro-type-member-init"
    # Directories/files we never lint. We keep this list as narrow as
    # possible so that scarab-owned code is always checked.
    #
    #   - deps, ramulator: vendored third-party sources.
    #   - pin/pin_exec, pin/pin_trace: Intel-PIN tools built with the PIN
    #     toolchain. They have their own CMakeLists.txt with nonstandard
    #     flags (pin.H etc.) and are NOT part of scarab's main
    #     compile_commands.json.
    #   - pin/pin_lib/decoder.{cc,h}: the one file in pin_lib that is also
    #     PIN-only (it #include "pin.H"). The rest of pin_lib IS in the main
    #     compile DB and is linted.
    #   - test: standalone gtest Makefile-driven tests; not in the CMake
    #     target, so they don't appear in compile_commands.json and
    #     clang-tidy would flag every #include <gtest/gtest.h> as missing.
    exclude_re = (
        r"^(deps|ramulator|pin/pin_exec|pin/pin_trace|test)/"
        r"|^pin/pin_lib/decoder\.(cc|h)$"
    )
    # Positive-list of scarab-owned top-level dirs that we DO want header
    # diagnostics from. We use a positive list rather than a negative one
    # because clang-tidy 18 does not yet support --exclude-header-filter
    # (added in clang-tidy 19) and llvm::Regex lacks negative lookahead.
    #
    # Matches either:
    #   /scarab/src/<allowed_subdir>/...   (headers inside scarab source trees)
    #   /scarab/src/pin/pin_lib/...        (scarab-authored PIN glue; pin_exec/
    #                                       is the PIN tool and stays excluded)
    #   /scarab/src/<top_level_file>       (headers directly under src/, e.g.
    #                                       decoupled_frontend.h, ft.h, …)
    #
    # If a new top-level source dir is added to scarab, append it here.
    scarab_owned_dirs = "bp|confidence|debug|dvfs|frontend|globals|isa|libs|memory|power|prefetcher|support"
    header_filter_re = (
        rf"^/scarab/src/({scarab_owned_dirs})/"
        r"|^/scarab/src/pin/pin_lib/"
        r"|^/scarab/src/[^/]+$"
    )
    # Defense-in-depth: even though we positive-filter via --header-filter,
    # also drop any vendored-tree path (or PIN-only pin_lib/decoder.h) that
    # somehow makes it into the log before the pass/fail grep.
    header_exclude_re = (
        r"/scarab/src/(deps|ramulator|pin/pin_exec|pin/pin_trace|test)/"
        r"|/scarab/src/pin/pin_lib/decoder\.h"
    )

    lint_script = (
        "set -o pipefail\n"
        "cd /scarab/src\n"
        "\n"
        "# Fail fast if the image doesn't have clang-tidy: otherwise xargs\n"
        "# silently emits 'command not found' for every TU and the grep for\n"
        "# findings yields zero results, making the step appear green when in\n"
        "# reality no linting ran.\n"
        "if ! command -v clang-tidy >/dev/null 2>&1; then\n"
        "  echo 'ERROR: clang-tidy not available in this container image.' >&2\n"
        "  echo 'Rebuild the scarab-infra docker image (e.g. remove the cached' >&2\n"
        "  echo 'tag and rerun --build-scarab) so the Dockerfile.common changes' >&2\n"
        "  echo 'that install clang-tidy-18 take effect.' >&2\n"
        "  exit 127\n"
        "fi\n"
        "\n"
        f"BUILD_DIR=build/{build_mode}\n"
        "if [ ! -f \"$BUILD_DIR/compile_commands.json\" ]; then\n"
        "  echo \"ERROR: $BUILD_DIR/compile_commands.json missing.\" >&2\n"
        "  echo 'Run `./sci --build-scarab <descriptor>` first; CMakeLists.txt has' >&2\n"
        "  echo 'CMAKE_EXPORT_COMPILE_COMMANDS ON so any build emits the compile DB.' >&2\n"
        "  exit 2\n"
        "fi\n"
        "\n"
        "LOG=/tmp/clang-tidy.log\n"
        "FINDINGS=/tmp/clang-tidy-findings.txt\n"
        ": > \"$LOG\"\n"
        "\n"
        f"mapfile -t FILES < <(git ls-files '*.cc' | grep -vE '{exclude_re}' | sort)\n"
        "echo \"Linting ${#FILES[@]} translation units with $(clang-tidy --version | head -n1)...\"\n"
        "\n"
        "printf '%s\\n' \"${FILES[@]}\" \\\n"
        "  | xargs -P \"$(nproc)\" -I{} -n 1 \\\n"
        "      clang-tidy \\\n"
        "        -p \"$BUILD_DIR\" \\\n"
        "        -quiet \\\n"
        f"        -checks='{checks}' \\\n"
        # Positive-list scarab-owned headers only. Headers transitively
        # pulled in from deps/ / ramulator/ / pin/ / test/ will not match
        # this regex and clang-tidy will therefore suppress diagnostics
        # that originate inside them (diagnostics from the main TU file
        # itself are always shown regardless of --header-filter).
        f"        --header-filter='{header_filter_re}' \\\n"
        "        {} 2>&1 | tee -a \"$LOG\" || true\n"
        "\n"
        # Post-filter on findings is (mostly) redundant with --header-filter
        # now, but we keep it as defense-in-depth in case a diagnostic from
        # a vendored tree slips through (e.g. if a new top-level dir gets
        # added to scarab_owned_dirs and someone forgets to update the list).
        "{ grep -E 'warning:.*\\[cppcoreguidelines-pro-type-member-init\\]' \"$LOG\" \\\n"
        f"    | grep -vE '{header_exclude_re}' \\\n"
        "    | sort -u; } > \"$FINDINGS\" || true\n"
        "\n"
        "echo '=== member-init findings (post-filter) ==='\n"
        "if [ -s \"$FINDINGS\" ]; then\n"
        "  cat \"$FINDINGS\"\n"
        "  echo '=========================================='\n"
        "  exit 1\n"
        "fi\n"
        "echo '<none>'\n"
        "echo '=========================================='\n"
        "echo 'clang-tidy clean.'\n"
    )

    # Preflight: if the image isn't present we want a clear message pointing
    # at --build-scarab, not a cryptic `docker run` failure. We deliberately
    # do NOT rebuild the image here: --lint-scarab is supposed to be a fast
    # linter, not a stealth image builder.
    image_ref = image_tag_for(docker_prefix, infra_dir)
    if not image_exist(image_ref):
        raise RuntimeError(
            f"Docker image '{image_ref}' not found locally. "
            "Run `./sci --build-scarab <descriptor>` first to build scarab "
            "and prepare this image."
        )

    info(f"Linting scarab with image {image_ref}...", dbg_lvl)
    exception = None
    # Same hazard as build_scarab_binary: clear leftovers of runs that died before
    # their cleanup, but never a concurrent lint's container.
    remove_stale_containers(f"{docker_prefix}_{user}_scarab_lint", dbg_lvl)
    try:
        subprocess.run(
            ["docker", "run",
             "-e", f"user_id={local_uid}",
             "-e", f"group_id={local_gid}",
             "-e", f"username={user}",
             "-dit", "--rm", "--name", f"{docker_container_name}",
             "--mount", f"type=bind,source={docker_home},target=/home/{user},readonly=false",
             "--mount", f"type=bind,source={scarab_path},target=/scarab,readonly=false",
             "--mount", infra_mount_arg(infra_dir),
             "-e", f"APP_GROUPNAME={docker_prefix}",
             image_ref, "/bin/bash"],
            check=True, capture_output=True, text=True)
        subprocess.run(
            ["docker", "exec", "--privileged", f"{docker_container_name}",
             "/bin/bash", "-c", ROOT_ENTRYPOINT],
            check=True, capture_output=True, text=True)

        # Stream output so the step log reflects progress in real time.
        lint_result = subprocess.run(
            ["docker", "exec",
             f"--user={user}", f"--workdir=/home/{user}",
             f"{docker_container_name}",
             "/bin/bash", "-c", lint_script],
            text=True)
        if lint_result.returncode != 0:
            exception = RuntimeError(
                f"clang-tidy lint failed (exit {lint_result.returncode})"
            )
    except Exception as e:
        exception = e
    finally:
        subprocess.run(
            ["docker", "rm", "-f", f"{docker_container_name}"],
            check=False, capture_output=True, text=True)

    if exception is not None:
        raise exception


def _scarab_repo_clean(scarab_path: str) -> bool:
    try:
        status_output = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=scarab_path, text=True
        )
    except subprocess.CalledProcessError:
        return False
    dirty = [
        line for line in status_output.splitlines() if line and not line.startswith("??")
    ]
    return len(dirty) == 0


# Inside the infra checkout, which docker already mounts: the root docker daemon cannot stat a path under
# a 0700 ~/.cache on NFS (root squash), so build slots there fail with "permission denied".
SCARAB_BUILD_SLOTS = Path(os.environ.get("SCI_SCARAB_BUILD_SLOTS", os.path.join(project_root, "scarab_build_slots"))).expanduser()
SCARAB_BUILD_SLOTS_MAX = int(os.environ.get("SCI_SCARAB_BUILD_SLOTS_MAX", "4"))


def _git(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True, stderr=subprocess.PIPE).strip()


def _sync_submodules(src, dst):
    """Check dst's submodules out at its commit's shas, cloned from src's checked-out submodules (local, no
    network). Recursive. Each clone's git dir is inside dst: scarab's CMake runs `git submodule update` in the
    build container, where only dst is mounted, and a git dir outside it (a worktree's) gets its core.worktree
    rewritten to the container path."""
    if not os.path.isfile(os.path.join(dst, ".gitmodules")):
        return
    subs = []
    for line in _git(dst, "config", "-f", ".gitmodules", "--get-regexp", r"\.path$").splitlines():
        key, sub = line.split()
        if os.path.exists(os.path.join(src, sub, ".git")):
            _git(dst, "config", f"{key[:-len('.path')]}.url", os.path.join(src, sub))
            subs.append(sub)
    if subs:
        _git(dst, "-c", "protocol.file.allow=always", "submodule", "update", "--init", "-q", "--", *subs)
    for sub in subs:
        _sync_submodules(os.path.join(src, sub), os.path.join(dst, sub))


@contextmanager
def _scarab_build_slot(scarab_path: str, target_hash: str, dbg_lvl: int):
    """A local clone of scarab_path checked out at target_hash, held exclusively while building.

    Slots persist with their build trees, so a build only recompiles what differs from the slot's last commit;
    the slot needing the fewest changed files is preferred. Concurrent builds take different slots, and the
    user's own checkout is never touched."""
    root = SCARAB_BUILD_SLOTS / hashlib.sha1(os.path.realpath(scarab_path).encode()).hexdigest()[:10]
    root.mkdir(parents=True, exist_ok=True)

    def changed_files(slot):
        try:
            return len(_git(slot, "diff", "--name-only", "HEAD", target_hash).splitlines())
        except subprocess.CalledProcessError:
            return 1 << 30

    slots = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: changed_files(str(d)))
    fd = slot = None
    for d in slots:
        fd = os.open(f"{d}.lock", os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            slot = d
            break
        except BlockingIOError:
            os.close(fd)
    if slot is None and len(slots) < SCARAB_BUILD_SLOTS_MAX:
        slot = root / f"slot{len(slots)}"
        fd = os.open(f"{slot}.lock", os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not slot.exists():
            _git(scarab_path, "clone", "-q", "--no-checkout", os.path.realpath(scarab_path), str(slot))
    elif slot is None:
        slot = slots[0]
        info(f"All {len(slots)} scarab build slots are busy; waiting for {slot}", dbg_lvl)
        fd = os.open(f"{slot}.lock", os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        sha = _git(scarab_path, "rev-parse", f"{target_hash}^{{commit}}")
        _git(str(slot), "fetch", "-q", os.path.realpath(scarab_path), sha)
        _git(str(slot), "checkout", "-q", "--detach", "--force", sha)
        _sync_submodules(scarab_path, str(slot))
        info(f"Building {target_hash} in {slot}", dbg_lvl)
        yield str(slot)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _copy_atomic(src, dest) -> None:
    """Copy src to dest via a temporary file and rename, so an interrupted copy never
    leaves a truncated binary under dest and a running job's binary is never rewritten."""
    tmp = f"{dest}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _cache_bin_name(bin_name: str, build_mode: str) -> str:
    if bin_name.endswith((".opt", ".dbg")):
        return bin_name
    if bin_name.startswith("scarab_"):
        return f"{bin_name}.{build_mode}"
    return bin_name


def _interactive_binary_status(
    infra_dir: str,
    scarab_path: str,
    scarab_githash: str,
    build_mode: str,
) -> Tuple[bool, Optional[str], str, str]:
    cache_name = _cache_bin_name("scarab_current", build_mode)
    current_scarab_bin = f"{infra_dir}/scarab_builds/{cache_name}"
    repo_scarab_bin = f"{scarab_path}/src/build/{build_mode}/scarab"

    try:
        status_output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=scarab_path,
            text=True,
        )
        dirty = any(
            line for line in status_output.splitlines() if line and not line.startswith("??")
        )
    except Exception as exc:
        return False, f"could not check scarab git status: {exc}", current_scarab_bin, repo_scarab_bin

    if dirty:
        return (
            False,
            "scarab repo has tracked uncommitted changes, so current binaries may be stale",
            current_scarab_bin,
            repo_scarab_bin,
        )

    if not os.path.isfile(repo_scarab_bin):
        return (
            False,
            f"repo binary not found at {repo_scarab_bin}",
            current_scarab_bin,
            repo_scarab_bin,
        )

    if not os.path.isfile(current_scarab_bin):
        return (
            False,
            f"cached scarab_current not found at {current_scarab_bin}",
            current_scarab_bin,
            repo_scarab_bin,
        )

    try:
        result = subprocess.run(
            ["diff", current_scarab_bin, repo_scarab_bin],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception as exc:
        return (
            False,
            f"could not compare cached and repo binaries: {exc}",
            current_scarab_bin,
            repo_scarab_bin,
        )

    if result.returncode != 0:
        if result.returncode == 1:
            return (
                False,
                "cached scarab_current differs from repo binary",
                current_scarab_bin,
                repo_scarab_bin,
            )
        return (
            False,
            f"could not compare cached and repo binaries (diff exit {result.returncode})",
            current_scarab_bin,
            repo_scarab_bin,
        )

    try:
        if not os.path.islink(current_scarab_bin):
            return (
                False,
                "cached scarab_current is not a symlink to a hash-specific binary",
                current_scarab_bin,
                repo_scarab_bin,
            )
        link_target = os.readlink(current_scarab_bin)
    except OSError as exc:
        return (
            False,
            f"could not inspect cached scarab_current symlink: {exc}",
            current_scarab_bin,
            repo_scarab_bin,
        )

    if scarab_githash not in link_target:
        return (
            False,
            "cached scarab_current symlink does not match current git hash",
            current_scarab_bin,
            repo_scarab_bin,
        )

    return True, None, current_scarab_bin, repo_scarab_bin


def _warn_interactive_binary_statuses(
    infra_dir: str,
    scarab_path: str,
    scarab_githash: str,
    dbg_lvl: int,
    rebuild_hint: Optional[str] = None,
) -> None:
    for build_mode in ("opt", "dbg"):
        is_current, reason, current_scarab_bin, repo_scarab_bin = _interactive_binary_status(
            infra_dir,
            scarab_path,
            scarab_githash,
            build_mode,
        )
        if is_current:
            info(
                f"Interactive mode: up-to-date {build_mode} Scarab binary available.",
                dbg_lvl,
            )
            continue
        rebuild_note = ""
        if rebuild_hint:
            rebuild_note = (
                f" Rebuild with: {rebuild_hint} "
                f"(with `scarab_build` set to `{build_mode}` in the descriptor)."
            )
        warn(
            "Interactive mode skips rebuilding; "
            f"no up-to-date {build_mode} Scarab binary found ({reason}). "
            f"cache={current_scarab_bin}, repo={repo_scarab_bin}.{rebuild_note}",
            dbg_lvl,
        )


def confirm_kill(question: str, dbg_lvl: int = 2) -> bool:
    """Ask before killing. `sci --force` answers yes. With no terminal nothing can answer,
    so refuse rather than block: the MCP server runs one sci command at a time."""
    if os.environ.get("SCI_ASSUME_YES") == "1":
        return True
    if not sys.stdin.isatty():
        err("Refusing to prompt with no terminal attached. Re-run with --force to kill "
            "without confirmation.", dbg_lvl)
        return False
    return input(f"{question} (y/n): ").strip().lower() == 'y'


def _prompt_kill_processes_and_exit(dbg_lvl: int) -> None:
    prompt = "Uncommitted changes detected in scarab repository. Do you want to kill these processes? [y/N]: "
    response = ""
    try:
        if sys.stdin.isatty():
            response = input(prompt).strip().lower()
    except Exception:
        response = ""

    if response in {"y", "yes"}:
        warn("User chose to kill processes; exiting current job.", dbg_lvl)
    else:
        warn("Leaving processes running; exiting current job.", dbg_lvl)
    sys.exit(1)


def _build_missing_scarab_version(
    bin_name: str,
    target_hash: str,
    user: str,
    scarab_path: str,
    scarab_build: Optional[str],
    docker_home: str,
    docker_prefix: str,
    infra_dir: str,
    dbg_lvl: int,
    in_pin=(),
) -> None:
    build_mode = scarab_build if scarab_build else "opt"
    warn(
        f"Missing {bin_name}; building {target_hash} ({build_mode}) in a build slot and caching it.",
        dbg_lvl,
    )
    try:
        with _scarab_build_slot(scarab_path, target_hash, dbg_lvl) as slot:
            build_scarab_binary(
                user,
                slot,
                build_mode,
                docker_home,
                docker_prefix,
                infra_dir,
                dbg_lvl=dbg_lvl,
                stream_build=True,
                in_pin=in_pin,
            )
            built_bin = Path(slot) / "src" / "build" / build_mode / "scarab"
            if not built_bin.is_file():
                raise RuntimeError(f"Expected scarab binary at {built_bin} after build.")
            cache_name = _cache_bin_name(bin_name, build_mode)
            dest = Path(infra_dir) / "scarab_builds" / cache_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            _copy_atomic(built_bin, dest)
            info(f"Cached new scarab binary at {dest}", dbg_lvl)
            
            built_pin_exec = Path(slot) / "src" / "pin" / "pin_exec" / "obj-intel64" / "pin_exec.so"
            if built_pin_exec.is_file():
                pin_cache_name = _cache_bin_name(f"pin_exec_{bin_name}", build_mode)
                pin_dest = Path(infra_dir) / "scarab_builds" / pin_cache_name
                _copy_atomic(built_pin_exec, pin_dest)
            info(f"Cached new pin_exec binary at {pin_dest}", dbg_lvl)
            _cache_in_pin_tools(slot, infra_dir, in_pin, bin_name, dbg_lvl)
    except subprocess.CalledProcessError as exc:
        err(
            f"Failed to check out {target_hash} in a scarab build slot: {exc.stderr or exc.stdout or exc}",
            dbg_lvl,
        )
        raise RuntimeError(f"Unable to check out {target_hash} in a scarab build slot") from exc
    except Exception:
        raise

# Wrapper function that handles rebuilding scarab if needed, and caching
SCARAB_BUILDS_MAX_AGE_DAYS = int(os.environ.get("SCI_BUILDS_MAX_AGE_DAYS", "30"))


def prune_scarab_builds(infra_dir, max_age_days=None, dbg_lvl=1, dry_run=False):
    """Drop cached binaries nobody has used in max_age_days.

    The cache is keyed on the scarab git hash, so every commit -- and every
    amend during a review cycle -- mints another ~124MB entry that nothing ever
    removes. One checkout reached 81GB in 650 binaries, inside the directory
    that is also the docker build context.

    Age is taken from mtime, which _touch_cache_hit() refreshes on reuse, so the
    window means "unused for N days" rather than "built N days ago" -- a
    long-lived baseline binary that gets reused stays. scarab_current* and
    whatever they resolve to are kept whatever their age: the portable and avx
    links legitimately point at builds many months old.
    """
    if max_age_days is None:
        max_age_days = SCARAB_BUILDS_MAX_AGE_DAYS
    if max_age_days <= 0:
        return 0, 0

    cache_dir = Path(infra_dir) / "scarab_builds"
    if not cache_dir.is_dir():
        return 0, 0

    keep = set()
    for link in cache_dir.glob("scarab_current*"):
        keep.add(link.name)
        try:
            keep.add(link.resolve().name)
        except OSError:
            pass

    cutoff = time.time() - max_age_days * 86400
    freed = count = 0
    for entry in cache_dir.iterdir():
        if entry.name in keep or not entry.is_file() or entry.is_symlink():
            continue
        try:
            st = entry.stat()
            if st.st_mtime >= cutoff:
                continue
            if not dry_run:
                entry.unlink()
        except OSError as exc:
            # Housekeeping must never fail a build.
            warn(f"Could not prune {entry.name}: {exc}", dbg_lvl)
            continue
        freed += st.st_size
        count += 1

    if count:
        note(f"{'Would prune' if dry_run else 'Pruned'} {count} cached scarab binaries "
             f"unused for {max_age_days}+ days ({freed / 1e9:.1f} GB)", dbg_lvl)
    return count, freed


def _touch_cache_hit(path, dbg_lvl=1):
    """Mark a cached binary as used, so prune_scarab_builds() spares it."""
    try:
        os.utime(path, None)
    except OSError as exc:
        info(f"Could not refresh mtime on {path}: {exc}", dbg_lvl)


def rebuild_scarab(infra_dir, scarab_path, user, docker_home, docker_prefix, scarab_githash, scarab_build, stream_build=False, dbg_lvl=1,
                   in_pin=()):
    build_mode = scarab_build if scarab_build else "opt"
    current_cache_name = _cache_bin_name("scarab_current", build_mode)
    current_scarab_bin = f"{infra_dir}/scarab_builds/{current_cache_name}"
    force_rebuild = False
    rebuild_reasons = []
    try:
        status_output = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=scarab_path,
            text=True,
        )
        dirty = any(
            line for line in status_output.splitlines() if line and not line.startswith("??")
        )
        if dirty:
            info("Scarab repo has uncommitted changes; rebuilding.", dbg_lvl)
            force_rebuild = True
            rebuild_reasons.append("scarab repo has uncommitted changes")
    except Exception as exc:
        warn(f"Unable to check scarab git status: {exc}; rebuilding.", dbg_lvl)
        force_rebuild = True
        rebuild_reasons.append("unable to check scarab git status")


    # Suitable binary found
    if os.path.isfile(current_scarab_bin) and not force_rebuild:
        scarab_bin = f"{scarab_path}/src/build/{build_mode}/scarab"
        if os.path.isfile(scarab_bin):
            try:
                result = subprocess.run(
                    ["diff", current_scarab_bin, scarab_bin],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                diff_matches = result.returncode == 0

                hash_tag_matches = True
                try:
                    if os.path.islink(current_scarab_bin):
                        link_target = os.readlink(current_scarab_bin)
                        hash_tag_matches = scarab_githash in link_target
                    else:
                        hash_tag_matches = False
                except OSError:
                    hash_tag_matches = False

                # the in_pin tools are only rebuilt by builds that asked for them
                built_tools = [f"{scarab_path}/src/pin/pin_exec/{IN_PIN_TOOLS[t]}/pin_exec.so" for t in in_pin]
                in_pin_ok = all(os.path.isfile(t) and os.path.getmtime(t) >= os.path.getmtime(scarab_bin)
                                for t in built_tools)
                if diff_matches and hash_tag_matches and in_pin_ok:
                    print("Found recent Scarab binary, no build required")
                    _touch_cache_hit(current_scarab_bin, dbg_lvl)
                    prune_scarab_builds(infra_dir, dbg_lvl=dbg_lvl)
                    return
                if not in_pin_ok:
                    rebuild_reasons.append("a scarab_in_pin configuration needs the in_pin tool rebuilt")
                if result.returncode == 1 or not hash_tag_matches:
                    info("Cached scarab_current differs from repo binary; rebuilding.", dbg_lvl)
                    if result.returncode == 1:
                        rebuild_reasons.append("cached scarab_current differs from repo binary")
                    if not hash_tag_matches:
                        rebuild_reasons.append("cached scarab_current symlink does not match current git hash")
                elif result.returncode != 0:
                    warn(
                        f"Could not compare cached vs repo scarab binary (diff exit {result.returncode}); rebuilding.",
                        dbg_lvl,
                    )
                    rebuild_reasons.append(f"could not compare cached vs repo binary (diff exit {result.returncode})")
            except Exception as exc:
                warn(f"Could not compare cached vs repo scarab binary: {exc}; rebuilding.", dbg_lvl)
                rebuild_reasons.append(f"could not compare cached vs repo binary: {exc}")
        else:
            warn(f"Scarab repo binary not found at {scarab_bin}; rebuilding.", dbg_lvl)
            rebuild_reasons.append(f"scarab repo binary not found at {scarab_bin}")
    elif not os.path.isfile(current_scarab_bin):
        rebuild_reasons.append("no cached scarab_current for this build mode")

    if rebuild_reasons:
        note("Rebuild reason(s): " + "; ".join(dict.fromkeys(rebuild_reasons)), dbg_lvl)
    print("Rebuilding Scarab binary...")
    scarab_bin = f"{scarab_path}/src/build/{build_mode}/scarab"

    # Build and copy to cache
    try:
        build_scarab_binary(
            user,
            scarab_path,
            build_mode,
            docker_home,
            docker_prefix,
            infra_dir,
            dbg_lvl=dbg_lvl,
            stream_build=stream_build,
            in_pin=in_pin,
        )

        if not os.path.isfile(scarab_bin):
            err("Scarab not found after building", dbg_lvl)
            raise RuntimeError(f"Scarab binary not found at {scarab_bin} after build!")

        # A dirty tree's binary is not the commit's binary, but HEAD's hash says it is.
        # Tag it so it can never be reused later as that commit: the "-dirty" suffix
        # does not match the hash pattern descriptors resolve binaries by.
        cache_tag = scarab_githash
        if not _scarab_repo_clean(scarab_path):
            cache_tag = f"{scarab_githash}-dirty"
            warn(
                f"Scarab repo has uncommitted changes; caching as scarab_{cache_tag}, "
                f"not scarab_{scarab_githash}. Commit first to mint a hash-pinned binary.",
                dbg_lvl,
            )

        # Name with git hash, with index for different iterations
        build_differs = False
        try:
            info(f"diff {current_scarab_bin} {scarab_bin}", dbg_lvl)
            subprocess.check_output(f"diff {current_scarab_bin} {scarab_bin}", shell=True, text=True)
        except subprocess.CalledProcessError:
            info("Caught exception caused by difference between cached current binary and build result", dbg_lvl)
            build_differs = True
        except FileNotFoundError:
            build_differs = True

        def githash_candidates():
            try:
                scarab_binaries = os.listdir(f"{infra_dir}/scarab_builds")
            except OSError:
                scarab_binaries = []
            pattern = re.compile(rf"^scarab_{cache_tag}(?:_(\d+))?\.{build_mode}$")
            candidates = []
            indices = []
            for name in scarab_binaries:
                match = pattern.match(name)
                if not match:
                    continue
                candidates.append(name)
                if match.group(1) is not None:
                    indices.append(int(match.group(1)))
            return candidates, indices

        if not build_differs:
            info(f"Current scarab binary is the same as the cached version. Not updating cache.", dbg_lvl)

            current_path = Path(current_scarab_bin)
            if current_path.exists() and not current_path.is_symlink():
                # Ensure scarab_current is a symlink to a hash-specific binary for traceability.
                current_githash_binaries, current_indicies = githash_candidates()
                if current_githash_binaries == []:
                    githash_name = _cache_bin_name(f"scarab_{cache_tag}_0", build_mode)
                    githash_scarab_bin = f"{infra_dir}/scarab_builds/{githash_name}"
                    _copy_atomic(scarab_bin, githash_scarab_bin)
                    pin_exec_src = f"{scarab_path}/src/pin/pin_exec/obj-intel64/pin_exec.so"
                    if os.path.isfile(pin_exec_src):
                        pin_cache_name = _cache_bin_name(f"pin_exec_scarab_{cache_tag}_0", build_mode)
                        _copy_atomic(pin_exec_src, f"{infra_dir}/scarab_builds/{pin_cache_name}")
                elif not current_indicies:
                    githash_name = _cache_bin_name(f"scarab_{cache_tag}", build_mode)
                    githash_scarab_bin = f"{infra_dir}/scarab_builds/{githash_name}"
                else:
                    githash_name = _cache_bin_name(
                        f"scarab_{cache_tag}_{max(current_indicies)}",
                        build_mode,
                    )
                    githash_scarab_bin = f"{infra_dir}/scarab_builds/{githash_name}"

                current_path.unlink()
                current_path.symlink_to(Path(githash_scarab_bin).name)
                
                pin_current_name = _cache_bin_name("pin_exec_scarab_current", build_mode)
                pin_current_path = Path(f"{infra_dir}/scarab_builds/{pin_current_name}")
                pin_githash_name = githash_name.replace("scarab_", "pin_exec_scarab_", 1)
                if Path(f"{infra_dir}/scarab_builds/{pin_githash_name}").exists():
                    if pin_current_path.exists() or pin_current_path.is_symlink():
                        pin_current_path.unlink()
                    pin_current_path.symlink_to(pin_githash_name)
        else:
            info(f"Current scarab binary differs from cached version. Updating cache...", dbg_lvl)

            # Figure out index for binary. Order is _0 _1, _2, ...
            # Find all existing binaries with the githash
            current_githash_binaries, current_indicies = githash_candidates()

            print("Binaries matching current githash:", current_githash_binaries)

            # If none exist, put it without index. Otherwise, add postfix index
            if current_githash_binaries == []:
                info(f"No binaries with hash {scarab_githash} exist. Creating version 0...", dbg_lvl)
                githash_name = _cache_bin_name(f"scarab_{cache_tag}_0", build_mode)
                githash_scarab_bin = f"{infra_dir}/scarab_builds/{githash_name}"
            else:
                print("Versions matching current githash:", current_githash_binaries)
                next_index = max(current_indicies) + 1 if current_indicies else 1
                print("New index:", next_index)
                githash_name = _cache_bin_name(f"scarab_{cache_tag}_{next_index}", build_mode)
                githash_scarab_bin = f"{infra_dir}/scarab_builds/{githash_name}"

            info(f"Copying scarab binary for {githash_scarab_bin} to cache", dbg_lvl)
            _copy_atomic(scarab_bin, githash_scarab_bin)
            pin_exec_src = f"{scarab_path}/src/pin/pin_exec/obj-intel64/pin_exec.so"
            if os.path.isfile(pin_exec_src):
                pin_cache = githash_name.replace("scarab_", "pin_exec_scarab_", 1)
                _copy_atomic(pin_exec_src, f"{infra_dir}/scarab_builds/{pin_cache}")
            _cache_in_pin_tools(scarab_path, infra_dir, in_pin, githash_name, dbg_lvl)
            current_path = Path(current_scarab_bin)
            if current_path.exists() or current_path.is_symlink():
                current_path.unlink()
            # Keep scarab_current as a symlink to the hash-specific binary for traceability.
            current_path.symlink_to(Path(githash_scarab_bin).name)
            
            pin_current_name = _cache_bin_name("pin_exec_scarab_current", build_mode)
            pin_current_path = Path(f"{infra_dir}/scarab_builds/{pin_current_name}")
            pin_githash_name = githash_name.replace("scarab_", "pin_exec_scarab_", 1)
            if Path(f"{infra_dir}/scarab_builds/{pin_githash_name}").exists():
                if pin_current_path.exists() or pin_current_path.is_symlink():
                    pin_current_path.unlink()
                pin_current_path.symlink_to(pin_githash_name)

        _cache_in_pin_tools(scarab_path, infra_dir, in_pin, "scarab_current", dbg_lvl)

    except Exception as e:
        err(f"Scarab build failed! {str(e)}", dbg_lvl)
        raise e

    # Check for suitable current binary in cache after build
    if not os.path.isfile(current_scarab_bin):
        err(f"Scarab binary for current hash not found in cache after building", dbg_lvl)
        exit(1)

    prune_scarab_builds(infra_dir, dbg_lvl=dbg_lvl)
    print("Scarab build successful!")

# copy_scarab deprecated
# new API prepare_simulation
# Copies specified scarab binary, parameters, and launch scripts
# Inputs:   user        - username
#           scarab_path - Path to the scarab repository on host
#           docker_home - Path to the directory on host to be mount to the docker container home
#           experiment_name - Name of the current experiment
#           architecture - Architecture name
#
# Outputs:  scarab githash
def prepare_simulation(user, scarab_path, scarab_build, docker_home, experiment_name, architecture, docker_prefix_list, infra_dir, scarab_binaries, interactive_shell=False, dbg_lvl=1, stream_build=False, rebuild_hint=None,
                       in_pin=()):
    # prepare docker images
    image_tag_list = []
    try:
        for docker_prefix in docker_prefix_list:
            image_tag = image_tag_for(docker_prefix, infra_dir)
            image_tag_list.append(image_tag)
            prepare_docker_image(docker_prefix, image_tag, dbg_lvl)
    except subprocess.CalledProcessError as e:
        info(f"Docker image preparation failed: {e.stderr if isinstance(e.stderr, str) else e.stderr.decode() if e.stderr else str(e)}", dbg_lvl)
        raise e
    except Exception as e:
        info(f"Unexpected error during docker image preparation: {str(e)}", dbg_lvl)
        raise e

    try:
        scarab_githash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=scarab_path).decode("utf-8").strip()
    except Exception as e:
        err(f"Could not get scarab githash: {str(e)}", dbg_lvl)
        raise e

    info(f"Current scarab git hash: {scarab_githash}", dbg_lvl)

    if not os.path.exists(f"{infra_dir}/scarab_builds"):
        os.system(f"mkdir -p {infra_dir}/scarab_builds")

    ## Copy required scarab files into the experiment folder
    docker_prefix = docker_prefix_list[0]
    docker_container_name = None
    try:
        local_uid = os.getuid()
        local_gid = os.getgid()

        experiment_dir = f"{docker_home}/simulations/{experiment_name}"
        os.system(f"mkdir -p {experiment_dir}/logs/")
        dest_scarab_bin = f"{experiment_dir}/scarab/src/scarab"
        build_mode = scarab_build if scarab_build else "opt"

        binary_pattern = re.compile(
            r"^scarab_([0-9a-fA-F]+)(?:_(\d+))?(?:\.(opt-avx|opt-nolto|opt|dbg))?$"
        )

        # Make sure each requested scarab binary is present; build from git hash if missing
        for bin_name in scarab_binaries:
            # Current will build if not present
            if bin_name == "scarab_current":
                continue

            cache_name = _cache_bin_name(bin_name, build_mode)
            scarab_ver = f"{infra_dir}/scarab_builds/{cache_name}"
            cached_tools = [f"{infra_dir}/scarab_builds/{tool}_{bin_name}" for tool in in_pin]
            if os.path.isfile(scarab_ver) and all(os.path.isfile(t) for t in cached_tools):
                info(f"Scarab binary named {bin_name} found in cache!", dbg_lvl)
                continue

            match = binary_pattern.match(bin_name)
            if not match:
                err(
                    f"Scarab binary named {bin_name} not found in cache and the name does not include a git hash. "
                    "Build it manually or rename to 'scarab_<githash>[_index]'.",
                    dbg_lvl,
                )
                raise RuntimeError(f"Missing scarab binary {bin_name}")

            target_hash = match.group(1)
            warn(f"Missing Scarab binary with git version {target_hash}. Building...", dbg_lvl)
            _build_missing_scarab_version(
                bin_name,
                target_hash,
                user,
                scarab_path,
                scarab_build,
                docker_home,
                docker_prefix,
                infra_dir,
                dbg_lvl,
                in_pin=in_pin,
            )
            note(f"Scarab version {target_hash} built successfully!", dbg_lvl)

        if interactive_shell:
            _warn_interactive_binary_statuses(
                infra_dir,
                scarab_path,
                scarab_githash,
                dbg_lvl,
                rebuild_hint=rebuild_hint,
            )

        if "scarab_current" in scarab_binaries:
            # Interactive shells should not force a rebuild just to open the environment.
            current_cache_name = _cache_bin_name("scarab_current", build_mode)
            current_scarab_bin = f"{infra_dir}/scarab_builds/{current_cache_name}"
            repo_scarab_bin = f"{scarab_path}/src/build/{build_mode}/scarab"
            if interactive_shell:
                if os.path.isfile(current_scarab_bin):
                    info(
                        f"Using cached Scarab binary for interactive mode: {current_scarab_bin}",
                        dbg_lvl,
                    )
                elif os.path.isfile(repo_scarab_bin):
                    _copy_atomic(repo_scarab_bin, current_scarab_bin)
                    info(
                        "Interactive mode: reused existing Scarab repo binary without rebuilding.",
                        dbg_lvl,
                    )
                else:
                    warn(
                        "Interactive mode requested, but no cached or repo Scarab binary exists; "
                        "continuing without rebuilding.",
                        dbg_lvl,
                    )
            else:
                # Only rebuild/current-state validate when the descriptor actually uses scarab_current.
                rebuild_scarab(
                    infra_dir,
                    scarab_path,
                    user,
                    docker_home,
                    docker_prefix,
                    scarab_githash,
                    scarab_build,
                    stream_build=stream_build,
                    dbg_lvl=dbg_lvl,
                    in_pin=in_pin,
                )

        # Copy architectural params to scarab/src
        arch_params = f"{scarab_path}/src/PARAMS.{architecture}"
        os.system(f"mkdir -p {experiment_dir}/scarab/src/")
        # Copy pin_exec.so to scarab/src/pin/pin_exec/obj-intel64/pin_exec.so
        pin_exec_so = f"{scarab_path}/src/pin/pin_exec/obj-intel64/pin_exec.so"
        os.system(f"mkdir -p {experiment_dir}/scarab/src/pin/pin_exec/obj-intel64/")

        # Copy from cache all required scarab binaries
        for bin_name in scarab_binaries:
            cache_name = _cache_bin_name(bin_name, build_mode)
            scarab_ver = f"{infra_dir}/scarab_builds/{cache_name}"
            dest_dir = Path(experiment_dir) / "scarab" / "src"
            dest_dir.mkdir(parents=True, exist_ok=True)
            if not os.path.isfile(scarab_ver):
                if interactive_shell and bin_name == "scarab_current":
                    warn(
                        f"Skipping missing interactive Scarab binary: {scarab_ver}",
                        dbg_lvl,
                    )
                    continue
                raise FileNotFoundError(f"Required Scarab binary not found: {scarab_ver}")
            dest_plain = dest_dir / bin_name
            if bin_name.endswith((".opt", ".dbg")):
                dest_mode = dest_plain
            else:
                dest_mode = dest_dir / f"{bin_name}.{build_mode}"
            try:
                _copy_atomic(scarab_ver, dest_plain)
            except Exception:
                os.system(f"cp {scarab_ver} {dest_plain}")
            if dest_mode != dest_plain:
                try:
                    _copy_atomic(scarab_ver, dest_mode)
                except Exception:
                    os.system(f"cp {scarab_ver} {dest_mode}")

            pin_cache_name = _cache_bin_name(f"pin_exec_{bin_name}", build_mode)
            pin_cached = f"{infra_dir}/scarab_builds/{pin_cache_name}"
            if not os.path.isfile(pin_cached):
                raise FileNotFoundError(f"pin_exec for {bin_name} not found in scarab_builds")
            pin_obj_dir = dest_dir / "pin" / "pin_exec" / "obj-intel64"
            pin_obj_dir.mkdir(parents=True, exist_ok=True)
            pin_dest = pin_obj_dir / f"pin_exec_{bin_name}.so"
            for tool in IN_PIN_TOOLS:
                in_pin_cached = Path(infra_dir) / "scarab_builds" / f"{tool}_{bin_name}"
                if in_pin_cached.is_file():
                    _copy_atomic(in_pin_cached, pin_obj_dir / f"{tool}_{bin_name}.so")

            pin_src = pin_cached
            try:
                _copy_atomic(pin_src, pin_dest)
            except Exception:
                os.system(f"cp {pin_src} {pin_dest}")

        os.system(f"cp {arch_params} {experiment_dir}/scarab/src")

        # Export hash-specific PARAMS so each scarab binary can use matching defaults.
        for bin_name in scarab_binaries:
            match = binary_pattern.match(bin_name)
            if not match:
                continue
            target_hash = match.group(1)
            params_target = f"{experiment_dir}/scarab/src/PARAMS.{architecture}.{target_hash}"
            if os.path.isfile(params_target):
                continue
            try:
                params_blob = subprocess.check_output(
                    ["git", "show", f"{target_hash}:src/PARAMS.{architecture}"],
                    cwd=scarab_path,
                )
            except Exception as exc:
                warn(
                    f"Unable to load PARAMS.{architecture} for scarab {target_hash}: {exc}",
                    dbg_lvl,
                )
                continue
            with open(params_target, "wb") as handle:
                handle.write(params_blob)

        # Export each hash's launcher too: it changes with the binary (e.g. --scarab_in_pin), and the working
        # tree's copy below may be from another commit.
        for bin_name in scarab_binaries:
            match = binary_pattern.match(bin_name)
            if not match:
                continue
            target_hash = match.group(1)
            bin_target = Path(experiment_dir) / "scarab" / f"bin.{target_hash}"
            if bin_target.is_dir():
                continue
            try:
                archive = subprocess.check_output(
                    ["git", "archive", target_hash, "bin/scarab_launch.py", "bin/scarab_globals"], cwd=scarab_path)
                bin_target.mkdir(parents=True)
                subprocess.run(["tar", "-x", "--strip-components=1", "-C", str(bin_target)], input=archive, check=True)
            except Exception as exc:
                warn(f"Unable to export the launcher for scarab {target_hash}: {exc}", dbg_lvl)

        # Required for non mode 4. Copy launch scripts from the docker container's scarab repo.
        # NOTE: Could cause issues if a copied version of scarab is incompatible with the version of
        # the launch scripts in the docker container's repo
        os.system(f"mkdir -p {experiment_dir}/scarab/bin/scarab_globals")
        os.system(f"cp {scarab_path}/bin/scarab_launch.py  {experiment_dir}/scarab/bin/scarab_launch.py ")
        os.system(f"cp {scarab_path}/bin/scarab_globals/*  {experiment_dir}/scarab/bin/scarab_globals/ ")

        return scarab_githash, image_tag_list
    except subprocess.CalledProcessError as e:
        if docker_container_name:
            try:
                subprocess.run(["docker", "rm", "-f", docker_container_name], check=True)
                info(f"Removed container: {docker_container_name}", dbg_lvl)
            except subprocess.CalledProcessError:
                info(f"Could not remove container: {docker_container_name}", dbg_lvl)

        info(f"Scarab build failed: {e.stderr if isinstance(e.stderr, str) else e.stderr.decode() if e.stderr else str(e)}", dbg_lvl)
        raise e
    except Exception as e:
        if docker_container_name:
            try:
                subprocess.run(["docker", "rm", "-f", docker_container_name], check=True)
                info(f"Removed container: {docker_container_name}", dbg_lvl)
            except subprocess.CalledProcessError:
                info(f"Could not remove container: {docker_container_name}", dbg_lvl)
        info(f"Unexpected error during scarab build: {str(e)}", dbg_lvl)

        raise e

def finish_simulation(user, docker_home, descriptor_path, root_dir, experiment_name, image_tag_list, slurm_ids = None, dont_collect = False, slurm_options=""):
    experiment_dir = f"{root_dir}/simulations/{experiment_name}"
    # clean up docker images only when no container is running on top of the image (the other user may be using it)
    # ignore the exception to ignore the rmi failure due to existing containers
    images = ' '.join(image_tag_list)
    clean_cmd = f"scripts/docker_cleaner.py --images {images}"
    if slurm_ids:
        sbatch_cmd = f"sbatch --no-requeue{slurm_options} --nodelist=bohr3 --dependency=afterany:{','.join(slurm_ids)} -o {experiment_dir}/logs/stat_collection_job_%j.out "
        clean_cmd = sbatch_cmd + clean_cmd
    if not use_apptainer():  # apptainer has no docker images to clean up
        print(clean_cmd)
        os.system(clean_cmd)

    if dont_collect:
        return

    descriptor_abs = os.path.abspath(descriptor_path)
    stats_output = os.path.join(experiment_dir, "collected_stats.csv")
    stat_script = os.path.join(project_root, "scarab_stats", "stat_collector.py")

    conda_cmd = os.environ.get("CONDA_EXE")
    if conda_cmd:
        conda_cmd = str(Path(conda_cmd).expanduser())
    else:
        user_conda = Path.home() / "miniconda3" / "bin" / "conda"
        if user_conda.exists():
            conda_cmd = str(user_conda)
        else:
            conda_cmd = shutil.which("conda")
    python_executable = sys.executable
    env_python = None
    if conda_cmd:
        try:
            output = subprocess.check_output(
                [conda_cmd, "env", "list", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            data = json.loads(output or "{}")
            for env in data.get("envs", []):
                if Path(env).name == DEFAULT_CONDA_ENV:
                    candidate = Path(env) / "bin" / "python"
                    if candidate.exists():
                        env_python = str(candidate)
                        break
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
            env_python = None

    tmp_dir = os.environ.get("TMPDIR")
    if not tmp_dir or not os.path.isdir(tmp_dir):
        tmp_dir = os.path.join(experiment_dir, "tmp")
        os.makedirs(tmp_dir, exist_ok=True)

    if env_python:
        stat_runner_parts = [env_python, stat_script]
    elif conda_cmd:
        stat_runner_parts = [
            conda_cmd,
            "run",
            "-n",
            DEFAULT_CONDA_ENV,
            "python",
            stat_script,
        ]
    else:
        stat_runner_parts = [python_executable, stat_script]

    repo_pythonpath_entries = [project_root]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        repo_pythonpath_entries.append(existing_pythonpath)
    repo_pythonpath = os.pathsep.join(repo_pythonpath_entries)

    collect_parts = [
        "env",
        f"TMPDIR={tmp_dir}",
        f"PYTHONPATH={repo_pythonpath}",
    ] + stat_runner_parts + [
        "-d",
        descriptor_abs,
        "-o",
        stats_output,
        "--postprocess",
        "--skip-incomplete",
    ]
    collect_stats_cmd = shlex.join(collect_parts)

    if slurm_ids:
        # afterok will not run if jobs fail. afterany used with stat_collector's error checking
        log_path = os.path.join(experiment_dir, "logs", "stat_collection_job_%j.out")
        sbatch_cmd = (
            f"sbatch --no-requeue{slurm_options} --dependency=afterany:{','.join(slurm_ids)} "
            f"-o {shlex.quote(log_path)} --wrap={shlex.quote(collect_stats_cmd)}"
        )
        collect_stats_cmd = sbatch_cmd

    os.system(collect_stats_cmd)

# Generate command to do a single run of scarab
def generate_single_scarab_run_command(user, workload_home, experiment, config_key, config,
                                       mode, seg_size, arch, scarab_binary, cluster_id,
                                       warmup, trace_warmup, trace_type, trace_file,
                                       env_vars, bincmd, client_bincmd, scarab_in_pin=False, pinball=False):

    if mode == "memtrace":
        command = f"run_memtrace_single_simpoint.sh \\\"{workload_home}\\\" \\\"/home/{user}/simulations/{experiment}/{config_key}\\\" \\\"{config}\\\" \\\"{seg_size}\\\" \\\"{arch}\\\" \\\"{warmup}\\\" \\\"{trace_warmup}\\\" \\\"{trace_type}\\\" /home/{user}/simulations/{experiment}/scarab {cluster_id} {trace_file} {scarab_binary}"
    elif mode == "pt":
        command = f"run_pt_single_simpoint.sh \\\"{workload_home}\\\" \\\"/home/{user}/simulations/{experiment}/{config_key}\\\" \\\"{config}\\\" \\\"{arch}\\\" \\\"{warmup}\\\" /home/{user}/simulations/{experiment}/scarab {scarab_binary} {seg_size} {trace_warmup}"
    elif mode == "exec" and pinball:
        exp_home = f"/home/{user}/simulations/{experiment}"
        command = f"run_pinball_single_simpoint.sh \\\"{workload_home}\\\" \\\"{exp_home}/{config_key}\\\" \\\"{config}\\\" \\\"{seg_size}\\\" \\\"{arch}\\\" \\\"{warmup}\\\" {exp_home}/scarab {cluster_id} {scarab_binary}"
    elif mode == "exec":
        env_vars_safe = env_vars if env_vars else ""
        if scarab_in_pin:  # run_exec_single_simpoint.sh: scarab inside the PIN tool
            env_vars_safe = f"{env_vars_safe} SCARAB_IN_PIN=1".strip()
        client_bincmd_safe = client_bincmd if client_bincmd else ""
        command = (
            "run_exec_single_simpoint.sh "
            f"\\\"{workload_home}\\\" "                      # $1 WORKLOAD_HOME
            f"\\\"/home/{user}/simulations/{experiment}/{config_key}\\\" "  # $2 SCENARIO
            f"\\\"{config}\\\" "                             # $3 SCARABPARAMS
            f"\\\"{seg_size}\\\" "                           # $4 SEGSIZE
            f"\\\"{arch}\\\" "                               # $5 SCARABARCH
            f"\\\"{warmup}\\\" "                             # $6 WARMUP
            f"\\\"/home/{user}/simulations/{experiment}/scarab\\\" "  # $7 SCARABHOME
            f"\\\"{cluster_id}\\\" "                         # $8 SEGMENT_ID
            f"\\\"{env_vars_safe}\\\" "                      # $9 ENVVAR
            f"\\\"{bincmd}\\\" "                             # $10 BINCMD (stay as one arg)
            f"\\\"{client_bincmd_safe}\\\" "                 # $11 CLIENT_BINCMD
            f"\\\"{scarab_binary}\\\""                       # $12 SCARAB_BIN
        )
    else:
        command = ""

    return command

# write_docker_command_to_file_run_by_root() used to live here. It was unused
# (no caller anywhere in the tree) and, unlike write_docker_command_to_file()
# below, it never invoked root_entrypoint.sh -- so with the scripts now coming
# from the bind mount it could not have worked. Removed rather than carried
# along as a broken code path.

def write_docker_command_to_file(user, local_uid, local_gid, workload, workload_home, experiment_name,
                                 docker_prefix, docker_container_name, traces_dir,
                                 docker_home, config_key, config, scarab_mode, scarab_binary,
                                 seg_size, architecture, cluster_id, warmup, trace_warmup, trace_type,
                                 trace_file, env_vars, bincmd, client_bincmd, filename, infra_dir, application_dir, slurm=False,
                                 perf_stat=False, scarab_in_pin=False, perf_record=False, pinball=False):
    try:
        scarab_cmd = generate_single_scarab_run_command(user, workload_home, experiment_name, config_key, config,
                                                        scarab_mode, seg_size, architecture, scarab_binary, cluster_id,
                                                        warmup, trace_warmup, trace_type, trace_file, env_vars, bincmd, client_bincmd,
                                                        scarab_in_pin=scarab_in_pin, pinball=pinball)
        # Descriptor "perf_stat": true (or "topdown") makes a run fail when perf cannot count host instructions
        # on its node, instead of running unmeasured.
        if perf_stat:
            scarab_cmd = f"REQUIRE_PERF_STAT=1 {scarab_cmd}"
        if perf_stat == "topdown":
            scarab_cmd = f"PERF_STAT_TOPDOWN=1 {scarab_cmd}"
        if perf_record:  # "callgraph" also records call stacks (DWARF); "instructions" samples instructions:u with them
            scarab_cmd = f"PERF_RECORD={perf_record if perf_record in ('callgraph', 'instructions') else 1} {scarab_cmd}"
        with open(filename, "w") as f:
            f.write("#!/bin/bash\n")
            f.write(f"echo \"Running {config_key} {workload_home} {cluster_id} {scarab_mode}\"\n")
            f.write(f"echo \"Simulation mode: {scarab_mode}\"\n")
            f.write(f"echo \"Script name: {filename}\"\n")
            f.write("echo \"Running on $(uname -n)\"\n")
            if use_apptainer():
                exe, sif, setup = apptainer_exec_prefix(docker_prefix)
                setup = setup.replace("$", "\\$")  # expand $PATH inside the container, not in the job shell
                app_bind = f" --bind {application_dir}:/tmp_home/application:ro" if application_dir not in ("", ".") else ""
                # Same markers as the docker path, so --status reads the log the same way.
                f.write(f"echo \"BEGIN prepare_docker_image\"\n[ -f {sif} ] || {{ echo \"FAILED prepare_docker_image: {sif} not found\"; exit 1; }}\necho \"END prepare_docker_image\"\n")
                f.write(f"RC=0\n{exe} --home {docker_home}:/home/{user} --bind {traces_dir}:/simpoint_traces:ro "
                        f"--bind {infra_dir}:{INFRA_MOUNT_TARGET}:ro{app_bind} "
                        f"--env APP_GROUPNAME={docker_prefix},APPNAME={workload},username={user} {sif} "
                        f"/bin/bash -c \"{setup} && cd /home/{user} && {scarab_cmd}\" "
                        f"|| {{ echo \"Scarab error detected\"; RC=1; }}\n")
                f.write(f"echo \"Completed Simulation\"\nsync {docker_home}/simulations/{experiment_name}/logs || true\nexit $RC\n")
                return
            app_mount = ""
            if scarab_mode == "exec": 
                app_mount = f"--mount type=bind,source={application_dir},target=/tmp_home/application,readonly=true"
            f.write(f"CONTAINER_NAME={docker_container_name}\n")
            f.write("cleanup_container() {\n")
            f.write("    docker rm -f \"$CONTAINER_NAME\" >/dev/null 2>&1 || true\n")
            f.write("}\n")
            f.write("trap cleanup_container EXIT INT TERM HUP\n")
            f.write(f"cd {infra_dir}\n")
            # Every step below is checked: an unstarted container used to leave the
            # script exiting 0, so Slurm recorded COMPLETED for a sim that never ran.
            f.write(f"if ! python -m scripts.prepare_docker_image --docker-prefix {docker_prefix}; then\n")
            f.write(f"    echo \"ERROR: prepare_docker_image failed for {docker_prefix}\"\n")
            f.write("    exit 1\n")
            f.write("fi\n")
            f.write(f"cd -\n")
            # -e ASAN_OPTIONS passes the job's value through (unset stays unset), e.g. for dbg runs in CI.
            if slurm:
                f.write("SLURM_CGROUP=$(cat /proc/self/cgroup | cut -d: -f3 | head -n 1)\n")
                f.write("echo $SLURM_CGROUP\n")
                f.write(f"docker run --privileged\
                --cgroup-parent $SLURM_CGROUP \
                --cgroupns=host \
                -e user_id={local_uid} \
                -e group_id={local_gid} \
                -e username={user} \
                -e HOME=/home/{user} \
                -e APP_GROUPNAME={docker_prefix} \
                -e APPNAME={workload} \
                -e ASAN_OPTIONS \
                -dit \
                --rm \
                --name $CONTAINER_NAME \
                --mount type=bind,source={traces_dir},target=/simpoint_traces,readonly=true \
                --mount type=bind,source={docker_home},target=/home/{user},readonly=false \
                {app_mount} \
                --mount {infra_mount_arg(infra_dir)} \
                {image_tag_for(docker_prefix, infra_dir)} \
                /bin/bash\n")
            else:
                f.write(f"docker run --privileged\
                -e user_id={local_uid} \
                -e group_id={local_gid} \
                -e username={user} \
                -e HOME=/home/{user} \
                -e APP_GROUPNAME={docker_prefix} \
                -e APPNAME={workload} \
                -e ASAN_OPTIONS \
                -dit \
                --rm \
                --name $CONTAINER_NAME \
                --mount type=bind,source={traces_dir},target=/simpoint_traces,readonly=true \
                --mount type=bind,source={docker_home},target=/home/{user},readonly=false \
                {app_mount} \
                --mount {infra_mount_arg(infra_dir)} \
                {image_tag_for(docker_prefix, infra_dir)} \
                /bin/bash\n")
            f.write("if [ $? -ne 0 ]; then\n")
            f.write("    echo \"ERROR: docker run failed for $CONTAINER_NAME\"\n")
            f.write("    exit 1\n")
            f.write("fi\n")
            # -dit can exit 0 and still leave no running container.
            f.write("if ! docker inspect -f '{{.State.Running}}' \"$CONTAINER_NAME\" 2>/dev/null | grep -q true; then\n")
            f.write("    echo \"ERROR: container $CONTAINER_NAME is not running after docker run\"\n")
            f.write("    exit 1\n")
            f.write("fi\n")
            if scarab_mode == "exec":
                f.write("docker exec --privileged $CONTAINER_NAME /bin/bash -c \"echo 0 | sudo tee /proc/sys/kernel/randomize_va_space\" || echo \"WARN: could not disable VA randomization\"\n")
            # No `docker cp` of the infra scripts: they come from the read-only
            # bind mount above, and root_entrypoint.sh publishes them into
            # /usr/local/bin.
            f.write(f"if ! docker exec --privileged $CONTAINER_NAME /bin/bash -c '{ROOT_ENTRYPOINT}'; then\n")
            f.write("    echo \"ERROR: root_entrypoint.sh failed in $CONTAINER_NAME\"\n")
            f.write("    exit 1\n")
            f.write("fi\n")
            f.write("RC=0\n")
            f.write(f"docker exec --user={user} $CONTAINER_NAME /bin/bash -c \"source /usr/local/bin/user_entrypoint.sh && {scarab_cmd}\" || {{ echo \"Scarab error detected\"; RC=1; }}\n")
            f.write("cleanup_container\n")
            f.write("echo \"Completed Simulation\"\n")
            f.write(f"sync {docker_home}/simulations/{experiment_name}/logs || true\n")
            f.write("exit $RC\n")
    except Exception as e:
        raise e

def generate_single_trace_run_command(user, workload, image_name, trace_name, binary_cmd, client_bincmd, simpoint_mode, drio_args, clustering_k, segment_id=None, cluster_id=None):
    command = ""
    if simpoint_mode == "cluster_then_trace":
        mode = 1
    elif simpoint_mode == "trace_then_post_process":
        mode = 2
    elif simpoint_mode == "iterative_trace":
        mode = 3
    elif simpoint_mode == "cluster_only":
        mode = 4
    elif simpoint_mode == "trace_single_segment":
        mode = 5
    elif simpoint_mode == "pinball_extraction":
        mode = 6
    command = f"python3 -u /usr/local/bin/run_simpoint_trace.py --workload {workload} --suite {image_name} --simpoint_mode {mode} --simpoint_home \\\"/home/{user}/simpoint_flow/{trace_name}\\\" --bincmd \\\"{binary_cmd}\\\""
    if client_bincmd != None:
        command = f"{command} --client_bincmd \\\"{client_bincmd}\\\""
    if drio_args != None:
        # Quote so dash-prefixed drio_args (e.g. "-disable_rseq") are passed
        # as a single argparse value rather than being parsed as a flag.
        command = f"{command} --drio_args=\\\"{drio_args}\\\""
    if clustering_k != None:
        command = f"{command} -userk {clustering_k}"
    if segment_id is not None:
        command = f"{command} --segment_id {segment_id}"
    if cluster_id is not None:
        command = f"{command} --cluster_id {cluster_id}"
    return command

def write_trace_docker_command_to_file(user, local_uid, local_gid, docker_container_name,
                                       workload, image_name, trace_name, traces_dir, docker_home,
                                       env_vars, binary_cmd, client_bincmd, simpoint_mode, drio_args,
                                       clustering_k, filename, infra_dir, application_dir, slurm = False,
                                       segment_id=None, cluster_id=None):
    try:
        trace_cmd = generate_single_trace_run_command(user, workload, image_name, trace_name, binary_cmd, client_bincmd,
                                                      simpoint_mode, drio_args, clustering_k,
                                                      segment_id=segment_id, cluster_id=cluster_id)
        # Forward the main-shard selector into the container: run_simpoint_trace.py
        # reads SCARAB_MAIN_SHARD_GLOB from its own environment, which docker exec
        # does not inherit from the host.
        _shard_glob = os.environ.get("SCARAB_MAIN_SHARD_GLOB")
        if _shard_glob:
            trace_cmd = f"SCARAB_MAIN_SHARD_GLOB='{_shard_glob}' {trace_cmd}"
        with open(filename, "w") as f:
            f.write("#!/bin/bash\n")
            f.write(f"echo \"Tracing {workload}\"\n")
            f.write("echo \"Running on $(uname -n)\"\n")
            f.write(f"CONTAINER_NAME={docker_container_name}\n")
            f.write("cleanup_container() {\n")
            f.write("    docker rm -f \"$CONTAINER_NAME\" >/dev/null 2>&1 || true\n")
            f.write("}\n")
            f.write("trap cleanup_container EXIT INT TERM HUP\n")
            f.write(f"cd {infra_dir}\n")
            f.write(f"python -m scripts.prepare_docker_image --docker-prefix {image_name}\n")
            f.write(f"cd -\n")
            command = f"docker run --privileged \
                    -e user_id={local_uid} \
                    -e group_id={local_gid} \
                    -e username={user} \
                    -e HOME=/home/{user} \
                    -e APP_GROUPNAME={image_name} \
                    -e APPNAME={workload} "

            if slurm:
                f.write("SLURM_CGROUP=$(cat /proc/self/cgroup | cut -d: -f3 | head -n 1)\n")
                f.write("echo $SLURM_CGROUP\n")
                command += "--cgroup-parent $SLURM_CGROUP \
                            --cgroupns=host "

            if env_vars:
                for env in env_vars:
                    command = command + f"-e {env} "
            # --rm matches the simulation path: it lets the docker daemon reap the
            # container even when this script is SIGKILLed and never reaches
            # cleanup_container. Without it, a cancelled trace job leaves the
            # container running forever, which keeps the job's cgroup non-empty;
            # slurmd then reports "Kill task failed" and drains the node.
            command = command + f"-dit \
                    --rm \
                    --name $CONTAINER_NAME \
                    --mount type=bind,source={docker_home},target=/home/{user},readonly=false \
                    --mount type=bind,source={application_dir},target=/tmp_home/application,readonly=true \
                    --mount {infra_mount_arg(infra_dir)} \
                    {image_tag_for(image_name, infra_dir)} \
                    /bin/bash\n"
            f.write(f"{command}")
            # No `docker cp` of the infra scripts: they come from the read-only
            # bind mount above, and root_entrypoint.sh publishes them into
            # /usr/local/bin.
            f.write(f"docker exec --privileged $CONTAINER_NAME /bin/bash -c '{ROOT_ENTRYPOINT}'\n")
            f.write("docker exec --privileged $CONTAINER_NAME /bin/bash -c \"echo 0 | sudo tee /proc/sys/kernel/randomize_va_space\"\n")
            f.write(f"docker exec --privileged --user={user} --workdir=/home/{user} $CONTAINER_NAME /bin/bash -c \"source /usr/local/bin/user_entrypoint.sh && {trace_cmd}\"\n")
            f.write("cleanup_container\n")
    except Exception as e:
        raise e

def write_phase2_sbatch_tail(f, workload, trace_name, docker_home, phase2_script_path,
                             finalize_cmd, finalize_log_path, segment_mem_mb,
                             finalize_mem_mb=16384, slurm_options=""):
    """Append bash code to Phase 1 sbatch script that submits Phase 2 + Phase 3 jobs.

    After Phase 1 (cluster_only) completes inside its Slurm job, this tail:
      1. Reads opt.p.lpt0.99 to get (segment_id, cluster_id) pairs.
      2. Skips segments where traces_simp/trace/{segment_id}.zip already exists (resume).
      3. Submits one sbatch per remaining segment using the Phase 2 template
         script (which runs run_simpoint_trace.py in mode 5 for a single segment).
      4. Submits a Phase 3 finalisation job with --dependency=afterany on
         all Phase 2 jobs to consolidate traces into traces_dir.
    """
    wl_dir = f"{docker_home}/simpoint_flow/{trace_name}/{workload}"
    phase2_job = f"{workload}_{trace_name}_phase2_seg_$SEGMENT_ID"
    phase3_job = f"{workload}_{trace_name}_phase3"
    # Propagate slurm_options (e.g. --nodelist / --constraint) to Phase 2 and 3.
    # Strip any --mem (each phase sets --mem explicitly below).
    slurm_options = re.sub(r'--mem\s+\S+', '', slurm_options or '').strip()

    f.write("\n# --- Phase 2: submit per-segment jobs ---\n")
    f.write('echo "Phase 2: submit per-segment jobs"\n')
    f.write(f'SIMPOINTS_FILE="{wl_dir}/simpoints/opt.p.lpt0.99"\n')
    f.write('if [ ! -s "$SIMPOINTS_FILE" ]; then\n')
    f.write('    echo "ERROR: opt.p.lpt0.99 missing/empty after Phase 1. Aborting Phase 2."\n')
    f.write('    exit 1\n')
    f.write('fi\n')
    f.write('PHASE2_JIDS=""\n')
    f.write('SUBMITTED=0\n')
    f.write('SKIPPED=0\n')
    f.write('while IFS=" " read -r SEGMENT_ID CLUSTER_ID; do\n')
    f.write('    [ -z "$SEGMENT_ID" ] && continue\n')
    f.write(f'    DEST_ZIP="{wl_dir}/traces_simp/trace/${{SEGMENT_ID}}.zip"\n')
    f.write('    if [ -f "$DEST_ZIP" ] && [ -s "$DEST_ZIP" ]; then\n')
    f.write('        SKIPPED=$((SKIPPED + 1))\n')
    f.write('        continue\n')
    f.write('    fi\n')
    seg_log = f"{wl_dir}/logs/seg_%j_${{SEGMENT_ID}}.out"
    f.write(f'    mkdir -p "{wl_dir}/logs"\n')
    f.write(f'    JID=$(sbatch --no-requeue -J "{phase2_job}" {slurm_options} --mem {segment_mem_mb}M -c 1 -o "{seg_log}" '
            f'{phase2_script_path} "$SEGMENT_ID" "$CLUSTER_ID" 2>&1 | grep -oP "\\d+")\n')
    f.write('    if [ -n "$JID" ]; then\n')
    f.write('        PHASE2_JIDS="${PHASE2_JIDS:+$PHASE2_JIDS:}$JID"\n')
    f.write('        SUBMITTED=$((SUBMITTED + 1))\n')
    f.write('        echo "Submitted segment $SEGMENT_ID (cluster $CLUSTER_ID) as job $JID"\n')
    f.write('    else\n')
    f.write('        echo "WARN: failed to submit segment $SEGMENT_ID"\n')
    f.write('    fi\n')
    f.write('done < "$SIMPOINTS_FILE"\n')
    f.write('echo "Phase 2: submitted $SUBMITTED segment jobs, skipped $SKIPPED already-complete"\n')
    f.write('echo "PHASE2_JIDS: $PHASE2_JIDS"\n')
    f.write('\n# --- Phase 3: finalization ---\n')
    f.write('echo "Phase 3: finalization"\n')
    f.write('if [ -n "$PHASE2_JIDS" ]; then\n')
    f.write(f'    mkdir -p "$(dirname {finalize_log_path})"\n')
    finalize_cmd_escaped = finalize_cmd.replace('"', '\\"')
    f.write(f'    FJID=$(sbatch --no-requeue -J "{phase3_job}" {slurm_options} --mem {finalize_mem_mb}M --dependency=afterany:$PHASE2_JIDS '
            f'-o "{finalize_log_path}" --wrap="{finalize_cmd_escaped}" 2>&1 | grep -oP "\\d+")\n')
    f.write('    echo "Phase 3 finalization job: $FJID (depends on $SUBMITTED segment jobs)"\n')
    f.write('elif [ "$SUBMITTED" -eq 0 ] && [ "$SKIPPED" -gt 0 ]; then\n')
    f.write('    echo "All segments already complete. Submitting finalization directly."\n')
    f.write(f'    mkdir -p "$(dirname {finalize_log_path})"\n')
    f.write(f'    sbatch --no-requeue -J "{phase3_job}" {slurm_options} --mem {finalize_mem_mb}M '
            f'-o "{finalize_log_path}" --wrap="{finalize_cmd_escaped}"\n')
    f.write('fi\n')

def get_simpoints (workload_data, sim_mode, dbg_lvl = 2):
    simpoints = {}
    if sim_mode == "memtrace" or sim_mode == "exec":
        for simpoint in workload_data["simpoints"]:
            simpoints[f"{simpoint['cluster_id']}"] = simpoint["weight"]
    else:
        simpoints["0"] = 1.0

    return simpoints

def get_image_name(workloads_data, simulation):
    suite = simulation["suite"]
    subsuite = simulation["subsuite"]
    workload = simulation["workload"]
    cluster_id = simulation["cluster_id"]
    sim_mode = simulation["simulation_type"]

    if isinstance(workload, list):
        workload = workload[0]
    if workload != None:
        if subsuite == None:
            subsuite = next(iter(workloads_data[suite]))
        predef_sim_mode = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
        if sim_mode == None:
            sim_mode = predef_sim_mode
        return workloads_data[suite][subsuite][workload]["simulation"][sim_mode]["image_name"]

    if subsuite != None:
        workload = next(k for k in workloads_data[suite][subsuite] if isinstance(workloads_data[suite][subsuite][k], dict))
        predef_sim_mode = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
        if sim_mode == None:
            sim_mode = predef_sim_mode
    else:
        subsuite = next(iter(workloads_data[suite]))
        workload = next(k for k in workloads_data[suite][subsuite] if isinstance(workloads_data[suite][subsuite][k], dict))
        predef_sim_mode = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
        if sim_mode == None:
            sim_mode = predef_sim_mode

    return workloads_data[suite][subsuite][workload]["simulation"][sim_mode]["image_name"]

def resolve_warmup(workloads_data, suite, subsuite, workload, sim_mode, sim_warmup):
    """The warmup to request: the descriptor's, or the workload's default (50M).

    Warmup means the same in every mode: that many instructions simulated, stats
    discarded, immediately before a fixed measured region. A trace holds only
    "trace_warmup" instructions before its region; the run script clips the
    request to that and says so in the job log."""
    if sim_warmup is not None:
        return sim_warmup
    return workloads_data[suite][subsuite][workload]["simulation"][sim_mode]["warmup"]

def normalize_simulations(simulations):
    """Expand simulation entries where 'workload' is a list into individual entries."""
    expanded = []
    for sim in simulations:
        workload = sim.get("workload")
        if isinstance(workload, list):
            if len(workload) > 1 and sim.get("cluster_id") is not None:
                raise ValueError(
                    f"cluster_id must be null when workload is a list with multiple entries, "
                    f"got cluster_id={sim['cluster_id']} with workload={workload}"
                )
            if len(workload) == 0:
                expanded.append({**sim, "workload": None})
            else:
                for w in workload:
                    expanded.append({**sim, "workload": w})
        else:
            expanded.append(sim)
    return expanded

def get_simulation_jobs(descriptor_data, workloads_data, docker_prefix, user, dbg_lvl = 1):
    experiment_name = descriptor_data["experiment"]
    configs = descriptor_data["configurations"]
    simulations = normalize_simulations(descriptor_data["simulations"])

    def get_simpoints_wrapper(suite, subsuite, workload, exp_cluster_id, sim_mode):
        if "simpoints" not in workloads_data[suite][subsuite][workload].keys():
            return [0]
        if exp_cluster_id == None:
            return list(map(int, get_simpoints(workloads_data[suite][subsuite][workload], sim_mode, dbg_lvl).keys()))
        if exp_cluster_id > 0:
            assert isinstance(exp_cluster_id, int), f"exp_cluster_id must be of type int, but got {type(exp_cluster_id)}"
            return [exp_cluster_id]
        return [0]

    all_jobs = []

    def docker_container_name(workload, config, cluster, sim_mode, img_name):
        return f"{img_name}_{workload}_{experiment_name}_{config.replace('/', '-')}_{cluster}_{sim_mode}_{user}"

    for simulation in simulations:
        suite = simulation["suite"]
        subsuite = simulation["subsuite"]
        workload = simulation["workload"]
        exp_cluster_id = simulation["cluster_id"]
        sim_mode = simulation["simulation_type"]

        image_name = get_image_name(workloads_data, simulation)

        if image_name not in docker_prefix:
            print(f"suite {image_name} not in docker_prefix")
            exit()

        if workload == None and subsuite == None:
            for subsuite_ in workloads_data[suite].keys():
                for workload_ in workloads_data[suite][subsuite_].keys():
                    if not isinstance(workloads_data[suite][subsuite_][workload_], dict):
                        continue
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = workloads_data[suite][subsuite_][workload_]["simulation"]["prioritized_mode"]
                    simpoint_ids = get_simpoints_wrapper(suite, subsuite_, workload_, exp_cluster_id, sim_mode_) * len(configs)
                    all_jobs += [
                        docker_container_name(workload_, config, cluster_id, sim_mode_, image_name)
                        for config in configs.keys()
                        for cluster_id in simpoint_ids
                    ]
        elif workload == None and subsuite != None:
            for workload_ in workloads_data[suite][subsuite].keys():
                if not isinstance(workloads_data[suite][subsuite][workload_], dict):
                    continue
                sim_mode_ = sim_mode
                if sim_mode_ == None:
                    sim_mode_ = workloads_data[suite][subsuite][workload_]["simulation"]["prioritized_mode"]
                simpoint_ids = get_simpoints_wrapper(suite, subsuite, workload_, exp_cluster_id, sim_mode_) * len(configs)
                all_jobs += [
                    docker_container_name(workload_, config, cluster_id, sim_mode_, image_name)
                    for config in configs.keys()
                    for cluster_id in simpoint_ids
                ]
        else:
            sim_mode_ = sim_mode
            if sim_mode_ == None:
                sim_mode_ = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
            simpoint_ids = get_simpoints_wrapper(suite, subsuite, workload, exp_cluster_id, sim_mode_) * len(configs)
            all_jobs += [
                docker_container_name(workload, config, cluster_id, sim_mode_, image_name)
                for config in configs.keys()
                for cluster_id in simpoint_ids
            ]

    return set(all_jobs)

# Returns (config, suite, subsuite, workload_, cluster_id) for all jobs in config
def get_simulation_job_identifiers(descriptor_data, workloads_data, dbg_lvl = 1):
    experiment_name = descriptor_data["experiment"]
    configs = descriptor_data["configurations"]
    simulations = normalize_simulations(descriptor_data["simulations"])

    def get_simpoints_wrapper(suite, subsuite, workload, exp_cluster_id, sim_mode):
        if "simpoints" not in workloads_data[suite][subsuite][workload].keys():
            return [0]
        if exp_cluster_id == None:
            return list(map(int, get_simpoints(workloads_data[suite][subsuite][workload], sim_mode, dbg_lvl).keys()))
        if exp_cluster_id > 0:
            assert isinstance(exp_cluster_id, int), f"exp_cluster_id must be of type int, but got {type(exp_cluster_id)}"
            return [exp_cluster_id]
        return [0]

    all_jobs = []

    for simulation in simulations:
        suite = simulation["suite"]
        subsuite = simulation["subsuite"]
        workload = simulation["workload"]
        exp_cluster_id = simulation["cluster_id"]
        sim_mode = simulation["simulation_type"]

        if workload == None and subsuite == None:
            for subsuite_ in workloads_data[suite].keys():
                for workload_ in workloads_data[suite][subsuite_].keys():
                    if not isinstance(workloads_data[suite][subsuite_][workload_], dict):
                        continue
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = workloads_data[suite][subsuite_][workload_]["simulation"]["prioritized_mode"]
                    simpoint_ids = get_simpoints_wrapper(suite, subsuite_, workload_, exp_cluster_id, sim_mode_) * len(configs)
                    all_jobs += [
                        (config, suite, subsuite_, workload_, cluster_id)
                        for config in configs.keys()
                        for cluster_id in simpoint_ids
                    ]
        elif workload == None and subsuite != None:
            for workload_ in workloads_data[suite][subsuite].keys():
                if not isinstance(workloads_data[suite][subsuite][workload_], dict):
                    continue
                sim_mode_ = sim_mode
                if sim_mode_ == None:
                    sim_mode_ = workloads_data[suite][subsuite][workload_]["simulation"]["prioritized_mode"]
                simpoint_ids = get_simpoints_wrapper(suite, subsuite, workload_, exp_cluster_id, sim_mode_) * len(configs)
                all_jobs += [
                    (config, suite, subsuite, workload_, cluster_id)
                    for config in configs.keys()
                    for cluster_id in simpoint_ids
                ]
        else:
            sim_mode_ = sim_mode
            if sim_mode_ == None:
                sim_mode_ = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
            simpoint_ids = get_simpoints_wrapper(suite, subsuite, workload, exp_cluster_id, sim_mode_) * len(configs)
            all_jobs += [
                (config, suite, subsuite, workload, cluster_id)
                for config in configs.keys()
                for cluster_id in simpoint_ids
            ]

    return all_jobs

def parse_job_log_header(first_line: str) -> Optional[Tuple[str, str, str, str, str]]:
    """Parse the first line of a Slurm job log.

    Expected format: ``Running {config} {suite}/{subsuite}/{workload} {cluster_id}``
    or ``Running {config} {suite}/{subsuite}/{workload} {cluster_id} {simulation_mode}``

    Returns ``(config, suite, subsuite, workload, cluster_id_str)`` or ``None`` if
    the line does not match the expected format.
    """
    parts = first_line.split(" ")
    if len(parts) < 4 or parts[0] != "Running":
        return None
    config = parts[1]
    workload_path = parts[2]
    cluster_id_str = parts[3]
    path_parts = workload_path.split("/")
    if len(path_parts) != 3:
        return None
    suite, subsuite, workload = path_parts
    return (config, suite, subsuite, workload, cluster_id_str)

def get_old_job_logs(log_dir: str) -> dict[Tuple[str, str, str, str, str], list[Path]]:
    """
    Returns ``job_*.out`` files that can be passed to ``remove_old_job_logs``
    as a dictionary mapping (config, suite, subsuite, workload, cluster_id) to file paths.
    """
    log_path = Path(log_dir)
    if not log_path.is_dir():
        return {}
    old_job_logs = {}
    for old_log in log_path.glob("job_*.out"):
        try:
            with old_log.open(encoding="utf-8", errors="replace") as fh:
                hdr = parse_job_log_header(fh.readline().strip())
                old_job_logs.setdefault(hdr, []).append(old_log)
        except OSError:
            pass
    return old_job_logs

def remove_old_job_logs(
        old_job_logs: dict[Tuple[str, str, str, str, str], list[Path]],
        target_jobs: set[Tuple[str, str, str, str, str]], dbg_lvl = 1) -> int:
    """Remove old job log files matching the given target jobs.

    Scans given old ``job_*.out`` files whose header matches the target
    key and deletes them so that stale logs don't inflate counts in --status.

    Returns the number of removed files.
    """
    assert isinstance(old_job_logs, dict)
    info("Removing old job logs", dbg_lvl)
    removed = 0
    for target in target_jobs:
        for old_log in old_job_logs.get(target, []):
            try:
                old_log.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def parse_job_log_simulation_mode(log_lines) -> Optional[str]:
    if not log_lines:
        return None

    first_parts = log_lines[0].split(" ")
    if len(first_parts) >= 5 and first_parts[0] == "Running" and first_parts[4] in VALID_SIMULATION_MODES:
        return first_parts[4]

    for line in log_lines[1:8]:
        stripped = line.strip()
        if stripped.startswith("Simulation mode:"):
            sim_mode = stripped.split(":", 1)[1].strip()
            if sim_mode in VALID_SIMULATION_MODES:
                return sim_mode
        if stripped.startswith("Script name:"):
            script_name = os.path.basename(stripped.split(":", 1)[1].strip())
            match = re.search(r"_(memtrace|pt|exec)_[^/_]+(?:_tmp_run)?\.sh$", script_name)
            if match:
                return match.group(1)

    return None


def read_job_log_metadata(log_path: Path) -> Optional[Tuple[str, str, str, str, str, Optional[str]]]:
    try:
        with log_path.open(encoding="utf-8", errors="replace") as fh:
            log_lines = [fh.readline().strip() for _ in range(8)]
    except OSError:
        return None

    parsed = parse_job_log_header(log_lines[0] if log_lines else "")
    if parsed is None:
        return None

    sim_mode = parse_job_log_simulation_mode(log_lines)
    return (*parsed, sim_mode)


def get_experiment_logs_dir(descriptor_data: dict) -> Path:
    """Return the ``logs/`` directory path for the experiment described by *descriptor_data*."""
    return (
        Path(descriptor_data["root_dir"])
        / "simulations"
        / descriptor_data["experiment"]
        / "logs"
    )


def iter_latest_job_logs(
    logs_dir: Path,
) -> Iterator[Tuple[int, Path, str, str, str, str, str]]:
    """Yield the latest job log for each (config, suite, subsuite, workload, cluster_id) key.

    Scans ``logs_dir`` for ``job_*.out`` files.  When multiple logs exist for the
    same simulation key (re-runs produce higher Slurm job IDs), only the one with
    the highest job ID is yielded — it supersedes OOM-killed or otherwise incomplete
    earlier runs.

    Yields ``(job_id_int, log_path, config, suite, subsuite, workload, cluster_id_str)``.
    Files that cannot be parsed are silently skipped.
    """
    latest: Dict[Tuple[str, str, str, str, str], Tuple[int, Path]] = {}
    for log_path in logs_dir.glob("job_*.out"):
        try:
            job_id_int = int(log_path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        try:
            with log_path.open(encoding="utf-8", errors="replace") as fh:
                first_line = fh.readline().strip()
        except OSError:
            continue
        parsed = parse_job_log_header(first_line)
        if parsed is None:
            continue
        config, suite, subsuite, workload, cluster_id_str = parsed
        key = (config, suite, subsuite, workload, cluster_id_str)
        if job_id_int > latest.get(key, (-1, log_path))[0]:
            latest[key] = (job_id_int, log_path)
    for (config, suite, subsuite, workload, cluster_id_str), (job_id_int, log_path) in latest.items():
        yield (job_id_int, log_path, config, suite, subsuite, workload, cluster_id_str)


def iter_latest_job_logs_with_mode(
    logs_dir: Path,
) -> Iterator[Tuple[int, Path, str, str, str, str, str, Optional[str]]]:
    """Yield the latest job log for each (config, suite, subsuite, workload, cluster_id, sim_mode) key."""
    latest: Dict[Tuple[str, str, str, str, str, str], Tuple[int, Path, Optional[str]]] = {}
    for log_path in logs_dir.glob("job_*.out"):
        try:
            job_id_int = int(log_path.stem.split("_")[1])
        except (IndexError, ValueError):
            continue

        metadata = read_job_log_metadata(log_path)
        if metadata is None:
            continue

        config, suite, subsuite, workload, cluster_id_str, sim_mode = metadata
        key = (config, suite, subsuite, workload, cluster_id_str, sim_mode or "")
        if job_id_int > latest.get(key, (-1, log_path, None))[0]:
            latest[key] = (job_id_int, log_path, sim_mode)

    for (config, suite, subsuite, workload, cluster_id_str, _sim_mode_key), (job_id_int, log_path, sim_mode) in latest.items():
        yield (job_id_int, log_path, config, suite, subsuite, workload, cluster_id_str, sim_mode)

def _scrub_ignorable_slurm_job_log_noise(log_text: str) -> str:
    """Drop known non-fatal Slurm lines that trip substring-based error heuristics in status."""
    out = []
    for line in log_text.splitlines(keepends=True):
        low = line.lower()
        if "slurmstepd" in low and "unable to unlink domain socket" in low:
            continue
        out.append(line)
    return "".join(out)


def print_simulation_status_summary(
    descriptor_data,
    workloads_data,
    docker_prefix_list,
    user,
    running_sims,
    queued_sims,
    dbg_lvl = 1,
    all_nodes = None,
    log_file_count_buffer = 0,
    strict_log_count = False,
    log_count_offset = 0,
    prep_failed_label = "Failed - Slurm",
    record_sink = None,
):
    """Print the status summary table.

    If ``record_sink`` is a list, one dict per accounted simpoint is appended to it
    describing (config, suite, subsuite, workload, cluster_id, state, log_path).
    This lets callers (e.g. the interactive TUI) reuse the exact same
    classification logic instead of re-deriving state from logs.
    """
    all_records = []

    def _record(state, config, suite, subsuite, workload, cluster_id, log_path=None, detail=None):
        all_records.append({
            "config": config,
            "suite": suite,
            "subsuite": subsuite,
            "workload": workload,
            "cluster_id": str(cluster_id),
            "state": state,
            "log_path": str(log_path) if log_path is not None else None,
            "detail": detail,
        })
        if record_sink is None:
            return
        record_sink.append({
            "config": config,
            "suite": suite,
            "subsuite": subsuite,
            "workload": workload,
            "cluster_id": str(cluster_id),
            "state": state,
            "log_path": str(log_path) if log_path is not None else None,
            "detail": detail,
        })

    all_jobs = get_simulation_jobs(descriptor_data, workloads_data, docker_prefix_list, user, dbg_lvl)

    root_directory = os.path.join(
        descriptor_data["root_dir"],
        "simulations",
        descriptor_data["experiment"],
    )
    root_logfile_directory = os.path.join(root_directory, "logs")
    os.system(f"ls -R {root_directory} > /dev/null")

    try:
        all_log_files = os.listdir(root_logfile_directory)
    except Exception:
        print("Log file directory does not exist")
        print("The current experiment does not seem to have been run yet")
        return

    if len(all_log_files) > len(all_jobs) + log_file_count_buffer:
        print("More log files than total runs. Maybe same experiment name was run multiple times?")

    # Single pass: build latest parseable logs (for status processing) and count all
    # unique log entries including unparseable ones (for log_count_offset assertions).
    _parseable: dict = {}   # (config, suite, subsuite, workload, cid) → (job_id, Path)
    _unparseable: set = set()   # unique filenames for unparseable logs
    for _lp in Path(root_logfile_directory).glob("job_*.out"):
        try:
            _jid = int(_lp.stem.split("_")[1])
        except (IndexError, ValueError):
            # e.g. the literal "job_%j.out" placeholder touched before sbatch submission
            _unparseable.add(_lp.name)
            continue
        try:
            with _lp.open(encoding="utf-8", errors="replace") as _fh:
                _first = _fh.readline().strip()
        except OSError:
            continue
        _parsed = parse_job_log_header(_first)
        if _parsed is not None:
            _key = _parsed  # (config, suite, subsuite, workload, cid)
            if _jid > _parseable.get(_key, (-1, None))[0]:
                _parseable[_key] = (_jid, _lp)
        else:
            _unparseable.add(_lp.name)

    latest_logs = [
        (_jid, _lp, config, suite, subsuite, workload, cid)
        for (config, suite, subsuite, workload, cid), (_jid, _lp) in _parseable.items()
    ]
    # total_log_count mirrors the old len(log_files) which included unparseable entries;
    # log_count_offset and strict_log_count are calibrated against this value.
    total_log_count = len(latest_logs) + len(_unparseable)

    error_runs = set()
    sim_log_to_job_log = {}
    skipped = 0

    confs = list(descriptor_data["configurations"].keys())

    completed = {conf: 0 for conf in confs}
    failed = {conf: 0 for conf in confs}
    prep_failed = {conf: 0 for conf in confs}
    running = {conf: 0 for conf in confs}
    pending = {conf: 0 for conf in confs}

    experiment_name = descriptor_data["experiment"]
    all_job_ids = get_simulation_job_identifiers(descriptor_data, workloads_data, dbg_lvl=dbg_lvl)

    # A simulation in the queue is pending even if an earlier attempt left a job log
    # (Slurm requeues a job after a node failure); its log is stale and not counted.
    queued = set()
    for config, suite, subsuite, workload, cluster_id in set(all_job_ids):
        needle = f"_{workload}_{experiment_name}_{config}_{cluster_id}_"
        if any(needle in sim for sim in queued_sims):
            queued.add((config, suite, subsuite, workload, str(cluster_id)))
            pending[config] += 1

    not_in_experiment = []
    oom_killed = []
    oom_killed_sps = 0
    descriptor_aligned_log_count = 0
    for _job_id, log_path, config, suite, subsuite, workload, cluster_id in latest_logs:
        if not (config, suite, subsuite, workload, int(cluster_id)) in all_job_ids:
            continue
        if (config, suite, subsuite, workload, str(cluster_id)) in queued:
            continue

        descriptor_aligned_log_count += 1
        workload_path = f"{suite}/{subsuite}/{workload}"
        with open(log_path, 'r') as f:
            contents = f.read()
            contents_after_docker = contents
            if len(contents.split("\n")) < 2:
                continue

            scarab_logfile_path = os.path.join(
                root_directory,
                config,
                workload_path,
                cluster_id,
                "scarab.err",
            )
            sim_log_to_job_log[scarab_logfile_path] = str(log_path)

            if config not in confs:
                if config not in not_in_experiment:
                    print(f"WARN: Log files for config {config}, which is not in the experiment file")
                not_in_experiment.append(config)
                continue

            pattern = r"Script name: (\S*)"
            match = re.search(pattern, contents)
            if match:
                script_name = match.group(1)
                is_running = any(sim in script_name for sim in running_sims)
                if is_running:
                    skipped += 1
                    running[config] += 1
                    _record("Running", config, suite, subsuite, workload, cluster_id, log_path)
                    continue

            if "BEGIN prepare_docker_image" in contents:
                if "FAILED prepare_docker_image" in contents:
                    prep_failed[config] += 1
                    error_runs.add(str(log_path))
                    _record(prep_failed_label, config, suite, subsuite, workload, cluster_id, log_path,
                            "prepare_docker_image reported FAILED")
                    print("Docker image preparation failed, Simulation is not running (Error message in log file)")
                    continue

                if "END prepare_docker_image" in contents:
                    contents_after_docker = contents.split("END prepare_docker_image\n")[1]
                else:
                    prep_failed[config] += 1
                    error_runs.add(str(log_path))
                    _record(prep_failed_label, config, suite, subsuite, workload, cluster_id, log_path,
                            "image prep never completed (no failure message)")
                    print("Docker image preparation failed, Simulation is not running (Image prep never completed; no failure message)")
                    continue
            else:
                print("Docker image preparation failed (Image prep never started)")
                prep_failed[config] += 1
                error_runs.add(str(log_path))
                _record(prep_failed_label, config, suite, subsuite, workload, cluster_id, log_path,
                        "image prep never started")
                continue

            if 'docker: Error' in contents_after_docker:
                prep_failed[config] += 1
                error_runs.add(str(log_path))
                _record(prep_failed_label, config, suite, subsuite, workload, cluster_id, log_path,
                        "docker: Error in job log")
                continue

            prep_err = 0
            workload_parts = workload_path.split("/")
            sim_dir = Path(descriptor_data["root_dir"]) / "simulations" / descriptor_data["experiment"] / config
            sim_dir = sim_dir.joinpath(*workload_parts, cluster_id)
            has_csv = False
            try:
                has_csv = any(x.endswith(".csv") for x in os.listdir(sim_dir))
            except OSError:
                has_csv = False

            status_scan_text = _scrub_ignorable_slurm_job_log_noise(contents_after_docker)

            # If slurm cancelled wrapper execution but results were already produced, treat as completed.
            if "cancelled" in status_scan_text.lower() and has_csv:
                completed[config] += 1
                _record("Completed", config, suite, subsuite, workload, cluster_id, log_path,
                        "slurm cancelled after stats were produced")
                continue

            if all_nodes:
                for node in all_nodes:
                    if f"{node}: error:" in status_scan_text:
                        error_runs.add(str(log_path))
                        prep_failed[config] += 1
                        prep_err = 1

                        if "oom_kill" in status_scan_text:
                            oom_killed_sps += 1
                            if config not in oom_killed:
                                oom_killed.append(config)

            if prep_err:
                lowered = status_scan_text.lower()
                if "exceeded memory limit" in lowered or "exceeded job memory limit" in lowered:
                    prep_detail = "exceeded slurm memory limit"
                elif "oom_kill" in status_scan_text:
                    prep_detail = "oom_kill"
                elif "time limit" in lowered:
                    prep_detail = "slurm time limit"
                else:
                    prep_detail = "slurm node error"
                _record(prep_failed_label, config, suite, subsuite, workload, cluster_id, log_path,
                        prep_detail)
                continue

            error = 0
            if 'Segmentation fault' in status_scan_text:
                error = 1

            if 'error' in status_scan_text.lower():
                error = 1

            if "Completed Simulation" in status_scan_text and not error:
                if has_csv:
                    completed[config] += 1
                    _record("Completed", config, suite, subsuite, workload, cluster_id, log_path)
                    continue
                err("Stat files not generated, despite being completed with no errors.", 1)

            error_runs.add(scarab_logfile_path)
            failed[config] += 1
            _record("Failed", config, suite, subsuite, workload, cluster_id, log_path,
                    "error text found in job log" if error else "no 'Completed Simulation' marker")

    if record_sink is not None:
        # Anything expected by the descriptor but not accounted for above is either
        # sitting in the slurm queue or has never been submitted.
        seen = {(r["config"], r["suite"], r["subsuite"], r["workload"], r["cluster_id"])
                for r in record_sink}
        for config, suite, subsuite, workload, cluster_id in all_job_ids:
            if (config, suite, subsuite, workload, str(cluster_id)) in seen:
                continue
            needle = f"_{workload}_{experiment_name}_{config}_{cluster_id}_"
            is_queued = any(needle in sim for sim in queued_sims)
            _record("Pending" if is_queued else "Non-existant",
                    config, suite, subsuite, workload, cluster_id)

    print(f"Currently running {len(running_sims)} simulations (from logs: {skipped})")

    calculated_logfile_count = 0
    data = {
        "Configuration": [],
        "Completed": [],
        "Failed": [],
        prep_failed_label: [],
        "Running": [],
        "Pending": [],
        "Non-existant": [],
        "Total": [],
    }
    for conf in confs:
        data["Configuration"].append(conf)
        data["Completed"].append(completed[conf])
        data["Failed"].append(failed[conf])
        data[prep_failed_label].append(prep_failed[conf])
        data["Running"].append(running[conf])
        data["Pending"].append(pending[conf])

        total_per_conf = int(len(all_jobs) / len(confs))
        total_found = completed[conf] + failed[conf] + running[conf] + pending[conf] + prep_failed[conf]
        calculated_logfile_count += total_found - pending[conf]

        assert total_per_conf >= total_found, "ERR: Assert Failed: More jobs found (via squeue and log files) than should exist"

        data["Total"].append(total_per_conf)
        data["Non-existant"].append(total_per_conf - total_found)

    if len(not_in_experiment) == 0:
        if strict_log_count:
            assert calculated_logfile_count == descriptor_aligned_log_count, "ERR: Assert Failed: Log file count doesn't match number of accounted jobs"
        elif calculated_logfile_count != descriptor_aligned_log_count:
            warn("Log file count doesn't match number of accounted jobs.", dbg_lvl)

    print("PRINTING SUMMARY TABLE:")
    print(generate_table(data))

    # Name what did not finish. The table says how many, which is no help when
    # the question is which workload lost what and why.
    unfinished = [r for r in all_records
                  if r["state"] not in ("Completed", "Running", "Pending")]
    if unfinished:
        print(f"\nSIMULATIONS THAT DID NOT COMPLETE: {len(unfinished)}")
        for r in sorted(unfinished, key=lambda r: (r["config"], r["suite"], r["subsuite"],
                                                   r["workload"], r["cluster_id"])):
            where = f"{r['suite']}/{r['subsuite']}/{r['workload']}/{r['cluster_id']}"
            reason = r["detail"] or r["state"]
            log = f"  {r['log_path']}" if r["log_path"] else ""
            print(f"  {r['config']} {where}: {r['state']} - {reason}{log}")

    if error_runs:
        error_list = sorted(error_runs)
        print(f"\033[31mErroneous Jobs: {len(error_list)}\033[0m")
        print(f"\033[31mErrors found in {len(error_list)}/{len(latest_logs)} latest log files.")
        print("First 5 error runs:\n", "\n".join(error_list[:5]), "\033[0m", sep='')
        first_error_log = error_list[0]
        print()
        print(f"\033[94mTail of the first error ({first_error_log}):")
        fallback_log = sim_log_to_job_log.get(first_error_log)
        try:
            with open(first_error_log, "r", errors="replace") as first_error_log_file:
                tail_lines = list(deque(first_error_log_file, maxlen=20))
            if tail_lines:
                print("".join(tail_lines).rstrip("\n"))
            elif fallback_log:
                print(f"<empty log file; showing runner log fallback: {fallback_log}>")
                try:
                    with open(fallback_log, "r", errors="replace") as fallback_log_file:
                        fallback_tail_lines = list(deque(fallback_log_file, maxlen=20))
                    if fallback_tail_lines:
                        print("".join(fallback_tail_lines).rstrip("\n"))
                    else:
                        print("<runner log is also empty>")
                except OSError as fallback_exc:
                    print(f"<unable to read runner log fallback: {fallback_exc}>")
            else:
                print("<empty log file>")
        except OSError as exc:
            if fallback_log:
                print(f"<unable to read log file: {exc}; showing runner log fallback: {fallback_log}>")
                try:
                    with open(fallback_log, "r", errors="replace") as fallback_log_file:
                        fallback_tail_lines = list(deque(fallback_log_file, maxlen=20))
                    if fallback_tail_lines:
                        print("".join(fallback_tail_lines).rstrip("\n"))
                    else:
                        print("<runner log is also empty>")
                except OSError as fallback_exc:
                    print(f"<unable to read runner log fallback: {fallback_exc}>")
            else:
                print(f"<unable to read log file: {exc}>")
        print("\033[0m", end="")
    else:
        print(f"\033[92mNo errors found in log files\033[0m")

    if oom_killed_sps > 0:
        print()
        print(f"\033[31mOOM Killed Jobs: {oom_killed_sps}\033[0m")
        print("To fix: Run './sci --collect-mem <descriptor>' after jobs complete to record per-simpoint memory measurements. The infra will use these to schedule future runs with appropriate --mem limits.")
        print("If jobs haven't run yet, set 'memory_overhead_mb' in the config entry within the descriptor to add a fixed overhead on top of the auto-scheduled base memory.")
        print("OOM Killed Configs:\n", "\n".join(oom_killed), "\033[0m", sep='')

def remove_docker_containers(docker_prefix_list, job_name, user, dbg_lvl):
    if use_apptainer():  # apptainer leaves no containers behind
        return
    try:
        for docker_prefix in docker_prefix_list:
            pattern = re.compile(fr"^{docker_prefix}_.*_{job_name}.*_.*_{user}$")
            dockers = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True)
            lines = dockers.stdout.strip().split("\n") if dockers.stdout else []
            matching_containers = [line for line in lines if pattern.match(line)]

            if matching_containers:
                for container in matching_containers:
                    subprocess.run(["docker", "rm", "-f", container], check=True)
                    info(f"Removed container: {container}", dbg_lvl)
            else:
                info("No containers found.", dbg_lvl)
    except subprocess.CalledProcessError as e:
        err(f"Error while removing containers: {e}")
        raise e

def remove_tmp_run_scripts(base_path, job_name, user, dbg_lvl):
    pattern = re.compile(rf".*_{re.escape(job_name)}_.*_{re.escape(user)}_tmp_run\.sh$")
    base = Path(base_path)
    if not base.is_dir():
        return

    removed_any = False
    for script_path in base.glob("*_tmp_run.sh"):
        if not pattern.match(script_path.name):
            continue
        try:
            script_path.unlink()
            info(f"Removed temporary run script {script_path}", dbg_lvl)
            removed_any = True
        except OSError as exc:
            warn(f"Failed to remove temporary run script {script_path}: {exc}", dbg_lvl)

    if not removed_any and dbg_lvl >= 3:
        info(f"No temporary run scripts found in {base}", dbg_lvl)

def get_image_list(simulations, workloads_data):
    image_list = []
    simulations = normalize_simulations(simulations)
    for simulation in simulations:
        suite = simulation["suite"]
        subsuite = simulation["subsuite"]
        workload = simulation["workload"]
        exp_cluster_id = simulation["cluster_id"]
        sim_mode = simulation["simulation_type"]

        if workload == None:
            if subsuite == None:
                for subsuite_ in workloads_data[suite].keys():
                    for workload_ in workloads_data[suite][subsuite_].keys():
                        if not isinstance(workloads_data[suite][subsuite_][workload_], dict):
                            continue
                        predef_mode = workloads_data[suite][subsuite_][workload_]["simulation"]["prioritized_mode"]
                        sim_mode_ = sim_mode
                        if sim_mode_ == None:
                            sim_mode_ = predef_mode
                        if sim_mode_ in workloads_data[suite][subsuite_][workload_]["simulation"].keys() and workloads_data[suite][subsuite_][workload_]["simulation"][sim_mode_]["image_name"] not in image_list:
                            image_list.append(workloads_data[suite][subsuite_][workload_]["simulation"][sim_mode_]["image_name"])
            else:
                for workload_ in workloads_data[suite][subsuite].keys():
                    if not isinstance(workloads_data[suite][subsuite][workload_], dict):
                        continue
                    predef_mode = workloads_data[suite][subsuite][workload_]["simulation"]["prioritized_mode"]
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = predef_mode
                    if sim_mode_ in workloads_data[suite][subsuite][workload_]["simulation"].keys() and workloads_data[suite][subsuite][workload_]["simulation"][sim_mode_]["image_name"] not in image_list:
                        image_list.append(workloads_data[suite][subsuite][workload_]["simulation"][sim_mode_]["image_name"])
        else:
            if subsuite == None:
                found = False
                for subsuite_ in workloads_data[suite].keys():
                    if not workload in workloads_data[suite][subsuite_].keys():
                        continue

                    found = True
                    predef_mode = workloads_data[suite][subsuite_][workload]["simulation"]["prioritized_mode"]
                    sim_mode_ = sim_mode
                    if sim_mode_ == None:
                        sim_mode_ = predef_mode
                    if sim_mode_ in workloads_data[suite][subsuite_][workload]["simulation"].keys() and workloads_data[suite][subsuite_][workload]["simulation"][sim_mode_]["image_name"] not in image_list:
                        image_list.append(workloads_data[suite][subsuite_][workload]["simulation"][sim_mode_]["image_name"])
                assert found, f"Workload {workload} could not be found for any subsuite of {suite}. Check descriptor validation code"
            else:
                predef_mode = workloads_data[suite][subsuite][workload]["simulation"]["prioritized_mode"]
                sim_mode_ = sim_mode
                if sim_mode_ == None:
                    sim_mode_ = predef_mode
                if sim_mode_ in workloads_data[suite][subsuite][workload]["simulation"].keys() and workloads_data[suite][subsuite][workload]["simulation"][sim_mode_]["image_name"] not in image_list:
                    image_list.append(workloads_data[suite][subsuite][workload]["simulation"][sim_mode_]["image_name"])

    return image_list

def get_docker_prefix(sim_mode, simulation_data):
    if sim_mode not in simulation_data.keys():
        err(f"{sim_mode} is not a valid simulation type.")
        exit(1)
    return simulation_data[sim_mode]["image_name"]

def get_weight_by_cluster_id(exp_cluster_id, simpoints):
    for simpoint in simpoints:
        if simpoint["cluster_id"] == exp_cluster_id:
            return simpoint["weight"]

def prepare_trace(user, scarab_path, scarab_build, docker_home, job_name, infra_dir, docker_prefix_list, interactive_shell=False, available_slurm_nodes=[], dbg_lvl=1, rebuild_hint=None):
    try:
        scarab_githash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=scarab_path).decode("utf-8").strip()
    except Exception as e:
        err(f"Could not get scarab githash: {str(e)}", dbg_lvl)
        raise e

    info(f"Current scarab git hash: {scarab_githash}", dbg_lvl)

    if not os.path.exists(f"{infra_dir}/scarab_builds"):
        os.system(f"mkdir -p {infra_dir}/scarab_builds")

    docker_prefix = docker_prefix_list[0]
    docker_container_name = None
    try:
        local_uid = os.getuid()
        local_gid = os.getgid()
        build_mode = scarab_build if scarab_build else "opt"

        trace_dir = f"{docker_home}/simpoint_flow/{job_name}"
        os.system(f"mkdir -p {trace_dir}/scarab/src/")

        if interactive_shell:
            _warn_interactive_binary_statuses(
                infra_dir,
                scarab_path,
                scarab_githash,
                dbg_lvl,
                rebuild_hint=rebuild_hint,
            )
            current_cache_name = _cache_bin_name("scarab_current", build_mode)
            current_scarab_bin = f"{infra_dir}/scarab_builds/{current_cache_name}"
            repo_scarab_bin = f"{scarab_path}/src/build/{build_mode}/scarab"
            if os.path.isfile(current_scarab_bin):
                info(
                    f"Using cached Scarab binary for interactive mode: {current_scarab_bin}",
                    dbg_lvl,
                )
            elif os.path.isfile(repo_scarab_bin):
                _copy_atomic(repo_scarab_bin, current_scarab_bin)
                info(
                    "Interactive mode: reused existing Scarab repo binary without rebuilding.",
                    dbg_lvl,
                )
            else:
                warn(
                    "Interactive mode requested, but no cached or repo Scarab binary exists; "
                    "continuing without rebuilding.",
                    dbg_lvl,
                )
        else:
            # (Re)build the scarab binary first.
            rebuild_scarab(infra_dir, scarab_path, user, docker_home, docker_prefix, scarab_githash, scarab_build, stream_build=False, dbg_lvl=dbg_lvl)

        # Copy current scarab binary to trace dir
        cache_name = _cache_bin_name("scarab_current", build_mode)
        scarab_ver = f"{infra_dir}/scarab_builds/{cache_name}"
        if os.path.isfile(scarab_ver):
            os.system(f"cp {scarab_ver} {trace_dir}/scarab/src/scarab")
        elif interactive_shell:
            warn(
                f"Skipping missing interactive Scarab binary: {scarab_ver}",
                dbg_lvl,
            )
        else:
            raise FileNotFoundError(f"Required Scarab binary not found: {scarab_ver}")

        os.system(f"mkdir -p {trace_dir}/scarab/bin/scarab_globals")
        os.system(f"cp {scarab_path}/bin/scarab_launch.py  {trace_dir}/scarab/bin/scarab_launch.py ")
        os.system(f"cp {scarab_path}/bin/scarab_globals/*  {trace_dir}/scarab/bin/scarab_globals/ ")
        os.system(f"mkdir -p {trace_dir}/scarab/utils/memtrace")
        os.system(f"cp {scarab_path}/utils/memtrace/* {trace_dir}/scarab/utils/memtrace/ ")
    except subprocess.CalledProcessError as e:
        if docker_container_name:
            try:
                subprocess.run(["docker", "rm", "-f", docker_container_name], check=True)
                info(f"Removed container: {docker_container_name}", dbg_lvl)
            except subprocess.CalledProcessError:
                info(f"Could not remove container: {docker_container_name}", dbg_lvl)
        info(f"Scarab build failed: {e.stderr if isinstance(e.stderr, str) else e.stderr.decode() if e.stderr else str(e)}", dbg_lvl)
        raise e
    except Exception as e:
        if docker_container_name:
            try:
                subprocess.run(["docker", "rm", "-f", docker_container_name], check=True)
                info(f"Removed container: {docker_container_name}", dbg_lvl)
            except subprocess.CalledProcessError:
                info(f"Could not remove container: {docker_container_name}", dbg_lvl)
        info(f"Unexpected error during scarab build: {str(e)}", dbg_lvl)
        raise e

def missing_cluster_then_trace_segments(trace_dir, workload) -> list[str]:
    """Checks missing segments in the same way as `write_phase2_sbatch_tail()` does."""
    simpoints_file = os.path.join(trace_dir, workload, "simpoints", "opt.p.lpt0.99")
    segments_dir = os.path.join(trace_dir, workload, "traces_simp", "trace")
    if not os.path.isfile(simpoints_file) or os.path.getsize(simpoints_file) == 0:
        missing = ["opt.p.lpt0.99 (clustering incomplete)"]
    else:
        missing = []
        with open(simpoints_file) as _sf:
            for _line in _sf:
                parts = _line.split()
                if not parts:
                    continue
                seg = parts[0]
                zpath = os.path.join(segments_dir, f"{seg}.zip")
                if not (os.path.isfile(zpath) and os.path.getsize(zpath) > 0):
                    missing.append(seg)
    return missing

def finish_trace(user, descriptor_data, workload_db_path, dbg_lvl):
    def read_first_line(file_path):
        with open(file_path, 'r') as f:
            value = f.readline().rstrip('\n')
        return value

    def read_weight_file(file_path):
        weights = {}
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.split()
                weight = float(parts[0])
                segment_id = int(parts[1])
                weights[segment_id] = weight
        return weights

    def read_cluster_file(file_path):
        clusters = {}
        with open(file_path, 'r') as f:
            for line in f:
                parts = line.split()
                cluster_id = int(parts[0])
                segment_id = int(parts[1])
                clusters[segment_id] = cluster_id
        return clusters

    try:
      # NFS-shared lock: finalizes from parallel node-chains serialize their
      # read-modify-write of workloads_db.json (lost-update prevention).
      with file_lock(workload_db_path + ".lock"):
        workload_db_data = read_descriptor_from_json(workload_db_path, dbg_lvl)
        trace_configs = descriptor_data["trace_configurations"]
        job_name = descriptor_data["trace_name"]
        trace_dir = f"{descriptor_data['root_dir']}/simpoint_flow/{job_name}"
        target_traces_dir = descriptor_data["traces_dir"]
        docker_home = descriptor_data["root_dir"]

        # Completeness check (all-or-nothing):
        # Do not finalize unless EVERY cluster_then_trace workload in this descriptor is fully
        # traced, i.e. every segment in opt.p.lpt0.99 has a non-empty <segment_id>.zip.
        # Each parallel-segments Phase 3 job runs finish_trace over ALL configs but depends
        # (--dependency=afterany) only on its own workload's Phase 2 completion, so a Phase 3
        # can fire while other workloads are still tracing, or after a Phase 2 failure (afterok
        # is not the right choice here, as it would strand Phase 3 as DependencyNeverSatisfied).
        # Checking here up front, before the copy/write loop below, avoids partial copies and
        # keeps incomplete runs out of workloads_db so `./sci --trace` can be resubmitted to resume.
        # Whichever Phase 3 runs after all workloads complete passes this check, and finalizes the whole descriptor.
        for config in trace_configs:
            if config['trace_type'] != 'cluster_then_trace':
                continue
            workload = config['workload']
            missing = missing_cluster_then_trace_segments(trace_dir, workload)
            if missing:
                raise RuntimeError(
                    f"Refusing to finalize: workload '{workload}' has {len(missing)} untraced segment(s): {missing}.\n"
                    "Not copying traces or updating workloads_db.json so `./sci --trace` "
                    "can be resubmitted to resume the missing segments."
                )

        print("Copying the successfully collected traces and update workloads_db.json...")

        finalized = []
        _finalize_errors = []
        for config in trace_configs:
          try:
            workload = config['workload']
            suite = config['suite']
            subsuite = config['subsuite']
            print(f"Finalizing {suite}/{subsuite}/{workload}")

            # Update workload_db_data
            trace_dict = {}
            trace_dict['dynamorio_args'] = config['dynamorio_args']
            trace_dict['clustering_k'] = config['clustering_k']

            simulation_dict = {}
            exec_dict = {}
            exec_dict['image_name'] = config['image_name']
            segment_size_file = os.path.join(trace_dir, workload, "fingerprint", "segment_size")
            exec_dict['segment_size'] = int(read_first_line(segment_size_file))
            exec_dict['warmup'] = 50000000  # same default as pt and memtrace
            exec_dict['env_vars'] = config['env_vars']
            exec_dict['binary_cmd'] = config['binary_cmd']
            exec_dict['client_bincmd'] = config['client_bincmd']
            memtrace_dict = {}
            memtrace_dict['image_name'] = "allbench_traces"
            memtrace_dict['segment_size'] = int(read_first_line(segment_size_file))

            weight_file = os.path.join(trace_dir, workload, "simpoints", "opt.w.lpt0.99")
            cluster_file = os.path.join(trace_dir, workload, "simpoints", "opt.p.lpt0.99")
            weights = read_weight_file(weight_file)
            clusters = read_cluster_file(cluster_file)
            simpoints = []
            # Match segment IDs between weight and cluster files
            for segment_id, weight in weights.items():
                if segment_id in clusters:
                    simpoints.append({
                        'cluster_id': clusters[segment_id],
                        'segment_id': segment_id,
                        'weight': weight
                    })

            target_traces_path = f"{target_traces_dir}/{suite}/{subsuite}/{workload}"
            # Copy successfully collected traces to target_traces_dir (simpoints are recorded in workloads_db.json)
            os.system(f"mkdir -p {target_traces_path}/traces/whole")
            os.system(f"mkdir -p {target_traces_path}/traces/simp")
            trace_clustering_info_file = os.path.join(trace_dir, workload, "trace_clustering_info.json")
            if config['trace_type'] == "trace_then_cluster":
                trace_clustering_info = read_descriptor_from_json(trace_clustering_info_file, dbg_lvl)
                os.system(f"cp -r {trace_dir}/{workload}/traces_simp/* {target_traces_path}/traces/simp/")
                os.system(f"mkdir -p {target_traces_path}/traces/whole/")
                whole_trace_dir = trace_clustering_info['dr_folder']
                trace_file = trace_clustering_info['trace_file']
                subprocess.run([f"cp {trace_dir}/{workload}/traces/whole/{whole_trace_dir}/trace/{trace_file} {target_traces_path}/traces/whole/"], check=True, shell=True)
                memtrace_dict['warmup'] = 50000000
                memtrace_dict['trace_warmup'] = 50000000  # minimize_trace.sh keeps 5 warmup chunks
                memtrace_dict['whole_trace_file'] = trace_clustering_info['trace_file']
            elif config['trace_type'] == "cluster_then_trace":
                os.system(f"cp -r {trace_dir}/{workload}/traces_simp/trace/* {target_traces_path}/traces/simp/")
                memtrace_dict['warmup'] = 50000000
                memtrace_dict['trace_warmup'] = 50000000  # each simpoint is traced with 5 warmup chunks
                memtrace_dict['whole_trace_file'] = None
                print("cluster_then_trace doesn't have a whole trace file.")
            elif config['trace_type'] == "pinball_extraction":
                subsuite = config['subsuite'] if config['subsuite'] else suite
                if workload in workload_db_data.get(suite, {}).get(subsuite, {}):
                    print(f"{workload}: already in workloads_db; skipping update.")
                else:
                    workload_db_data.setdefault(suite, {}).setdefault(subsuite, {})[workload] = {
                        "trace": trace_dict,
                        "simulation": {"prioritized_mode": "exec", "exec": exec_dict},
                        "simpoints": simpoints,
                    }
                os.system(f"mkdir -p {target_traces_path}/traces/pinballs")
                os.system(f"cp -r {trace_dir}/{workload}/traces_simp/* {target_traces_path}/traces/pinballs/")
                os.system(f"chmod a+w -R {target_traces_path}")
                print(f"{workload}: pinballs copied to {target_traces_path}/traces/pinballs; skipping workloads_db update.")
                continue
            else: # iterative_trace
                trace_clustering_info = read_descriptor_from_json(trace_clustering_info_file, dbg_lvl)
                largest_traces = trace_clustering_info['trace_file']
                for trace_path in largest_traces:
                    print("Processing trace:", trace_path)
                    prefix = "traces_simp/"
                    if prefix in trace_path:
                        relative_part = trace_path.split(prefix, 1)[1]
                        timestep = trace_path.split("Timestep_")[1].split("/")[0]
                        trace_source = os.path.join(trace_dir, workload, "traces_simp", relative_part)
                        trace_dest_dir = os.path.join(target_traces_path, "traces/simp")
                        trace_dest = os.path.join(target_traces_path, "traces/simp", f"{timestep}.zip")

                        os.makedirs(os.path.dirname(trace_dest_dir), exist_ok=True)
                        os.system(f"cp -r {trace_source} {trace_dest}")
                memtrace_dict['warmup'] = 50000000
                memtrace_dict['trace_warmup'] = 0  # the whole file is the measured region
                memtrace_dict['whole_trace_file'] = None
            memtrace_dict['trace_type'] = config['trace_type']

            os.system(f"chmod a+w -R {target_traces_path}")
            simulation_dict['prioritized_mode'] = "memtrace"
            simulation_dict['exec'] = exec_dict
            simulation_dict['memtrace'] = memtrace_dict
            suite = config['suite']
            subsuite = config['subsuite'] if config['subsuite'] else suite
            workload_dict = {
                "trace":trace_dict,
                "simulation":simulation_dict,
                "simpoints":simpoints
            }

            preserved_fields = {}
            if suite in workload_db_data.keys() and subsuite in workload_db_data[suite].keys() and workload in workload_db_data[suite][subsuite].keys():
                print("WARNING: workload name should be unique within a subsuite. Existing trace/simulation/simpoints fields will be overwritten!")
                preserved_fields = {
                    key: value for key, value in workload_db_data[suite][subsuite][workload].items() if key not in workload_dict
                }
            workload_db_data.setdefault(suite, {}).setdefault(subsuite, {})
            # Update/insert only the related fields and leave the other existing fields unchanged
            workload_db_data[suite][subsuite][workload] = workload_dict | preserved_fields
            finalized.append((suite, subsuite, workload))

          except Exception as _e:
            # One workload that cannot be finalized (missing SimPoint files, a
            # failed copy) no longer discards the others of the descriptor.
            _finalize_errors.append((config.get('workload','?'), str(_e)))
            print(f"finish_trace: workload {config.get('workload','?')} failed to finalize: {_e}; continuing with the rest")
        collect_trace_sizes.update_trace_sizes(workload_db_data, target_traces_dir, finalized)
        write_json_descriptor(workload_db_path, workload_db_data, dbg_lvl)
        if _finalize_errors:
            raise RuntimeError(f"finish_trace: {len(_finalize_errors)} workload(s) failed to finalize: "
                               f"{[w for w, _ in _finalize_errors]}")


    except Exception as e:
        raise e

def is_container_running(container_name, dbg_lvl):
    client = get_docker_client()
    if client is None:
        warn("Docker client unavailable; cannot inspect containers.", dbg_lvl)
        return False
    try:
        container = client.containers.get(container_name)
        info(f"container {container_name} is already running.", dbg_lvl)
        return container.status == "running"
    except Exception as exc:
        info(f"Failed to query container {container_name}: {exc}", dbg_lvl)
        return False

def count_interactive_shells(container_name, dbg_lvl):
    if docker is None:
        warn("Docker client unavailable; assuming 0 interactive shells.", dbg_lvl)
        return 0
    try:
        client_api = docker.APIClient()
    except Exception as exc:
        warn(f"Docker API client unavailable: {exc}", dbg_lvl)
        return 0
    try:
        container = client_api.inspect_container(container_name)
        container_id = container['Id']
        processes = client_api.top(container_id)

        shell_count = 0
        for process in processes['Processes']:
            cmd = ' '.join(process)
            # Check for common interactive shells
            if any(shell in cmd for shell in ['bash', 'sh', 'zsh']):
                shell_count += 1
        info(f"{shell_count} shells are running for {container_name}.", dbg_lvl)
        return shell_count
    except Exception as exc:
        print(f"Error checking shells for '{container_name}': {exc}")
        return 0

def image_exist(image_tag, node=None):
    if use_apptainer():
        return os.path.isfile(f"{APPTAINER_SIF_DIR}/{image_tag.split(':')[0]}.sif")
    try:
        output = subprocess.run(["docker", "images", "-q", image_tag], capture_output=True, text=True)
        return bool(output.stdout.strip())
    except subprocess.CalledProcessError:
        return False

# Returns true if experiment exists
def check_sp_exist (descriptor_data, config_key, suite, subsuite, workload, exp_cluster_id):
    # Check if simpoint exists
    experiment_dir =  f"{descriptor_data['root_dir']}/simulations/{descriptor_data['experiment']}/"
    experiment_dir += f"{config_key}/{suite}/{subsuite}/{workload}/{exp_cluster_id}"

    #print(experiment_dir)

    inst_stat_path = Path(experiment_dir) / "inst.stat.0.csv"
    if inst_stat_path.is_file():
        return True

    # Previous runs without a completed inst.stat.0.csv should be retried
    return False

# Returns true if experiment failed
def check_sp_failed (descriptor_data, config_key, suite, subsuite, workload, exp_cluster_id):
    # Check if simpoint exists
    experiment_dir =  f"{descriptor_data['root_dir']}/simulations/{descriptor_data['experiment']}/"
    experiment_dir += f"{config_key}/{suite}/{subsuite}/{workload}/{exp_cluster_id}"

    if Path(experiment_dir).is_dir() == False:
        return True

    # Failed case; CSV files not generated. Ignoring .csv.warmup files.
    if len(list(filter(lambda x: x.endswith('.csv'), os.listdir(experiment_dir)))) == 0:
        return True

    # Success case
    return False

# Clean up failed run
def clean_failed_run (descriptor_data, config_key, suite, subsuite, workload, exp_cluster_id, dbg_lvl=1):
    # Remove failed run artifacts while preserving directory structure
    experiment_dir =  f"{descriptor_data['root_dir']}/simulations/{descriptor_data['experiment']}/"
    experiment_dir += f"{config_key}/{suite}/{subsuite}/{workload}/{exp_cluster_id}"

    experiment_path = Path(experiment_dir)
    patterns_to_clean = ["*.csv", "*.out", "*.in", "*.csv.warmup", "*.out.warmup", "scarab.err", "sim.log"]

    try:
        if experiment_path.is_dir():
            for pattern in patterns_to_clean:
                for target in experiment_path.glob(pattern):
                    if target.is_file() or target.is_symlink():
                        target.unlink()
    except Exception as e:
        err(f"Error cleaning files in {experiment_dir}: {e}", 1)

    # Wipe log file
    log_dir =  Path(f"{descriptor_data['root_dir']}/simulations/{descriptor_data['experiment']}/logs/")
    log_files = log_dir.glob("log_*.out")
    for file in log_files:
        with open(file, 'r') as f:
            lines = f.readlines()

            # Logfile will have {config} {suite}/{subsuite}/{workload} {simpoint} as header
            header = f"Running {config_key} {suite}/{subsuite}/{workload} {exp_cluster_id}\n"
            if header in lines:
                info(f"Removing log entry for failed run: {header.strip()}", dbg_lvl)
                file.unlink()

# Check if run was already successful, and thus skippable
# Please use as follows:
# if check_can_skip(...):
#     continue
def check_can_skip (descriptor_data, config_key, suite, subsuite, workload, cluster_id, filename, dbg_lvl=1):
    # Check if it is about to be run
    if os.path.exists(filename):
        # Run script has generated run file, it will be run shortly.
        info(f"Run script for {config_key} for workload {workload} exists. Other script will run it.", dbg_lvl)
        return True

    # If CSV files don't exist, clean up failed run and re-run (can skip = False)
    if check_sp_failed(descriptor_data, config_key, suite, subsuite, workload, cluster_id):
        info(f"Previous run with config {config_key} for workload {workload} failed. Cleaning directory and Re-running.", dbg_lvl)
        clean_failed_run(descriptor_data, config_key, suite, subsuite, workload, cluster_id, dbg_lvl=dbg_lvl)
        return False
        
    # Since sp_failed returned false, we know csv files exist. No need to re-run.
    info(f"Run with config {config_key} for workload {workload} already completed. Skipping.", dbg_lvl)
    return True
    
def generate_table(data, title=""):
    """
    Generates a formatted table as a string, handling potential formatting issues
    with varying integer sizes.

    Args:
        data (dict): A dictionary containing the table data.  The keys of the
            dictionary are the column headers, and the values are lists
            representing the data for each column.  It is assumed that all
            lists have the same length.
        title (str, optional): An optional title for the table. Defaults to "".

    Returns:
        str: A string representing the formatted table.
    """
    
    if not data:
        return "No data provided."

    headers = list(data.keys())
    num_cols = len(headers)
    num_rows = len(data[headers[0]])

    # Calculate maximum width for each column based on header and data lengths
    column_widths = [len(header) for header in headers]
    for i in range(num_cols):
        for j in range(num_rows):
            column_widths[i] = max(column_widths[i], len(str(data[headers[i]][j])))

    # Create the table format string
    format_string = " | ".join(f"{{:<{width}}}" for width in column_widths)
    separator = "-" * (sum(column_widths) + 3 * (num_cols - 1))

    table_string = ""
    if title:
        table_string += f"{title.center(len(separator))}\n"

    # Add the header row
    table_string += format_string.format(*headers) + "\n"
    table_string += separator + "\n"

    # Add the data rows
    for j in range(num_rows):
        row_data = [data[header][j] for header in headers]
        row_string = format_string.format(*row_data) + "\n"
        table_string += row_string.replace(' 0 ', ' \033[30m0\033[0m ')

    return table_string
