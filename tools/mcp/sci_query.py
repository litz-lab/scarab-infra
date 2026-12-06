"""Read-only queries over a finished sweep: stats from collected_stats.csv, host profiles from perf_report.txt."""

import csv
import json
import re
from pathlib import Path

csv.field_size_limit(1 << 30)


def experiment_dir(repo, descriptor):
    d = json.loads((repo / "json" / f"{descriptor}.json").read_text())
    return Path(d["root_dir"]) / "simulations" / d["experiment"], list(d.get("configurations", {}))


def _columns(header):
    # "config workload simpoint" for every simpoint column after stats,write_protect,groups
    return [tuple(h.rsplit(" ", 1)[0].split(" ", 1)) + (h.rsplit(" ", 1)[1],) for h in header[3:]]


def _pct(v, base):
    return f"{(v / base - 1) * 100:+.2f}%" if base else "n/a"


def _fmt(v):
    return "nan" if v != v else f"{v:.6g}" if abs(v) < 1e6 else f"{v:.4e}"


def _select(cols, configs, workload_re, simpoint):
    wre = re.compile(workload_re) if workload_re else None
    return [i for i, (c, w, s) in enumerate(cols)
            if c in configs and (not wre or wre.search(w)) and (not simpoint or s == str(simpoint))]


def _order(cfgs, baseline):
    return [baseline] + [c for c in cfgs if c != baseline]


def query_stats(repo, descriptor, stats, configs=None, workload=None, simpoint=None, per_simpoint=False,
                baseline=None, max_stats=20):
    exp, desc_cfgs = experiment_dir(repo, descriptor)
    path = exp / "collected_stats.csv"
    if not path.is_file():
        return True, f"no {path}; run sci_collect_stats first"
    sre = re.compile(stats)
    with path.open(newline="") as f:
        rd = csv.reader(f)
        cols = _columns(next(rd))
        weight, rows = None, {}
        for r in rd:
            if r[0] == "Weight":
                weight = [float(x or "nan") for x in r[3:]]
            elif sre.fullmatch(r[0]) and len(rows) < max_stats:
                rows[r[0]] = [float(x) if x not in ("", "nan") else float("nan") for x in r[3:]]
    if not rows:
        return True, f"no stat matches '{stats}' (full match on the stat name)"
    cfgs = [c for c in (configs or desc_cfgs) if any(col[0] == c for col in cols)]
    if not cfgs:
        return True, f"none of the configurations {configs} are in {path}"
    base = baseline if baseline in cfgs else cfgs[0]
    cfgs = _order(cfgs, base)
    sel = _select(cols, cfgs, workload, simpoint)

    # key -> config -> value. Per simpoint: raw value. Per workload: SimPoint-weighted sum, as visualize does.
    out = []
    for stat, vals in rows.items():
        table = {}
        for i in sel:
            c, w, s = cols[i]
            key = f"{w} {s}" if per_simpoint else w
            if per_simpoint:
                table.setdefault(key, {})[c] = vals[i]
            else:
                v = vals[i] if vals[i] == vals[i] else 0.0
                table.setdefault(key, {}).setdefault(c, 0.0)
                table[key][c] += v * weight[i]
        keys = sorted(table)
        avg = {c: sum(table[k].get(c, 0.0) for k in keys) / len(keys) for c in cfgs} if keys else {}
        hdr = ["simpoint" if per_simpoint else "workload"] + cfgs + [f"{c} vs {base}" for c in cfgs[1:]]
        lines = [f"### {stat}", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for k in keys + (["Avg"] if len(keys) > 1 else []):
            row = avg if k == "Avg" else table[k]
            cells = [_fmt(row.get(c, float("nan"))) for c in cfgs]
            cells += [_pct(row.get(c, float("nan")), row.get(base, 0.0)) for c in cfgs[1:]]
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        out.append("\n".join(lines))
    note = f"(first {max_stats} matching stats only)\n" if len(rows) >= max_stats else ""
    return False, note + "\n\n".join(out)


def _read_profile(path):
    """perf_report.txt symbol section -> {symbol: % of cycles}"""
    prof, in_sym = {}, False
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("--- symbols"):
            in_sym = True
            continue
        m = re.match(r"\s*([\d.]+)%\s+\S+\s+\S+\s+\[.\]\s+(.*\S)", line) if in_sym else None
        if m:
            sym = re.sub(r"\.(lto_priv|isra|part|constprop)\.\d+", "", m.group(2))
            prof[sym] = prof.get(sym, 0.0) + float(m.group(1))
    return prof


def _host_instructions(path):
    if path.is_file():
        for line in path.read_text().splitlines():
            f = line.split(",")
            if len(f) > 2 and f[2].startswith("instructions"):
                return float(f[0])
    return None


def perf_breakdown(repo, descriptor, configs=None, workload=None, simpoint=None, baseline=None, top=15):
    exp, desc_cfgs = experiment_dir(repo, descriptor)
    cfgs = [c for c in (configs or desc_cfgs) if (exp / c).is_dir()]
    if not cfgs:
        return True, f"none of the configurations {configs or desc_cfgs} have output under {exp}"
    base = baseline if baseline in cfgs else cfgs[0]
    cfgs = _order(cfgs, base)
    wre = re.compile(workload) if workload else None

    # Simpoint directories present for every config, so each column profiles the same runs.
    def sims(c):
        return {p.parent.relative_to(exp / c) for p in (exp / c).glob("*/*/*/*/perf_report.txt")
                if (not wre or wre.search(str(p.parent.parent.relative_to(exp / c))))
                and (not simpoint or p.parent.name == str(simpoint))}
    common = set.intersection(*(sims(c) for c in cfgs))
    if not common:
        return True, "no perf_report.txt common to all configurations (was the descriptor run with \"perf_record\": true?)"

    prof, instr = {}, {}
    for c in cfgs:
        acc, tot, n_instr = {}, 0.0, 0
        for rel in common:
            for sym, pct in _read_profile(exp / c / rel / "perf_report.txt").items():
                acc[sym] = acc.get(sym, 0.0) + pct / len(common)
            hi = _host_instructions(exp / c / rel / "perf_stat.txt")
            if hi is not None:
                tot, n_instr = tot + hi, n_instr + 1
        prof[c], instr[c] = acc, (tot if n_instr == len(common) else None)

    syms = sorted({s for c in cfgs for s in sorted(prof[c], key=prof[c].get, reverse=True)[:top]},
                  key=lambda s: -max(prof[c].get(s, 0.0) for c in cfgs))
    lines = [f"{len(common)} simpoints common to {', '.join(cfgs)}; % of user cycles, mean over simpoints", ""]
    lines += ["| | " + " | ".join(cfgs) + " |", "|" + "---|" * (len(cfgs) + 1)]
    hi_cells = [f"{instr[c]:.4e}" if instr[c] else "n/a" for c in cfgs]
    lines.append("| host instructions (sum) | " + " | ".join(hi_cells) + " |")
    lines.append("| vs " + base + " | " + " | ".join(
        _pct(instr[c], instr[base]) if instr[c] and instr[base] else "n/a" for c in cfgs) + " |")
    for s in syms:
        lines.append(f"| {s} | " + " | ".join(f"{prof[c][s]:.2f}" if s in prof[c] else "-" for c in cfgs) + " |")
    return False, "\n".join(lines)
