def precision_flag(flags):
    """The last explicit precision switch wins. Each report handles missing flags separately."""
    return next((f for f in reversed(flags.split()) if f in ("--fp8", "--no-fp8")), None)


def scored_level(flags):
    """Return the last --approx level, or None outside the regular 8-bit and 16-bit series."""
    args = flags.split()
    if any(f in ("--f32", "--exact", "--spatt", "--toma") or f.startswith("--toma=") for f in args): return None
    for flag in reversed(args):
        if flag == "--approx": return 1
        if flag.startswith("--approx="):
            return {"0": 0, "1": 1, "2": 2}.get(flag.removeprefix("--approx="))
    return 0


# Reports of `faster` count dense attention only: neither --spatt nor --toma (owner, December 30).
# Up to batch 48 (0a9d2434) --approx could leave attention keys out by itself; from batch 49 only --spatt allows it.
DENSE_BUILD = {"LF_FL_SP_PASSES=0", "LF_SPARSE_GRID80=0"}      # (a build without any sparse form)
SPATT_SINCE = "2026-12-30T14:48:32Z"                           # (commit time of batch 49, 009fa7a1: --approx=2 alone is dense from there)
HOPPER = {("openbind0", "8-bit"): ("2026-12-28T13:24", 769, 1), ("openbind0", "16-bit"): ("2026-12-29T09:18", 961, 2),
          ("boltz2", "8-bit"): ("2026-12-29T14:34", 900, 2), ("boltz2", "16-bit"): ("2026-12-29T19:16", 961, 2),
          ("rosettafold3", "8-bit"): ("2026-12-29T14:34", 900, 2), ("rosettafold3", "16-bit"): ("2026-12-29T19:16", 961, 2),
          ("protenix2", "8-bit"): ("2026-12-30T06:21", 900, 2), ("chai1", "16-bit"): ("2026-12-30T09:59", 961, 2)}
_commits = {}


def _commit_time(commit):
    if not _commits:
        import csv, os
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "faster-commits.csv"), encoding="utf-8") as f:
            _commits.update((r["commit"], r["commit_time_utc"]) for r in csv.DictReader(f))
    return _commits.get(commit[:8])


def attention(gpu, model, tokens, precision, flags, commit, measured, defines=""):
    """"sparse" when this run of `faster` may have left attention keys out, else "dense". In doubt it says sparse.
    A commit that faster-commits.csv does not list is placed at the time of the run."""
    level, model = scored_level(flags), model.lower().replace("-", "")
    if "--spatt" in flags.split(): return "sparse"
    if not level or DENSE_BUILD <= set((defines or "").split()): return "dense"
    known = _commit_time(commit); when = known or measured
    if SPATT_SINCE and known and known >= SPATT_SINCE: return "dense"
    if any(c in gpu for c in ("H100", "H200", "B200")): since, least, needs = HOPPER.get((model, precision), ("9", 0, 1))
    elif any(c in gpu for c in ("Blackwell", "5090")):
        since, least, needs = ("2026-12-30T09:35", 769, 2) if model in ("openbind0", "boltz2", "rosettafold3") else ("9", 0, 1)
    elif any(c in gpu for c in ("T4", "V100")): return "dense"
    else: since, least, needs = ("2026-12-27T07:37", 600, 1) if model in ("openbind0", "boltz2", "rosettafold3", "protenix2") else ("9", 0, 1)
    return "sparse" if when >= since and tokens >= least and level >= needs else "dense"
