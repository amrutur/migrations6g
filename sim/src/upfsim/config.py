"""YAML experiment configs: load (with `base:` inheritance), validate against the packaged defaults, expand sweeps.

A config is a partial copy of `defaults.yaml`. `base:` names one file or a list of files (paths relative to the
config) merged first, so a family of experiments shares one base and each file states only what differs. Every
key must exist in the defaults (typos are errors), except under `sweep:`, where any dotted parameter path may be
swept.

Traffic and topology (SECTIONS) are files of their own: `traffic: path.yaml` (relative to the config, else to the
packaged configs) replaces the default section; a mapping patches it. An entry of a list is addressed by its
index: `topology.sites.0.slots: 8` as a path, or `sites: {0: {slots: 8}}` in a file.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from importlib import resources
from pathlib import Path

import yaml

SECTIONS = ("traffic", "topology")          # described by files of their own; validated by their builders
OLD_SECTIONS = ("world", "rush")            # replaced by traffic / topology (docs/analysis/tools/convert_old_configs.py)
SWEEP_KEYS = ("policy", "controller", "target", "spinup_s")
# Lifecycle presets: values applied unless the config sets them. "standards": what a deployment can do without a
# vendor migration hook -- no fill-assist; a retiring UPF drains 60 min by attrition, then its remaining sessions
# undergo forced re-establishment (network release with reconnect: one session break each).
PRESETS = {"default": {}, "standards": {"fill_assist": False, "drain_min": 60.0, "evac_release": True},
           # standards-compatible fill by re-establishment: standards-only plus fill-assist whose
           # donor sessions are force-re-established instead of migrated
           "standards_fill": {"fill_assist": True, "fill_release": True, "drain_min": 60.0, "evac_release": True}}


def _packaged() -> Path:
    return Path(str(resources.files("upfsim").joinpath("configs")))


def _section(ref, near: Path | None) -> dict:
    """A traffic or topology section from a file reference: relative to `near`, else to the packaged configs."""
    for root in ([near] if near is not None else []) + [_packaged()]:
        f = Path(root) / ref
        if f.exists():
            return _read(f)
    raise FileNotFoundError(f"{ref}: not found next to the config nor in the packaged configs")


def defaults() -> dict:
    d = yaml.safe_load(resources.files("upfsim").joinpath("defaults.yaml").read_text())
    for sec in SECTIONS:
        if isinstance(d[sec], str):
            d[sec] = _section(d[sec], None)
    return d


def _is_patch(v) -> bool:
    return isinstance(v, dict) and len(v) > 0 and all(isinstance(k, int) for k in v)


def _merge(a: dict, b: dict) -> dict:
    """Deep merge: b wins; dicts merge recursively; lists and scalars are replaced. A list is patched, not
    replaced, by a mapping with integer keys: {0: {slots: 8}} changes entry 0."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(out.get(k), list) and _is_patch(v):
            lst = out[k]
            for i, pv in v.items():
                if not 0 <= i < len(lst):
                    raise KeyError(f"{k}: no entry {i} (there are {len(lst)})")
                lst[i] = _merge(lst[i], pv) if isinstance(lst[i], dict) and isinstance(pv, dict) else copy.deepcopy(pv)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path, seen=()) -> dict:
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"circular base: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    bases = data.pop("base", None) or []
    merged = {}
    for b in [bases] if isinstance(bases, str) else bases:
        merged = _merge(merged, _read(path.parent / b, seen + (path,)))
    return _merge(merged, data)


def _flat(d: dict, pre="") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict) and k != "sweep":
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _key(p):
    return int(p) if p.isdigit() else p


def get(cfg: dict, path: str):
    for p in path.split("."):
        cfg = cfg[_key(p)]
    return cfg


def set_path(cfg: dict, path: str, value):
    """Set a dotted path; a number addresses a list entry (or, in a partial config, an entry patch)."""
    parts = [_key(p) for p in path.split(".")]
    for p in parts[:-1]:
        if isinstance(cfg, list):
            cfg = cfg[p]
        else:
            if not isinstance(cfg.get(p), (dict, list)):
                cfg[p] = {}
            cfg = cfg[p]
    cfg[parts[-1]] = value


def _is_old(key: str) -> bool:
    return key.split(".")[0] in OLD_SECTIONS


def _resolvable(cfg: dict, path: str) -> bool:
    try:
        get(cfg, path); return True
    except (KeyError, IndexError, TypeError):
        return False


def validate(user: dict, dflt: dict, where="config"):
    for k, v in user.items():
        if k == "sweep":
            for sk in v:
                if sk not in SWEEP_KEYS and sk not in _flat(dflt) and not _resolvable(dflt, sk):
                    raise KeyError(f"{where}: unknown sweep key {sk!r}")
                if not isinstance(v[sk], list):
                    raise TypeError(f"{where}: sweep.{sk} must be a list")
            continue
        if k in SECTIONS and where.count(".") <= 1:       # checked by upfsim.traffic / upfsim.topology
            continue
        if k not in dflt:
            raise KeyError(f"{where}: unknown key {k!r}")
        if isinstance(dflt[k], dict):
            if not isinstance(v, dict):
                raise TypeError(f"{where}: {k} must be a mapping")
            validate(v, dflt[k], f"{where}.{k}")


def load(path=None, overrides=None, data=None) -> dict:
    """Resolved config: defaults <- base chain <- file (or `data`) <- overrides ({dotted path: value}).
    Adds `_explicit`: the dotted keys the user set (so presets know which values to keep), and `_source`."""
    dflt = defaults()
    user = _read(Path(path)) if path is not None else copy.deepcopy(data or {})
    near = Path(path).resolve().parent if path is not None else None
    replaced = {}
    for sec in SECTIONS:                           # a file reference replaces the default section
        ref = (overrides or {}).get(sec, user.get(sec))
        if isinstance(ref, str):
            user[sec] = replaced[sec] = _section(ref, near)
    for k, v in (overrides or {}).items():
        if k not in SECTIONS or not isinstance(v, str):
            set_path(user, k, v)
    old = [k for k in list(user) + [f"sweep.{k}" for k in user.get("sweep", {})] if _is_old(k.removeprefix("sweep."))]
    if old:
        raise KeyError(f"{path or 'config'}: {old}: the `world` and `rush` sections were replaced by `traffic` and "
                       "`topology` (configs/traffic, configs/topology); docs/analysis/tools/convert_old_configs.py "
                       "converts old configs")
    validate(user, dflt, str(path or "config"))
    sweep = user.pop("sweep", {})
    cfg = _merge({k: v for k, v in dflt.items() if k not in replaced}, user)
    cfg["sweep"] = {**dflt["sweep"], **sweep}
    for sk in sweep:
        if sk not in SWEEP_KEYS and not _resolvable(cfg, sk):
            raise KeyError(f"{path or 'config'}: unknown sweep key {sk!r}")
    explicit = set(_flat(user))
    preset = PRESETS.get(cfg["lifecycle"]["preset"])
    if preset is None:
        raise ValueError(f"unknown lifecycle preset {cfg['lifecycle']['preset']!r}")
    for k, v in preset.items():                   # a preset sets the values the user did not set explicitly
        if f"lifecycle.{k}" not in explicit:
            cfg["lifecycle"][k] = v
    _check_epoch(cfg)
    cfg["_explicit"] = sorted(explicit)
    cfg["_source"] = str(path) if path is not None else None
    return cfg


def _check_epoch(cfg: dict) -> None:
    """only the engine reads time.epoch_s; the MPCs, the forecaster and TWO-TIER plan on 60 s
    epochs. Refuse other values until they are wired through (checked on the base config and on every expanded job,
    so a sweep over time.epoch_s cannot bypass it)."""
    if float(cfg["time"]["epoch_s"]) != 60.0:
        raise ValueError(f"time.epoch_s = {cfg['time']['epoch_s']}: only 60 s is supported (controllers and planners "
                         "assume a 60 s control epoch)")


def digest(cfg: dict) -> str:
    """Short hash of the resolved config (without bookkeeping keys), to tie results to their configuration."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha1(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]


def expand(cfg: dict) -> list[dict]:
    """Jobs: one per combination of sweep values and seed. Each job is a full config with the swept values set and
    `job` = {policy, controller, target, spinup_s, seed}."""
    keys = list(cfg["sweep"])
    jobs = []
    for combo in itertools.product(*(cfg["sweep"][k] for k in keys)):
        base = copy.deepcopy({k: v for k, v in cfg.items() if k != "sweep"})
        job = {}
        for k, v in zip(keys, combo):
            if k in SWEEP_KEYS:
                job[k] = v
            else:
                set_path(base, k, v); job[k] = v
        _check_epoch(base)
        for seed in cfg["seeds"]:
            jobs.append({**base, "job": {**job, "seed": seed}})
    return jobs


def parse_set(items) -> dict:
    """--set path=value (value parsed as YAML: numbers, lists, null, true/false)."""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = yaml.safe_load(v)
    return out
