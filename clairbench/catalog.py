"""Suggest which models to try on this machine."""
import json


def load(path):
    with open(path) as f:
        return json.load(f)


def suggest(catalog, specs, installed):
    """Return rows: model entry plus 'fit' (fits / tight / too big) and 'installed'."""
    budget = None
    accel_vram = sum(g.get("vram_gb") or 0 for g in specs.get("gpus", []))
    free = specs.get("ram_available_gb") or specs.get("ram_total_gb")
    if free:
        budget = free - catalog.get("headroom_gb", 1.5)
    if accel_vram:
        budget = max(budget or 0, accel_vram - 0.5)
    rows = []
    inst = set(installed)
    for m in sorted(catalog["models"], key=lambda x: x["priority"]):
        if budget is None:
            fit = "unknown"
        elif m["need_gb"] <= budget * 0.8:
            fit = "fits"
        elif m["need_gb"] <= budget:
            fit = "tight"
        else:
            fit = "too big"
        rows.append(dict(m, fit=fit, installed=m["tag"] in inst or (m["tag"] + ":latest") in inst))
    return rows, budget


def starter_set(rows, n_new=3):
    """Up to n_new not-yet-installed models that fit, by priority, plus installed models that fit."""
    new = [r for r in rows if r["fit"] in ("fits", "tight") and not r["installed"]][:n_new]
    have = [r for r in rows if r["fit"] in ("fits", "tight") and r["installed"]]
    return new, have


def ranked(rows):
    """Catalog rows that can run here, best candidate first. The hardware decides which models are
    in (fits or tight in the memory budget); the catalog's priority decides the order, so the
    expected daily drivers come before the old baselines whatever their size."""
    ok = [r for r in rows if r["fit"] in ("fits", "tight", "unknown")]
    return sorted(ok, key=lambda r: r["priority"])
