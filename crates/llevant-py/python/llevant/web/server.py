"""Interactive 3D & 2D Web Studio backed directly by the in-process `llevant` Python extension.

Exposes query, 3D rendering, 2D slicing, locating, ray-tracing, stochastic
volume, QA checking, fingerprinting, bounding-box, and field/tally overlay
endpoints over localhost HTTP with zero CLI subprocess overhead during
interactive viewing.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import hashlib
import json
import math
import os
import re
import secrets
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse

try:
    import llevant as _llevant
    from llevant import _openmc as _llevant_openmc
except Exception:
    _llevant = None  # type: ignore[assignment]
    _llevant_openmc = None  # type: ignore[assignment]

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _find_workspace_root() -> Tuple[Path, Path]:
    """Locate outer workspace root and repository root for example discovery."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "repo" / "docs" / "examples").is_dir():
            return p, p / "repo"
        if (p / "docs" / "examples").is_dir():
            return p, p
    cwd = Path.cwd().resolve()
    return cwd, cwd


WORKSPACE, REPO_ROOT = _find_workspace_root()
LLEVANT_BIN = REPO_ROOT / "target" / "release" / "llevant"
TMP_DIR = Path(os.environ.get("LLEVANT_WEB_TMP", "/tmp")) / "llevant_web_viewer"
TMP_DIR.mkdir(parents=True, exist_ok=True)

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: "OrderedDict[Tuple[str, int, int, str, str], Any]" = OrderedDict()
_INFO_CACHE: "OrderedDict[Tuple[str, int, int, str, str], Dict[str, Any]]" = OrderedDict()

SHOWCASE_MP4 = REPO_ROOT / "docs" / "img" / "llevant_use_cases.mp4"


def _example(rel: str) -> str:
    """Resolve a built-in example path relative to `REPO_ROOT` or `WORKSPACE`."""
    p_repo = REPO_ROOT / "docs" / "examples" / rel
    if p_repo.exists():
        return str(p_repo)
    return str(WORKSPACE / rel)


DEFAULT_MODELS: List[Dict[str, str]] = [
    {
        "id": "fusion_hts_blanket",
        "label": "OpenMC XML: Fusion Liquid-Metal / HTS Blanket + Diagnostic Port",
        "path": _example("openmc/fusion_hts_blanket.xml"),
    },
    {
        "id": "pwr_pin_lattice",
        "label": "OpenMC XML: 3x3 PWR Fuel Pin Lattice + B4C Control Rod",
        "path": _example("openmc/pwr_pin_lattice.xml"),
    },
    {
        "id": "vver_hex_assembly",
        "label": "OpenMC XML: 3-Ring VVER Hexagonal Fuel Assembly",
        "path": _example("openmc/vver_hex_assembly.xml"),
    },
    {
        "id": "openmc_distributed_plots",
        "label": "OpenMC XML: Distributed Materials Pin + Plots",
        "path": _example("openmc/distributed_pin_plots.xml"),
    },
    {
        "id": "tripoli4_pwr_pin",
        "label": "TRIPOLI-4: PWR Pin Cell (ECRASE + BOUNDARY_CONDITION)",
        "path": _example("tripoli4/pwr_pin_cell.t4"),
    },
    {
        "id": "dragon5_splitr_pin",
        "label": "DRAGON5 GEO: Equal-Area SPLITR Burnup Pin",
        "path": _example("dragon5/depletion_pin_splitr.x2m"),
    },
    {
        "id": "dragon5_pwr_3x3",
        "label": "DRAGON5 GEO: 3x3 PWR Lattice Assembly",
        "path": _example("dragon5/pwr_3x3_assembly.x2m"),
    },
    {
        "id": "mcnp_cask",
        "label": "MCNP: Spent Fuel Cask (cask.i)",
        "path": _example("cask.i"),
    },
    {
        "id": "mcnp_core",
        "label": "MCNP: Reactor Core Lattice (core.i)",
        "path": _example("core.i"),
    },
    {
        "id": "openmc_simple_sphere",
        "label": "OpenMC Split Dir: Simple Uranium Sphere (simple_sphere.xml/)",
        "path": str(WORKSPACE / "simple_sphere.xml"),
    },
]

ALLOWED_DIRS: List[Path] = list(dict.fromkeys([WORKSPACE.resolve(), REPO_ROOT.resolve()]))
SESSION_TOKEN: Optional[str] = None
_MAX_TMP_BYTES = 256 * 1024 * 1024


def _load_static_page() -> str:
    """Assemble HTML/CSS/JS static assets from the `static/` package folder."""
    html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (_STATIC_DIR / "studio.css").read_text(encoding="utf-8")
    js = (_STATIC_DIR / "studio.js").read_text(encoding="utf-8")
    return html.replace("__STUDIO_CSS__", css).replace("__STUDIO_JS__", js)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write `data` to `path` via a unique temporary sibling file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    _prune_tmp_dir()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` to `path`."""
    _atomic_write_bytes(path, text.encode("utf-8"))


def _prune_tmp_dir() -> None:
    """Best-effort size eviction so temporary cache files stay bounded."""
    try:
        entries = [(p.stat().st_mtime, p.stat().st_size, p) for p in TMP_DIR.iterdir() if p.is_file()]
        total = sum(s for _, s, _ in entries)
        if total <= _MAX_TMP_BYTES:
            return
        entries.sort(key=lambda item: item[0])
        for _, size, path in entries:
            if total <= _MAX_TMP_BYTES // 2:
                break
            path.unlink(missing_ok=True)
            total -= size
    except OSError:
        pass


def _is_path_allowed(candidate: Path) -> Path:
    """Validate that `candidate` resolves inside `ALLOWED_DIRS`, `TMP_DIR`, or `DEFAULT_MODELS`."""
    resolved = candidate.resolve()
    builtin_paths = {Path(m["path"]).resolve() for m in DEFAULT_MODELS}
    if resolved in builtin_paths:
        return resolved
    roots = [d.resolve() for d in ALLOWED_DIRS] + [TMP_DIR.resolve()]
    for root in roots:
        if resolved == root or resolved.is_relative_to(root):
            return resolved
    raise PermissionError(f"Path outside allowed directories: {candidate}")


def _model_stat_key(model_path: Path) -> Tuple[int, int]:
    """Return `(mtime_ns, size_or_count)` for cache invalidation on file or directory change."""
    if model_path.is_dir():
        mtimes = [p.stat().st_mtime_ns for p in model_path.iterdir() if p.is_file()]
        return (max(mtimes, default=0), len(mtimes))
    st = model_path.stat()
    return (st.st_mtime_ns, st.st_size)


def _require_llevant() -> Any:
    """Ensure the compiled `_llevant` extension is available."""
    if _llevant is None:
        raise RuntimeError("In-process `llevant` Python extension is unavailable.")
    return _llevant


def get_cached_model(model_path: Path, universe: str = "", cut_box: str = "") -> Any:
    """Load and LRU-cache compiled `llevant.Model` instances in-process by path and mtime."""
    ll = _require_llevant()
    mtime_ns, size = _model_stat_key(model_path)
    key = (str(model_path), mtime_ns, size, universe, cut_box)
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(key)
            return _MODEL_CACHE[key]
    m = ll.load(model_path)
    if universe:
        u = int(universe)
        cut_region: Any = None
        if cut_box:
            vals = [float(v) for v in cut_box.replace(",", " ").split()]
            if len(vals) == 6:
                cut_region = ((vals[0], vals[1], vals[2]), (vals[3], vals[4], vals[5]))
        m = m.universe(u, cut=cut_region)
    with _MODEL_LOCK:
        _MODEL_CACHE[key] = m
        _MODEL_CACHE.move_to_end(key)
        while len(_MODEL_CACHE) > 8:
            _MODEL_CACHE.popitem(last=False)
    return m


def _label_to_json(lbl: Any) -> Dict[str, Any]:
    """Serialize an in-process `llevant.Label` to the REST JSON schema."""
    return {
        "status": lbl.status,
        "cell": lbl.cell,
        "path": [
            {"cell": c, "lattice": list(lat) if lat is not None else None}
            for c, lat in lbl.path
        ],
        "involved": list(lbl.involved),
        "universe": lbl.universe,
        "material": lbl.material,
        "density": lbl.density,
        "instance": lbl.instance,
        "instance_path": lbl.instance_path,
    }


def _surface_to_json(surf: Any) -> Optional[Dict[str, Any]]:
    """Serialize an in-process `llevant.Surface` crossing or `None`."""
    if surf is None:
        return None
    return {"id": surf.id, "facet": surf.facet}


def _parse_energy_selector(raw: Optional[str]) -> Optional[Union[int, float, str]]:
    """Parse OpenMC energy selector string into int bin index, float eV, or mode keyword."""
    if raw is None:
        return None
    val = raw.strip()
    if not val:
        return None
    if val.lower() in ("total", "sum"):
        return val.lower()
    try:
        return int(val)
    except ValueError:
        return float(val)


def resolve_model_path(model_id_or_path: str) -> Path:
    """Resolve a built-in model ID or allowed filesystem path to an existing `Path`."""
    raw = (model_id_or_path or "").strip()
    if not raw:
        raw = "fusion_hts_blanket"
    for m in DEFAULT_MODELS:
        if m["id"] == raw:
            return _is_path_allowed(Path(m["path"]))
    candidate = Path(raw)
    if not candidate.is_absolute():
        rel = WORKSPACE / raw
        if rel.exists():
            candidate = rel
        elif (REPO_ROOT / raw).exists():
            candidate = REPO_ROOT / raw
    allowed = _is_path_allowed(candidate)
    if not allowed.exists():
        raise FileNotFoundError(f"Model path not found: {raw}")
    return allowed


def _resolve_field_path(raw_field: str) -> Path:
    """Validate and resolve a field path string against `ALLOWED_DIRS` / `TMP_DIR`."""
    fpath = Path(raw_field)
    if not fpath.is_absolute():
        if (WORKSPACE / raw_field).exists():
            fpath = WORKSPACE / raw_field
        elif (REPO_ROOT / raw_field).exists():
            fpath = REPO_ROOT / raw_field
    resolved = _is_path_allowed(fpath)
    if not resolved.exists():
        raise FileNotFoundError(f"Field file not found: {raw_field}")
    return resolved


def get_model_info(model_path: Path, universe: str = "", cut_box: str = "") -> Dict[str, Any]:
    """Query and cache structured model stats, bounding box, and PBR material breakdown in-process."""
    mtime_ns, size = _model_stat_key(model_path)
    key = (str(model_path), mtime_ns, size, universe, cut_box)
    with _MODEL_LOCK:
        if key in _INFO_CACHE:
            _INFO_CACHE.move_to_end(key)
            return _INFO_CACHE[key]

    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    raw_info = model.info()
    pb = model.problem_box
    ext = model.extent("contents") or pb or model.bounds("contents")
    if ext is not None:
        lo = [float(v) for v in ext[0]]
        hi = [float(v) for v in ext[1]]
    else:
        lo = [-100.0, -100.0, -100.0]
        hi = [100.0, 100.0, 100.0]
    center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
    diag = math.sqrt(sum((hi[i] - lo[i]) ** 2 for i in range(3)))

    diags = [
        {"subject": d.subject, "number": d.number, "message": d.message, "line": d.line}
        for d in model.diagnostics
    ]
    info_json: Dict[str, Any] = {
        "cells": raw_info["cells"],
        "surfaces": raw_info["surfaces"],
        "universes": raw_info["universes"],
        "lattices": raw_info["lattices"],
        "unsupported_cells": raw_info["unsupported_cells"],
        "diagnostics": diags,
        "code_words": raw_info["code_words"],
        "octree_universes": raw_info["octree_universes"],
        "octree_bytes": raw_info["octree_bytes"],
        "tolerance": raw_info["tolerance"],
        "extent": {"lo": lo, "hi": hi},
        "problem_box": {"lo": list(pb[0]), "hi": list(pb[1])} if pb is not None else None,
        "timings": raw_info.get("timings", {}),
    }

    mats = model.materials()
    mats_txt_lines = [
        f"m{m['material']} ({m['look']}, {m['cells']} cells, {m['colour']})"
        for m in mats
    ]

    res = {
        "path": str(model_path),
        "info": info_json,
        "load_log": "",
        "bbox": {"lo": lo, "hi": hi, "center": center, "diag": diag},
        "materials": mats,
        "materials_text": "\n".join(mats_txt_lines),
    }
    with _MODEL_LOCK:
        _INFO_CACHE[key] = res
        _INFO_CACHE.move_to_end(key)
        while len(_INFO_CACHE) > 32:
            _INFO_CACHE.popitem(last=False)
    return res


def _field_style_key(params: Dict[str, str], field_path: Path) -> str:
    """Build cache key suffix covering field file mtime/size, OpenMC tally selectors, and styling."""
    fmtime, fsize = _model_stat_key(field_path)
    return (
        f"{field_path}@{fmtime}:{fsize}:t={params.get('tally', '')}:sc={params.get('score', '')}:"
        f"nuc={params.get('nuclide', '')}:en={params.get('energy', '')}:p={params.get('particle', '')}:"
        f"err={params.get('error', '0')}:r={params.get('ramp', '')}:s={params.get('scale', '')}:"
        f"sm={params.get('scale_mode', 'auto')}:op={params.get('opacity', '')}:"
        f"ccu={params.get('cell_colours_under', '0')}"
    )


def _apply_field_style(fld: Any, params: Dict[str, str]) -> Any:
    """Apply ramp, scale/log, opacity, and cell-colour underlay parameters to a Python `Field`."""
    ramp = params.get("ramp", "").strip()
    if ramp in ("viridis", "turbo", "inferno", "grey", "gray"):
        fld = fld.with_ramp(ramp)
    scale_raw = params.get("scale", "").strip()
    scale_mode = params.get("scale_mode", "auto").strip().lower()
    log_opt: Optional[bool] = True if scale_mode == "log" else (False if scale_mode == "linear" else None)
    lo_val: Optional[float] = None
    hi_val: Optional[float] = None
    if scale_raw:
        parts = [p.strip() for p in re.split(r"[,:]", scale_raw) if p.strip()]
        if len(parts) == 2:
            lo_val, hi_val = float(parts[0]), float(parts[1])
    if lo_val is not None or hi_val is not None or log_opt is not None:
        fld = fld.with_scale(lo_val, hi_val, log=log_opt)
    op_raw = params.get("opacity", "").strip()
    if op_raw:
        fld = fld.with_opacity(float(op_raw))
    if params.get("cell_colours_under", "0") == "1":
        fld = fld.with_cell_colours_under(True)
    return fld


def _resolve_field_and_key(model: Any, params: Dict[str, str]) -> Tuple[Any, str]:
    """Load an in-process `Field` from HDF5/CSV/meshtal/MCTAL and return `(field, cache_key)`."""
    raw_field = params.get("field", "").strip()
    if not raw_field:
        return None, ""
    fpath = _resolve_field_path(raw_field)
    key = _field_style_key(params, fpath)
    tally_id = int(params["tally"].strip()) if params.get("tally", "").strip() else None
    err_flag = params.get("error", "0") == "1"

    if fpath.suffix.lower() in (".h5", ".hdf5"):
        if _llevant_openmc is None:
            raise RuntimeError("OpenMC HDF5 statepoint loading requires `llevant._openmc`.")
        energy_sel = _parse_energy_selector(params.get("energy"))
        fld = _llevant_openmc.read_openmc_tally(
            model,
            fpath,
            tally=tally_id,
            score=params.get("score", "").strip() or None,
            nuclide=params.get("nuclide", "").strip() or None,
            energy=energy_sel if energy_sel is not None else "total",
            particle=params.get("particle", "").strip() or None,
            error=err_flag,
        )
    else:
        ll = _require_llevant()
        energy_raw = params.get("energy", "").strip() or "total"
        fld = ll.Field.read(
            model,
            fpath,
            tally=tally_id,
            energy=energy_raw,
            error=err_flag,
        )

    return _apply_field_style(fld, params), key


def parse_png_dimensions(png_bytes: bytes) -> Tuple[int, int]:
    """Extract `(width, height)` directly from a PNG IHDR chunk without extra dependencies."""
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Output is not a valid PNG image.")
    return struct.unpack(">II", png_bytes[16:24])


def _parse_size_pair(raw: str, default: int = 760) -> Tuple[int, int]:
    parts = [p for p in raw.lower().split("x") if p.strip()]
    if len(parts) == 2:
        return max(64, int(parts[0])), max(64, int(parts[1]))
    if len(parts) == 1:
        n = max(64, int(parts[0]))
        return n, n
    return default, default


def render_frame_png(params: Dict[str, str]) -> Tuple[bytes, float]:
    """Render a 3D CSG PNG frame directly in-process via `model.render(...)`."""
    t0 = time.perf_counter()
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    info = get_model_info(model_path, universe=universe, cut_box=cut_box)
    cx, cy, cz = info["bbox"]["center"]
    diag = max(1.0, info["bbox"]["diag"])

    az = math.radians(float(params.get("az", "-40")))
    el = math.radians(max(-88.0, min(88.0, float(params.get("el", "24")))))
    zoom = max(0.15, min(10.0, float(params.get("zoom", "1.0"))))
    size_str = params.get("size", "760x760")
    img_w, img_h = _parse_size_pair(size_str, 760)
    colour = params.get("colour", "realistic")
    cut = params.get("cut", "y_neg")
    hide_mats_raw = params.get("hide_mat", "").strip()
    hide_rule_raw = params.get("hide_rule", "").strip()
    isolate = params.get("isolate", "").strip()
    ghost_raw = params.get("ghost", "").strip()
    level = params.get("level", "").strip()
    show_void = params.get("void", "0") == "1"
    ortho = params.get("ortho", "0") == "1"
    use_gpu = params.get("gpu", "0") == "1"
    use_ao = params.get("ao", "1") != "0"
    use_outline = params.get("outline", "1") != "0"

    dist = (diag * 1.45) / zoom
    ex = cx + dist * math.cos(el) * math.cos(az)
    ey = cy + dist * math.cos(el) * math.sin(az)
    ez = cz + dist * math.sin(el)

    mmtime, msize = _model_stat_key(model_path)
    raw_field = params.get("field", "").strip()
    field_key = ""
    if raw_field:
        field_key = _field_style_key(params, _resolve_field_path(raw_field))

    key_str = (
        f"pyrender:{model_path}@{mmtime}:{msize}:u={universe}:cb={cut_box}:{ex:.2f},{ey:.2f},{ez:.2f}:"
        f"{img_w}x{img_h}:{colour}:{cut}:hm={hide_mats_raw}:hr={hide_rule_raw}:iso={isolate}:"
        f"gh={ghost_raw}:lvl={level}:void={show_void}:ortho={ortho}:gpu={use_gpu}:ao={use_ao}:"
        f"outline={use_outline}:fld={field_key}"
    )
    key_hash = hashlib.md5(key_str.encode()).hexdigest()[:16]
    out_png = TMP_DIR / f"render_{key_hash}.png"
    if out_png.exists():
        return out_png.read_bytes(), (time.perf_counter() - t0) * 1000.0

    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    fld = None
    if raw_field:
        fld, _ = _resolve_field_and_key(model, params)

    render_kw: Dict[str, Any] = {
        "size": (img_w, img_h),
        "colour": colour,
        "show_void": show_void,
        "ao": use_ao,
        "outline": use_outline,
        "gpu": use_gpu,
        "legend": fld is not None,
    }
    if isolate:
        fx = math.cos(el) * math.cos(az)
        fy = math.cos(el) * math.sin(az)
        fz = math.sin(el)
        render_kw["isolate"] = isolate
        render_kw["direction"] = (-fx, -fy, -fz)
    else:
        render_kw["eye"] = (ex, ey, ez)
        render_kw["target"] = (cx, cy, cz)

    if ortho:
        render_kw["ortho"] = diag * 0.72 / zoom
    if cut == "y_neg":
        render_kw["clip"] = ((cx, cy, cz), (0.0, -1.0, 0.0))
    elif cut == "x_neg":
        render_kw["clip"] = ((cx, cy, cz), (-1.0, 0.0, 0.0))
    elif cut == "z_pos":
        render_kw["clip"] = ((cx, cy, cz), (0.0, 0.0, 1.0))
    elif cut == "wedge90":
        render_kw["wedge"] = ((cx, cy, cz), (0.0, 0.0, 1.0), -90.0, 0.0)
    if hide_mats_raw:
        render_kw["hide_materials"] = [int(t) for t in re.split(r"[\s,]+", hide_mats_raw) if t]
    if hide_rule_raw:
        render_kw["hide_rules"] = [r.strip() for r in hide_rule_raw.split(";") if r.strip()]
    if ghost_raw:
        render_kw["ghost"] = [g.strip() for g in ghost_raw.split(";") if g.strip()]
    if level:
        render_kw["level"] = int(level)
    if fld is not None:
        render_kw["field"] = fld

    img = model.render(**render_kw)
    png_bytes = img.png()
    _atomic_write_bytes(out_png, png_bytes)
    return png_bytes, (time.perf_counter() - t0) * 1000.0


def slice_frame_png(params: Dict[str, str]) -> Tuple[bytes, float, Dict[str, str]]:
    """Render a 2D cross-section PNG slice directly in-process via `model.slice(...)`."""
    t0 = time.perf_counter()
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    info = get_model_info(model_path, universe=universe, cut_box=cut_box)

    axis = params.get("axis", "z").lower()
    if axis not in ("x", "y", "z"):
        axis = "z"
    offset = float(params.get("offset", "0.0"))
    colour = params.get("colour", "realistic")
    outline_by = params.get("outline_by", "cell").strip()
    level = params.get("level", "").strip()
    region_str = params.get("region", "").strip()
    px = max(64, int(params.get("size", "600").split("x")[0]))

    mmtime, msize = _model_stat_key(model_path)
    raw_field = params.get("field", "").strip()
    field_key = ""
    if raw_field:
        field_key = _field_style_key(params, _resolve_field_path(raw_field))

    key_str = (
        f"pyslice:{model_path}@{mmtime}:{msize}:u={universe}:cb={cut_box}:{axis}={offset:.4f}:{colour}:{px}:"
        f"out={outline_by}:lvl={level}:reg={region_str}:fld={field_key}"
    )
    key_hash = hashlib.md5(key_str.encode()).hexdigest()[:16]
    out_png = TMP_DIR / f"slice_{key_hash}.png"
    meta_json = TMP_DIR / f"slice_{key_hash}.json"
    if out_png.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        return (
            out_png.read_bytes(),
            (time.perf_counter() - t0) * 1000.0,
            {"X-Slice-Extent": meta["extent"], "X-Slice-Plot": meta["plot"]},
        )

    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    fld = None
    if raw_field:
        fld, _ = _resolve_field_and_key(model, params)

    if region_str:
        vals = [float(v) for v in region_str.split(",")]
        lo, hi = vals[:3], vals[3:6]
    else:
        ext_box = model.extent("contents") or model.problem_box or model.bounds("contents")
        if ext_box is not None:
            lo, hi = list(ext_box[0]), list(ext_box[1])
        else:
            lo, hi = list(info["bbox"]["lo"]), list(info["bbox"]["hi"])

    slice_kw: Dict[str, Any] = {
        axis: offset,
        "region": (tuple(lo), tuple(hi)),
        "width": px,
        "colour": colour,
        "outline": outline_by != "none",
        "outline_by": outline_by if outline_by in ("cell", "material", "universe") else "cell",
        "level": int(level) if level else None,
        "legend": fld is not None or colour == "density",
    }
    if fld is not None:
        slice_kw["field"] = fld

    img = model.slice(**slice_kw)
    png_bytes = img.png()
    _atomic_write_bytes(out_png, png_bytes)

    img_w, img_h = parse_png_dimensions(png_bytes)
    ax_u, ax_v = (1, 2) if axis == "x" else ((0, 2) if axis == "y" else (0, 1))
    u_lo, u_hi = lo[ax_u], hi[ax_u]
    v_lo, v_hi = lo[ax_v], hi[ax_v]
    width_cm = max(1e-9, u_hi - u_lo)
    height_cm = max(1e-9, v_hi - v_lo)
    ny = max(1, round(img_w * height_cm / width_cm))
    meta = {
        "extent": f"{axis},{offset:.6f},{u_lo:.6f},{u_hi:.6f},{v_lo:.6f},{v_hi:.6f}",
        "plot": f"{img_w},{ny},{img_h}",
    }
    _atomic_write_text(meta_json, json.dumps(meta))
    return (
        png_bytes,
        (time.perf_counter() - t0) * 1000.0,
        {"X-Slice-Extent": meta["extent"], "X-Slice-Plot": meta["plot"]},
    )


def query_locate(params: Dict[str, str]) -> Dict[str, Any]:
    """Query point `(x, y, z)` location directly in-process via `model.locate(...)`."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    x = float(params.get("x", "0"))
    y = float(params.get("y", "0"))
    z = float(params.get("z", "0"))
    level = params.get("level", "").strip()
    lvl = int(level) if level else None
    model = get_cached_model(
        model_path,
        universe=params.get("universe", "").strip(),
        cut_box=params.get("cut_box", "").strip(),
    )
    lbl = model.locate(x, y, z, level=lvl)
    return {"point": [x, y, z], "result": _label_to_json(lbl)}


def query_trace(params: Dict[str, str]) -> Dict[str, Any]:
    """Trace ray between `from` and `to` directly in-process via `model.trace(...)`."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    p_from = params.get("from", "").strip()
    p_to = params.get("to", "").strip()
    if not p_from or not p_to:
        raise ValueError("Both `from` and `to` (x,y,z) coordinates are required.")
    a = [float(v) for v in p_from.replace(",", " ").split()]
    b = [float(v) for v in p_to.replace(",", " ").split()]
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Coordinates must each have 3 floats (x,y,z).")
    length_cm = math.sqrt(sum((b[i] - a[i]) ** 2 for i in range(3)))
    level = params.get("level", "").strip()
    lvl = int(level) if level else None
    model = get_cached_model(
        model_path,
        universe=params.get("universe", "").strip(),
        cut_box=params.get("cut_box", "").strip(),
    )
    segs = model.trace(a, b, level=lvl)
    seg_rows = [
        {
            "t0": s.t0,
            "t1": s.t1,
            "length": s.t1 - s.t0,
            "surface_in": _surface_to_json(s.surface_in),
            "surface_out": _surface_to_json(s.surface_out),
            "label": _label_to_json(s.label),
        }
        for s in segs
    ]
    return {"from": a, "to": b, "segments": seg_rows, "length_cm": length_cm}


def _group_to_json(g: Any, by: str) -> Dict[str, Any]:
    """Serialize a `llevant.Group` to the Web Studio volume/check JSON schema."""
    row: Dict[str, Any] = {
        "name": g.name,
        "status": g.status,
        "volume": g.volume,
        "sigma": g.sigma,
        "h": g.h,
        "segments": g.segments,
        "probes_hit": g.probes_hit,
    }
    if g.mass is not None:
        row["mass"] = g.mass
        row["mass_g"] = g.mass
        row["mass_sigma"] = g.mass_sigma
    if by == "material":
        row["material"] = g.number
    elif by == "cell":
        row["cell"] = g.number
    elif by == "universe":
        row["universe"] = g.number
    if g.converged is not None:
        row["converged"] = g.converged
    if g.outcome is not None:
        row["outcome"] = g.outcome
    return row


def query_volume(params: Dict[str, str]) -> Dict[str, Any]:
    """Compute stochastic volumes and masses directly in-process via `model.volumes` / `volumes_to`."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    info = get_model_info(model_path, universe=universe, cut_box=cut_box)
    by = params.get("by", "material").strip()
    if by not in ("cell", "material", "universe", "label"):
        by = "material"
    h_raw = params.get("h", "").strip()
    h = float(h_raw) if h_raw else max(0.25, min(25.0, info["bbox"]["diag"] / 35.0))
    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    rel_sigma = params.get("rel_sigma", "").strip()
    if rel_sigma:
        groups = model.volumes_to(h, float(rel_sigma), by=by)
    else:
        groups = model.volumes(h).by(by)
    rows = [_group_to_json(g, by) for g in groups]
    has_prob = any(g.status in ("gap", "overlap", "unsupported", "too_deep") for g in groups)
    return {"h": h, "by": by, "exit_code": 1 if has_prob else 0, "groups": rows, "log": ""}


def query_tallies(params: Dict[str, str]) -> Dict[str, Any]:
    """Inspect all tallies, filters, scores, and nuclides in an OpenMC HDF5 statepoint."""
    if _llevant_openmc is None:
        raise RuntimeError("`llevant._openmc` Python module is not available.")
    raw = params.get("path", "").strip()
    if not raw:
        raise ValueError("`path` parameter pointing to an OpenMC statepoint.h5 is required.")
    fpath = _resolve_field_path(raw)
    return {"path": str(fpath), "tallies": _llevant_openmc.openmc_tallies(fpath)}


def query_lost(params: Dict[str, str]) -> Dict[str, Any]:
    """Diagnose lost-particle coordinates or log text against the active model."""
    if _llevant_openmc is None:
        raise RuntimeError("`llevant._openmc` Python module is not available.")
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    model = get_cached_model(
        model_path,
        universe=params.get("universe", "").strip(),
        cut_box=params.get("cut_box", "").strip(),
    )
    radius = float(params.get("radius", "1.0"))
    points_raw = params.get("points", "").strip()
    if points_raw:
        pts_arg: Any = points_raw
    else:
        x = float(params.get("x", "0"))
        y = float(params.get("y", "0"))
        z = float(params.get("z", "0"))
        pts_arg = [x, y, z]
    return {
        "model": str(model_path),
        "radius": radius,
        "diagnostics": _llevant_openmc.diagnose_lost_particles(model, pts_arg, radius=radius),
    }


def query_convert(params: Dict[str, str]) -> Dict[str, Any]:
    """Translate an OpenMC XML, TRIPOLI-4, DRAGON5 `GEO:`, or MCNP input into canonical MCNP text."""
    if _llevant_openmc is None:
        raise RuntimeError("`llevant._openmc` Python module is not available.")
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    mcnp = _llevant_openmc.to_mcnp(model_path)
    return {"model": model_path.name, "path": str(model_path), "mcnp": mcnp}


def query_check(params: Dict[str, str]) -> Dict[str, Any]:
    """Run in-process `model.check(h)` geometry QA (gaps and overlaps)."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    info = get_model_info(model_path, universe=universe, cut_box=cut_box)
    h_raw = params.get("h", "").strip()
    h = float(h_raw) if h_raw else max(0.25, min(20.0, info["bbox"]["diag"] / 40.0))
    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    probs = model.check(h)
    prob_rows = [_group_to_json(g, "label") for g in probs]
    exit_code = 1 if prob_rows else 0
    if exit_code == 0:
        out_txt = f"0 geometry defects at spacing h = {h:.4f} cm."
    else:
        lines = [f"{g.status}: {g.name} vol={g.volume:.4e} cm3" for g in probs]
        out_txt = "\n".join(lines)
    return {"h": h, "exit_code": exit_code, "problems": prob_rows, "output": out_txt}


def _changes_to_json(ch: Any) -> Dict[str, Any]:
    return {
        "unchanged": ch.unchanged,
        "content": list(ch.content),
        "geometry": list(ch.geometry),
        "renumbered": [list(pair) for pair in ch.renumbered],
        "removed": list(ch.removed),
        "new": list(ch.new),
    }


def query_fingerprint(params: Dict[str, str]) -> Dict[str, Any]:
    """Compute cell/universe geometric fingerprints or diff against another model in-process."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    compare = params.get("compare", "").strip()
    if compare:
        other_path = resolve_model_path(compare)
        other = get_cached_model(other_path, universe=universe, cut_box=cut_box)
        diff = model.diff(other)
        same = not bool(diff)
        return {
            "mode": "diff",
            "exit_code": 0 if same else 1,
            "diff": {
                "same": same,
                "summary": str(diff),
                "cells": _changes_to_json(diff.cells),
                "universes": _changes_to_json(diff.universes),
            },
            "log": "",
        }
    fp = model.fingerprints()
    return {
        "mode": "digests",
        "exit_code": 0,
        "fingerprint": {
            "version": fp.version,
            "precision": fp.precision,
            "cells": {str(k): list(v) for k, v in fp.cells.items()},
            "universes": {str(k): list(v) for k, v in fp.universes.items()},
        },
        "log": "",
    }


def query_bbox(params: Dict[str, str]) -> Dict[str, Any]:
    """Compute global conservative bounding boxes for cells matching a selection rule in-process."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    cells_rule = params.get("cells", "").strip()
    if not cells_rule:
        raise ValueError("`cells` selection rule is required (e.g. `c 1-5` or `label \"Tungsten\"`).")
    model = get_cached_model(
        model_path,
        universe=params.get("universe", "").strip(),
        cut_box=params.get("cut_box", "").strip(),
    )
    boxes = model.instance_boxes(cells_rule)
    overall = model.bbox(cells_rule)
    inst_rows = [
        {"cell": cid, "exact": exact, "box": {"lo": list(b[0]), "hi": list(b[1])}}
        for cid, b, exact in boxes
    ]
    bbox_json: Dict[str, Any] = {
        "cells": len({cid for cid, _, _ in boxes}),
        "lo": list(overall[0]) if overall is not None else None,
        "hi": list(overall[1]) if overall is not None else None,
        "instances": inst_rows,
    }
    return {"exit_code": 0 if overall is not None else 1, "rule": cells_rule, "bbox": bbox_json, "log": ""}


def generate_demo_field(params: Dict[str, str]) -> Dict[str, Any]:
    """Generate a smooth radially decaying flux CSV field for the active model in-process."""
    model_path = resolve_model_path(params.get("model", "fusion_hts_blanket"))
    universe = params.get("universe", "").strip()
    cut_box = params.get("cut_box", "").strip()
    info = get_model_info(model_path, universe=universe, cut_box=cut_box)
    mmtime, msize = _model_stat_key(model_path)
    tag = hashlib.md5(f"{model_path}@{mmtime}:{msize}:u={universe}:demo_field".encode()).hexdigest()[:16]
    out_csv = TMP_DIR / f"demo_field_{tag}.csv"

    cx, cy, cz = info["bbox"]["center"]
    scale_len = max(1.0, info["bbox"]["diag"] * 0.25)

    model = get_cached_model(model_path, universe=universe, cut_box=cut_box)
    cell_flux: Dict[int, float] = {}
    for cid, box, _ in model.instance_boxes("all"):
        lo, hi = box
        bx = 0.5 * (lo[0] + hi[0]) - cx
        by = 0.5 * (lo[1] + hi[1]) - cy
        bz = 0.5 * (lo[2] + hi[2]) - cz
        r2 = bx * bx + by * by + bz * bz
        val = 1.0e14 / (1.0 + r2 / (scale_len * scale_len))
        cell_flux[int(cid)] = max(cell_flux.get(int(cid), 0.0), val)

    lines = ["cell,neutron flux [n/cm2-s]"]
    for cid in sorted(cell_flux):
        lines.append(f"{cid},{cell_flux[cid]:.6e}")
    _atomic_write_text(out_csv, "\n".join(lines) + "\n")
    return {
        "field_path": str(out_csv),
        "name": "neutron flux [n/cm2-s]",
        "cells": len(cell_flux),
    }


class LlevantWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the 3D Web Studio UI and full `llevant` REST endpoints."""

    def log_message(self, fmt: str, *args: Any) -> None:
        """Silence default stderr access logs to keep console output clean."""
        return

    def _send(
        self,
        code: int,
        content_type: str,
        body: bytes,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: Any) -> None:
        self._send(code, "application/json", json.dumps(payload).encode("utf-8"))

    def _check_request_auth(self, path: str, params: Dict[str, str]) -> None:
        origin = self.headers.get("Origin", "").strip()
        if origin:
            host = urlparse(origin).hostname
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise PermissionError(f"Cross-origin request rejected: {origin}")
        if SESSION_TOKEN and path.startswith("/api/"):
            tok = self.headers.get("X-Llevant-Token") or params.get("token", "")
            if not secrets.compare_digest(tok, SESSION_TOKEN):
                raise PermissionError("Missing or invalid session token")

    def do_GET(self) -> None:
        """Route GET requests for the HTML page, static assets, and `llevant` REST endpoints."""
        parsed = urlparse(self.path)
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        try:
            self._check_request_auth(parsed.path, params)
            if parsed.path in ("/", "/index.html"):
                page = _load_static_page().replace("__SESSION_TOKEN_JSON__", json.dumps(SESSION_TOKEN or ""))
                self._send(200, "text/html; charset=utf-8", page.encode("utf-8"))
            elif parsed.path == "/static/studio.css":
                css = (_STATIC_DIR / "studio.css").read_text(encoding="utf-8")
                self._send(200, "text/css; charset=utf-8", css.encode("utf-8"))
            elif parsed.path == "/static/studio.js":
                js = (_STATIC_DIR / "studio.js").read_text(encoding="utf-8")
                self._send(200, "application/javascript; charset=utf-8", js.encode("utf-8"))
            elif parsed.path == "/showcase.mp4":
                if not SHOWCASE_MP4.is_file():
                    self._send(404, "text/plain", b"Showcase video not found")
                    return
                total = SHOWCASE_MP4.stat().st_size
                rng_hdr = self.headers.get("Range", "")
                if rng_hdr.startswith("bytes="):
                    part = rng_hdr.split("=", 1)[1].split(",")[0].strip()
                    s_raw, _, e_raw = part.partition("-")
                    start = int(s_raw) if s_raw else 0
                    end = int(e_raw) if e_raw else total - 1
                    end = min(end, total - 1)
                    if start > end or start >= total:
                        self._send(416, "text/plain", b"Range Not Satisfiable", {"Content-Range": f"bytes */{total}"})
                        return
                    with SHOWCASE_MP4.open("rb") as vf:
                        vf.seek(start)
                        chunk = vf.read(end - start + 1)
                    self._send(
                        206,
                        "video/mp4",
                        chunk,
                        {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{total}"},
                    )
                else:
                    self._send(200, "video/mp4", SHOWCASE_MP4.read_bytes(), {"Accept-Ranges": "bytes"})
            elif parsed.path == "/api/models":
                available = [m for m in DEFAULT_MODELS if Path(m["path"]).exists()]
                self._send_json(200, available)
            elif parsed.path == "/api/info":
                p = resolve_model_path(params.get("model", "fusion_hts_blanket"))
                self._send_json(
                    200,
                    get_model_info(
                        p,
                        universe=params.get("universe", "").strip(),
                        cut_box=params.get("cut_box", "").strip(),
                    ),
                )
            elif parsed.path == "/api/render":
                png, ms = render_frame_png(params)
                self._send(200, "image/png", png, {"X-Render-Ms": f"{ms:.1f}"})
            elif parsed.path == "/api/slice":
                png, ms, hdrs = slice_frame_png(params)
                hdrs["X-Slice-Ms"] = f"{ms:.1f}"
                self._send(200, "image/png", png, hdrs)
            elif parsed.path == "/api/locate":
                self._send_json(200, query_locate(params))
            elif parsed.path == "/api/trace":
                self._send_json(200, query_trace(params))
            elif parsed.path == "/api/volume":
                self._send_json(200, query_volume(params))
            elif parsed.path == "/api/check":
                self._send_json(200, query_check(params))
            elif parsed.path == "/api/fingerprint":
                self._send_json(200, query_fingerprint(params))
            elif parsed.path == "/api/bbox":
                self._send_json(200, query_bbox(params))
            elif parsed.path == "/api/demo_field":
                self._send_json(200, generate_demo_field(params))
            elif parsed.path == "/api/tallies":
                self._send_json(200, query_tallies(params))
            elif parsed.path == "/api/lost":
                self._send_json(200, query_lost(params))
            elif parsed.path == "/api/convert":
                self._send_json(200, query_convert(params))
            else:
                self._send(404, "text/plain", b"Not Found")
        except PermissionError as exc:
            self._send_json(403, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(404, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main() -> None:
    """Parse CLI arguments and start the threaded HTTP server for the interactive studio."""
    global SESSION_TOKEN
    parser = argparse.ArgumentParser(description="Interactive 3D & 2D Studio backed in-process by `llevant`")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8055)
    parser.add_argument(
        "--allow-dir",
        action="append",
        default=[],
        help="Additional directory root allowed for custom model and tally file paths",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable per-session API token checks on localhost requests",
    )
    args = parser.parse_args()
    for extra_dir in args.allow_dir:
        resolved = Path(extra_dir).expanduser().resolve()
        if resolved not in ALLOWED_DIRS:
            ALLOWED_DIRS.append(resolved)
    SESSION_TOKEN = None if args.no_auth else secrets.token_hex(16)
    _require_llevant()
    server = ThreadingHTTPServer((args.host, args.port), LlevantWebHandler)
    print(f"Llevant Interactive Studio running at http://{args.host}:{args.port}")
    server.serve_forever()
