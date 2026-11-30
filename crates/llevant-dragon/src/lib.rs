//! Pure-Rust DRAGON5 (`GEO:`) geometry loader for `llevant`.
//!
//! Translates CLE-2000 `GEO:` module blocks (`CARCEL`, `TUBE`, `HEXCEL`,
//! `CAR2D`, `CAR3D`, and nested `::: sub := GEO: ... ;` sub-geometries) into
//! canonical MCNP syntax understood natively by `migjorn`, `llevant`, and
//! `llevant-scene`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};

/// Translated DRAGON5 output plus non-fatal translator warnings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DragonTranslation {
    pub mcnp: String,
    pub warnings: Vec<String>,
}

/// Errors produced when loading or translating a DRAGON5 `GEO:` input file.
#[derive(Debug)]
pub enum DragonError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Parse(String),
}

impl fmt::Display for DragonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DragonError::Io { path, source } => {
                write!(f, "reading DRAGON5 input {}: {source}", path.display())
            }
            DragonError::Parse(msg) => write!(f, "DRAGON5 GEO: error: {msg}"),
        }
    }
}

impl std::error::Error for DragonError {}

/// Returns `true` if `path` has a DRAGON5 / CLE-2000 extension (`.x2m`, `.c2m`, `.dragon`, `.d5`).
pub fn is_dragon_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("x2m")
                || ext.eq_ignore_ascii_case("c2m")
                || ext.eq_ignore_ascii_case("dragon")
                || ext.eq_ignore_ascii_case("d5")
        })
}

fn utf8_prefix(input: &[u8], max_bytes: usize) -> &str {
    let slice = &input[..input.len().min(max_bytes)];
    match std::str::from_utf8(slice) {
        Ok(s) => s,
        Err(e) => std::str::from_utf8(&slice[..e.valid_up_to()]).unwrap_or(""),
    }
}

/// Returns `true` if raw input bytes appear to contain a DRAGON5 `GEO:` module invocation.
pub fn is_dragon_bytes(input: &[u8]) -> bool {
    let prefix = utf8_prefix(input, 65_536);
    if !prefix.contains(":=") {
        return false;
    }
    let toks = tokenize(prefix);
    toks.windows(2)
        .any(|w| w[0] == ":=" && w[1].eq_ignore_ascii_case("GEO:"))
}

/// Read an input file (DRAGON5 or MCNP) and return MCNP-compatible bytes and warnings.
pub fn read_input_with_warnings(path: &Path) -> Result<(Vec<u8>, Vec<String>), DragonError> {
    let bytes = fs::read(path).map_err(|source| DragonError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if is_dragon_path(path) || is_dragon_bytes(&bytes) {
        let text = String::from_utf8_lossy(&bytes);
        let out = dragon_to_mcnp_with_warnings(&text)?;
        return Ok((out.mcnp.into_bytes(), out.warnings));
    }
    Ok((bytes, Vec::new()))
}

/// Read an input file (DRAGON5 or MCNP) and return MCNP-compatible bytes.
pub fn read_input_bytes(path: &Path) -> Result<Vec<u8>, DragonError> {
    read_input_with_warnings(path).map(|(b, _)| b)
}

/// If `input` contains a DRAGON5 `GEO:` deck, translate it into canonical MCNP bytes and warnings;
/// otherwise borrow `input` untouched with zero allocation.
pub fn maybe_translate_bytes_with_warnings(
    input: &[u8],
) -> Result<(Cow<'_, [u8]>, Vec<String>), DragonError> {
    if !is_dragon_bytes(input) {
        return Ok((Cow::Borrowed(input), Vec::new()));
    }
    let text = String::from_utf8_lossy(input);
    let out = dragon_to_mcnp_with_warnings(&text)?;
    Ok((Cow::Owned(out.mcnp.into_bytes()), out.warnings))
}

/// If `input` contains a DRAGON5 `GEO:` deck, translate it into canonical MCNP bytes;
/// otherwise borrow `input` untouched with zero allocation.
pub fn maybe_translate_bytes(input: &[u8]) -> Result<Cow<'_, [u8]>, DragonError> {
    maybe_translate_bytes_with_warnings(input).map(|(b, _)| b)
}

// ---------------------------------------------------------------------------
// Tokenization & Comment Stripping (CLE-2000)
// ---------------------------------------------------------------------------

fn strip_comments(src: &str) -> String {
    // Remove CLE-2000 `(* ... *)` comments and lines whose first non-space char is `*`.
    let mut no_stars = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('*') {
            no_stars.push('\n');
        } else {
            no_stars.push_str(line);
            no_stars.push('\n');
        }
    }

    let mut out = String::with_capacity(no_stars.len());
    let bytes = no_stars.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'(' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b')') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            out.push(' ');
        } else {
            let ch = no_stars[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn tokenize(src: &str) -> Vec<String> {
    let clean = strip_comments(src);
    let mut out = Vec::new();
    for raw in clean.split_whitespace() {
        // Keep `;` as its own token while preserving `GEO:`, `::`, `:::`, and `:=`.
        let mut cur = raw;
        while let Some(pos) = cur.find(';') {
            let before = &cur[..pos];
            if !before.is_empty() {
                out.push(before.to_string());
            }
            out.push(";".to_string());
            cur = &cur[pos + 1..];
        }
        if !cur.is_empty() {
            out.push(cur.to_string());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Geometry IR
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum DragonKind {
    Carcel,
    Tube,
    Hexcel,
    Car2d { nx: usize, ny: usize },
    Car3d { nx: usize, ny: usize, nz: usize },
    Hex2d,
    Hex3d,
}

#[derive(Debug, Clone)]
struct DragonGeom {
    name: String,
    kind: DragonKind,
    meshx: Vec<f64>,
    meshy: Vec<f64>,
    meshz: Vec<f64>,
    radii: Vec<f64>,
    side: Option<f64>,
    offcenter: [f64; 2],
    mix: Vec<i64>,
    cells: Vec<String>,
    splitx: Vec<i64>,
    splity: Vec<i64>,
    splitz: Vec<i64>,
    splitr: Vec<i64>,
    boundaries: Vec<(String, String)>,
    sub_geoms: HashMap<String, DragonGeom>,
}

fn is_keyword(tok: &str) -> bool {
    let u = tok.to_ascii_uppercase();
    matches!(
        u.as_str(),
        ";" | ":::"
            | "::"
            | "CARCEL"
            | "TUBE"
            | "TUBEZ"
            | "HEXCEL"
            | "CAR2D"
            | "CAR3D"
            | "HEX2D"
            | "HEX3D"
            | "MESHX"
            | "MESHY"
            | "MESHZ"
            | "RADIUS"
            | "SIDE"
            | "OFFCENTER"
            | "MIX"
            | "CELL"
            | "SPLITX"
            | "SPLITY"
            | "SPLITZ"
            | "SPLITR"
            | "SECT"
            | "X-"
            | "X+"
            | "Y-"
            | "Y+"
            | "Z-"
            | "Z+"
            | "HBC"
            | "DIAG"
            | "COMB"
            | "TURN"
            | "BIHET"
    )
}

fn parse_geo_block(
    name: String,
    toks: &[String],
    idx: &mut usize,
) -> Result<DragonGeom, DragonError> {
    if toks.get(*idx).is_some_and(|t| t == "::") {
        *idx += 1;
    }

    let kind_tok = toks
        .get(*idx)
        .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` missing geometry type")))?
        .to_ascii_uppercase();
    *idx += 1;

    let kind = match kind_tok.as_str() {
        "CARCEL" => {
            while toks
                .get(*idx)
                .and_then(|t| t.parse::<usize>().ok())
                .is_some()
            {
                *idx += 1;
            }
            DragonKind::Carcel
        }
        "TUBE" | "TUBEZ" => {
            while toks
                .get(*idx)
                .and_then(|t| t.parse::<usize>().ok())
                .is_some()
            {
                *idx += 1;
            }
            DragonKind::Tube
        }
        "HEXCEL" => {
            while toks
                .get(*idx)
                .and_then(|t| t.parse::<usize>().ok())
                .is_some()
            {
                *idx += 1;
            }
            DragonKind::Hexcel
        }
        "CAR2D" => {
            let nx: usize = toks
                .get(*idx)
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` CAR2D missing nx")))?;
            let ny: usize = toks
                .get(*idx + 1)
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` CAR2D missing ny")))?;
            *idx += 2;
            DragonKind::Car2d { nx, ny }
        }
        "CAR3D" => {
            let nx: usize = toks
                .get(*idx)
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` CAR3D missing nx")))?;
            let ny: usize = toks
                .get(*idx + 1)
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` CAR3D missing ny")))?;
            let nz: usize = toks
                .get(*idx + 2)
                .and_then(|t| t.parse().ok())
                .ok_or_else(|| DragonError::Parse(format!("GEO: `{name}` CAR3D missing nz")))?;
            *idx += 3;
            DragonKind::Car3d { nx, ny, nz }
        }
        "HEX2D" => {
            while toks
                .get(*idx)
                .and_then(|t| t.parse::<usize>().ok())
                .is_some()
            {
                *idx += 1;
            }
            DragonKind::Hex2d
        }
        "HEX3D" => {
            while toks
                .get(*idx)
                .and_then(|t| t.parse::<usize>().ok())
                .is_some()
            {
                *idx += 1;
            }
            DragonKind::Hex3d
        }
        other => {
            return Err(DragonError::Parse(format!(
                "unsupported DRAGON5 geometry type `{other}` on `{name}`"
            )));
        }
    };

    let mut geom = DragonGeom {
        name,
        kind,
        meshx: Vec::new(),
        meshy: Vec::new(),
        meshz: Vec::new(),
        radii: Vec::new(),
        side: None,
        offcenter: [0.0, 0.0],
        mix: Vec::new(),
        cells: Vec::new(),
        splitx: Vec::new(),
        splity: Vec::new(),
        splitz: Vec::new(),
        splitr: Vec::new(),
        boundaries: Vec::new(),
        sub_geoms: HashMap::new(),
    };

    while *idx < toks.len() {
        let cur = toks[*idx].as_str();
        if cur == ";" {
            *idx += 1;
            break;
        }
        if cur == ":::" {
            *idx += 1;
            let sub_name = toks
                .get(*idx)
                .cloned()
                .ok_or_else(|| DragonError::Parse("missing sub-geometry name after :::".into()))?;
            *idx += 1;
            if !toks.get(*idx).is_some_and(|t| t == ":=")
                || !toks
                    .get(*idx + 1)
                    .is_some_and(|t| t.eq_ignore_ascii_case("GEO:"))
            {
                return Err(DragonError::Parse(format!(
                    "expected `:= GEO:` after sub-geometry `::: {sub_name}`"
                )));
            }
            *idx += 2;
            let sub = parse_geo_block(sub_name.clone(), toks, idx)?;
            geom.sub_geoms.insert(sub_name.to_ascii_uppercase(), sub);
            continue;
        }

        let kw = cur.to_ascii_uppercase();
        *idx += 1;
        match kw.as_str() {
            "MESHX" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<f64>().ok()) {
                    geom.meshx.push(v);
                    *idx += 1;
                }
            }
            "MESHY" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<f64>().ok()) {
                    geom.meshy.push(v);
                    *idx += 1;
                }
            }
            "MESHZ" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<f64>().ok()) {
                    geom.meshz.push(v);
                    *idx += 1;
                }
            }
            "RADIUS" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<f64>().ok()) {
                    if v > 0.0 {
                        geom.radii.push(v);
                    }
                    *idx += 1;
                }
            }
            "SIDE" => {
                let s = toks
                    .get(*idx)
                    .and_then(|t| t.parse::<f64>().ok())
                    .ok_or_else(|| DragonError::Parse("SIDE missing numeric value".into()))?;
                geom.side = Some(s);
                *idx += 1;
            }
            "OFFCENTER" => {
                let dx = toks
                    .get(*idx)
                    .and_then(|t| t.parse::<f64>().ok())
                    .ok_or_else(|| DragonError::Parse("OFFCENTER missing dx".into()))?;
                let dy = toks
                    .get(*idx + 1)
                    .and_then(|t| t.parse::<f64>().ok())
                    .ok_or_else(|| DragonError::Parse("OFFCENTER missing dy".into()))?;
                geom.offcenter = [dx, dy];
                *idx += 2;
            }
            "MIX" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<i64>().ok()) {
                    geom.mix.push(v);
                    *idx += 1;
                }
            }
            "CELL" => {
                while let Some(t) = toks.get(*idx) {
                    if is_keyword(t) {
                        break;
                    }
                    geom.cells.push(t.to_string());
                    *idx += 1;
                }
            }
            "X-" | "X+" | "Y-" | "Y+" | "Z-" | "Z+" | "HBC" => {
                let mut vals = Vec::new();
                while toks.get(*idx).is_some_and(|t| !is_keyword(t)) {
                    vals.push(toks[*idx].clone());
                    *idx += 1;
                }
                if !vals.is_empty() {
                    geom.boundaries.push((kw, vals.join(" ")));
                }
            }
            "SPLITX" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<i64>().ok()) {
                    geom.splitx.push(v);
                    *idx += 1;
                }
            }
            "SPLITY" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<i64>().ok()) {
                    geom.splity.push(v);
                    *idx += 1;
                }
            }
            "SPLITZ" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<i64>().ok()) {
                    geom.splitz.push(v);
                    *idx += 1;
                }
            }
            "SPLITR" => {
                while let Some(v) = toks.get(*idx).and_then(|t| t.parse::<i64>().ok()) {
                    geom.splitr.push(v);
                    *idx += 1;
                }
            }
            "SECT" | "TURN" | "BIHET" => {
                return Err(DragonError::Parse(format!(
                    "unsupported DRAGON5 directive `{kw}`: symmetry and double-heterogeneity cannot be lowered faithfully"
                )));
            }
            _ => {}
        }
    }

    Ok(geom)
}

// ---------------------------------------------------------------------------
// MCNP Emission Helpers
// ---------------------------------------------------------------------------

fn fmt_num(v: f64) -> String {
    if v == 0.0 || v.abs() < 1e-15 {
        return "0".to_string();
    }
    let s = format!("{v:.10}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

struct McnpEmitter {
    cells: Vec<String>,
    surfaces: Vec<String>,
    transforms: Vec<String>,
    densities: HashMap<i64, f64>,
    next_cell_id: i64,
    next_surf_id: i64,
    next_univ_id: i64,
    next_tr_id: i64,
}

impl McnpEmitter {
    fn new(densities: HashMap<i64, f64>) -> Self {
        Self {
            cells: Vec::new(),
            surfaces: Vec::new(),
            transforms: Vec::new(),
            densities,
            next_cell_id: 1,
            next_surf_id: 1,
            next_univ_id: 1,
            next_tr_id: 1,
        }
    }

    fn alloc_cell(&mut self) -> i64 {
        let id = self.next_cell_id;
        self.next_cell_id += 1;
        id
    }

    fn alloc_surf(&mut self) -> i64 {
        let id = self.next_surf_id;
        self.next_surf_id += 1;
        id
    }

    fn alloc_univ(&mut self) -> i64 {
        let id = self.next_univ_id;
        self.next_univ_id += 1;
        id
    }

    fn alloc_tr(&mut self, dx: f64, dy: f64, dz: f64) -> i64 {
        let id = self.next_tr_id;
        self.next_tr_id += 1;
        self.transforms.push(format!(
            "tr{id} {} {} {}",
            fmt_num(dx),
            fmt_num(dy),
            fmt_num(dz)
        ));
        id
    }

    fn push_surf(&mut self, mnem: &str, coeffs: &[f64]) -> i64 {
        let id = self.alloc_surf();
        let cstr: Vec<String> = coeffs.iter().map(|&v| fmt_num(v)).collect();
        self.surfaces
            .push(format!("{id} {mnem} {}", cstr.join(" ")));
        id
    }

    fn push_cell(&mut self, mat: i64, region: &str, u: Option<i64>, comment: &str) {
        let cid = self.alloc_cell();
        // Use negative g/cm^3 density when extracted from LIB:/MIX:; otherwise keep
        // positive placeholder 1 without Mn cards so mass stays unset.
        let rho = if mat <= 0 {
            String::new()
        } else if let Some(&d) = self.densities.get(&mat) {
            format!(" {}", fmt_num(d))
        } else {
            " 1".to_string()
        };
        let u_clause = u.map_or(String::new(), |uv| format!(" u={uv}"));
        self.cells.push(format!(
            "{cid} {mat}{rho} {region}{u_clause} imp:n=1 $ {comment}"
        ));
    }
}

fn parse_lib_mix_densities(toks: &[String]) -> HashMap<i64, f64> {
    let mut out = HashMap::new();
    let mut i = 0usize;
    while i < toks.len() {
        let is_lib_or_mix = toks.get(i + 1).is_some_and(|t| t == ":=")
            && toks
                .get(i + 2)
                .is_some_and(|t| t.eq_ignore_ascii_case("LIB:") || t.eq_ignore_ascii_case("MIX:"));
        if !is_lib_or_mix {
            i += 1;
            continue;
        }
        i += 3;
        while i < toks.len() && toks[i] != ";" {
            if toks[i].eq_ignore_ascii_case("MIX") {
                if let Some(mid) = toks.get(i + 1).and_then(|t| t.parse::<i64>().ok()) {
                    i += 2;
                    let start = i;
                    while i < toks.len() && toks[i] != ";" && !toks[i].eq_ignore_ascii_case("MIX") {
                        i += 1;
                    }
                    let slice = &toks[start..i];
                    let mut dens: Option<f64> = None;
                    for k in 0..slice.len() {
                        if slice[k].eq_ignore_ascii_case("DENS")
                            || slice[k].eq_ignore_ascii_case("RHO")
                        {
                            if let Some(d) = slice
                                .get(k + 1)
                                .and_then(|t| t.parse::<f64>().ok())
                                .filter(|&v| v > 0.0)
                            {
                                dens = Some(-d);
                                break;
                            }
                        }
                    }
                    if dens.is_none() {
                        let first_f = slice.first().and_then(|t| t.parse::<f64>().ok());
                        let second_f = slice.get(1).and_then(|t| t.parse::<f64>().ok());
                        if let (Some(_temp), Some(d)) = (first_f, second_f) {
                            if d > 0.0 {
                                dens = Some(-d);
                            }
                        }
                    }
                    if let Some(d) = dens {
                        out.insert(mid, d);
                    }
                    continue;
                }
            }
            i += 1;
        }
        if i < toks.len() && toks[i] == ";" {
            i += 1;
        }
    }
    out
}

fn bounds_from_mesh(mesh: &[f64], label: &str) -> Result<(f64, f64), DragonError> {
    if mesh.len() < 2 {
        return Err(DragonError::Parse(format!(
            "{label} requires at least 2 monotonically increasing coordinates"
        )));
    }
    for w in mesh.windows(2) {
        if !(w[0] < w[1]) {
            return Err(DragonError::Parse(format!(
                "{label} coordinates must strictly increase: {} >= {}",
                w[0], w[1]
            )));
        }
    }
    Ok((mesh[0], mesh[mesh.len() - 1]))
}

fn validate_radii(radii: &[f64], name: &str) -> Result<(), DragonError> {
    for w in radii.windows(2) {
        if !(w[0] < w[1]) {
            return Err(DragonError::Parse(format!(
                "`{name}` RADIUS entries must strictly increase: {} >= {}",
                w[0], w[1]
            )));
        }
    }
    Ok(())
}

type GeomSpan = ([f64; 2], [f64; 2], Vec<f64>);

/// Center `(cx, cy, cz)` and bounding box of a single pin/cell geometry.
fn geom_span(g: &DragonGeom) -> Result<GeomSpan, DragonError> {
    let (x0, x1) = bounds_from_mesh(&g.meshx, &format!("{} MESHX", g.name))?;
    let (y0, y1) = bounds_from_mesh(&g.meshy, &format!("{} MESHY", g.name))?;
    let z = if g.meshz.is_empty() {
        vec![-10.0, 10.0]
    } else {
        bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
        g.meshz.clone()
    };
    Ok(([x0, x1], [y0, y1], z))
}

fn expand_linear_mesh(
    nodes: &[f64],
    splits: &[i64],
    label: &str,
) -> Result<(Vec<f64>, Vec<usize>), DragonError> {
    let orig_n = nodes.len() - 1;
    if splits.is_empty() {
        return Ok((nodes.to_vec(), (0..orig_n).collect()));
    }
    if splits.len() != orig_n {
        return Err(DragonError::Parse(format!(
            "{label} split count ({}) does not match interval count ({orig_n})",
            splits.len()
        )));
    }
    let mut out = Vec::with_capacity(orig_n * 2 + 1);
    let mut parents = Vec::with_capacity(orig_n * 2);
    out.push(nodes[0]);
    for (i, &s) in splits.iter().enumerate() {
        if s == 0 {
            return Err(DragonError::Parse(format!(
                "{label} split factor must be non-zero"
            )));
        }
        let m = s.unsigned_abs() as usize;
        let a = nodes[i];
        let b = nodes[i + 1];
        for k in 1..=m {
            let v = if k == m {
                b
            } else {
                a + (b - a) * (k as f64 / m as f64)
            };
            out.push(v);
            parents.push(i);
        }
    }
    Ok((out, parents))
}

/// Expand concentric DRAGON5 `RADIUS` entries using `SPLITR`: positive values
/// subdivide each ring into equal-area concentric sub-rings; negative values
/// subdivide into equal-radius sub-rings.
fn expand_radii(
    radii: &[f64],
    splits: &[i64],
    name: &str,
) -> Result<(Vec<f64>, Vec<usize>), DragonError> {
    if splits.is_empty() {
        return Ok((radii.to_vec(), (0..radii.len()).collect()));
    }
    if splits.len() != radii.len() {
        return Err(DragonError::Parse(format!(
            "`{name}` SPLITR count ({}) does not match RADIUS count ({})",
            splits.len(),
            radii.len()
        )));
    }
    let mut out = Vec::with_capacity(radii.len() * 2);
    let mut parents = Vec::with_capacity(radii.len() * 2);
    for (i, &s) in splits.iter().enumerate() {
        if s == 0 {
            return Err(DragonError::Parse(format!(
                "`{name}` SPLITR entry must be non-zero"
            )));
        }
        let r_prev = if i == 0 { 0.0 } else { radii[i - 1] };
        let r_cur = radii[i];
        let m = s.unsigned_abs() as usize;
        for k in 1..=m {
            let rk = if k == m {
                r_cur
            } else if s > 0 {
                let frac = k as f64 / m as f64;
                (r_prev * r_prev + frac * (r_cur * r_cur - r_prev * r_prev)).sqrt()
            } else {
                let frac = k as f64 / m as f64;
                r_prev + (r_cur - r_prev) * frac
            };
            out.push(rk);
            parents.push(i);
        }
    }
    Ok((out, parents))
}

fn emit_carcel(
    g: &DragonGeom,
    em: &mut McnpEmitter,
    in_univ: Option<i64>,
    center_local: bool,
) -> Result<Option<[i64; 6]>, DragonError> {
    let ([x0, x1], [y0, y1], raw_znodes) = geom_span(g)?;
    validate_radii(&g.radii, &g.name)?;
    let orig_nz = raw_znodes.len() - 1;
    let orig_nr = g.radii.len();
    let orig_nx = g.meshx.len() - 1;
    let orig_ny = g.meshy.len() - 1;

    let (xnodes, x_parents) =
        expand_linear_mesh(&g.meshx, &g.splitx, &format!("{} MESHX", g.name))?;
    let (ynodes, y_parents) =
        expand_linear_mesh(&g.meshy, &g.splity, &format!("{} MESHY", g.name))?;
    let (znodes, z_parents) =
        expand_linear_mesh(&raw_znodes, &g.splitz, &format!("{} MESHZ", g.name))?;
    let (radii, r_parents) = expand_radii(&g.radii, &g.splitr, &g.name)?;

    let nx = xnodes.len() - 1;
    let ny = ynodes.len() - 1;
    let nz = znodes.len() - 1;
    let nr = radii.len();

    let shift_x = if center_local { 0.5 * (x0 + x1) } else { 0.0 };
    let shift_y = if center_local { 0.5 * (y0 + y1) } else { 0.0 };
    let shift_z = if center_local {
        0.5 * (znodes[0] + *znodes.last().unwrap())
    } else {
        0.0
    };
    let cx = 0.5 * (x0 + x1) - shift_x + g.offcenter[0];
    let cy = 0.5 * (y0 + y1) - shift_y + g.offcenter[1];

    let unsplit_simple = (orig_nr + 1) * orig_nz;
    let unsplit_quad = (orig_nr + 1) * orig_nx * orig_ny * orig_nz;
    let split_simple = (nr + 1) * nz;
    let split_quad = (nr + 1) * nx * ny * nz;

    #[derive(Clone, Copy)]
    enum CarcelMixMode {
        UnsplitSimple,
        SplitSimple,
        UnsplitQuad,
        SplitQuad,
    }

    let mix_mode = if g.mix.len() == unsplit_simple && nx == 1 && ny == 1 {
        CarcelMixMode::UnsplitSimple
    } else if g.mix.len() == split_simple && nx == 1 && ny == 1 {
        CarcelMixMode::SplitSimple
    } else if g.mix.len() == unsplit_simple && orig_nx * orig_ny == 1 {
        CarcelMixMode::UnsplitSimple
    } else if g.mix.len() == unsplit_quad && orig_nx * orig_ny > 1 {
        CarcelMixMode::UnsplitQuad
    } else if g.mix.len() == split_simple {
        CarcelMixMode::SplitSimple
    } else if g.mix.len() == split_quad && nx * ny > 1 {
        CarcelMixMode::SplitQuad
    } else {
        return Err(DragonError::Parse(format!(
            "CARCEL `{}` MIX has {} entries, expected {unsplit_simple} ({} rings + moderator across {orig_nz} z-slices){}",
            g.name,
            g.mix.len(),
            orig_nr,
            if nx * ny > 1 || orig_nx * orig_ny > 1 {
                format!(" or {unsplit_quad} / {split_quad} for subdivided mesh")
            } else if split_simple != unsplit_simple {
                format!(" or {split_simple} for SPLITR/SPLITZ rings")
            } else {
                String::new()
            }
        )));
    };

    let csurfs: Vec<i64> = radii
        .iter()
        .map(|&r| em.push_surf("c/z", &[cx, cy, r]))
        .collect();
    let xsurfs: Vec<i64> = xnodes
        .iter()
        .map(|&x| em.push_surf("px", &[x - shift_x]))
        .collect();
    let ysurfs: Vec<i64> = ynodes
        .iter()
        .map(|&y| em.push_surf("py", &[y - shift_y]))
        .collect();
    let zsurfs: Vec<i64> = znodes
        .iter()
        .map(|&z| em.push_surf("pz", &[z - shift_z]))
        .collect();

    if nx == 1
        && ny == 1
        && matches!(
            mix_mode,
            CarcelMixMode::UnsplitSimple | CarcelMixMode::SplitSimple
        )
    {
        let bx_lo = xsurfs[0];
        let bx_hi = *xsurfs.last().unwrap();
        let by_lo = ysurfs[0];
        let by_hi = *ysurfs.last().unwrap();
        for iz in 0..nz {
            let zbox = format!("{} -{}", zsurfs[iz], zsurfs[iz + 1]);
            for ir in 0..nr {
                let mid = match mix_mode {
                    CarcelMixMode::UnsplitSimple => {
                        g.mix[z_parents[iz] * (orig_nr + 1) + r_parents[ir]]
                    }
                    CarcelMixMode::SplitSimple => g.mix[iz * (nr + 1) + ir],
                    _ => unreachable!(),
                };
                let rad_expr = if ir == 0 {
                    format!("-{} {bx_lo} -{bx_hi} {by_lo} -{by_hi}", csurfs[0])
                } else {
                    format!(
                        "{} -{} {bx_lo} -{bx_hi} {by_lo} -{by_hi}",
                        csurfs[ir - 1],
                        csurfs[ir]
                    )
                };
                em.push_cell(
                    mid,
                    &format!("{rad_expr} {zbox}"),
                    in_univ,
                    &format!("{} ring {ir} z={iz} mix={mid}", g.name),
                );
            }
            let mod_mid = match mix_mode {
                CarcelMixMode::UnsplitSimple => g.mix[z_parents[iz] * (orig_nr + 1) + orig_nr],
                CarcelMixMode::SplitSimple => g.mix[iz * (nr + 1) + nr],
                _ => unreachable!(),
            };
            let outer = if let Some(&last_c) = csurfs.last() {
                format!("{last_c} {bx_lo} -{bx_hi} {by_lo} -{by_hi} {zbox}")
            } else {
                format!("{bx_lo} -{bx_hi} {by_lo} -{by_hi} {zbox}")
            };
            em.push_cell(
                mod_mid,
                &outer,
                in_univ,
                &format!("{} moderator z={iz} mix={mod_mid}", g.name),
            );
        }
    } else {
        // Subdivided quadrant CARCEL
        for iz in 0..nz {
            let zbox = format!("{} -{}", zsurfs[iz], zsurfs[iz + 1]);
            for iy in 0..ny {
                for ix in 0..nx {
                    let qbox = format!(
                        "{} -{} {} -{} {zbox}",
                        xsurfs[ix],
                        xsurfs[ix + 1],
                        ysurfs[iy],
                        ysurfs[iy + 1]
                    );
                    let cell_mix = |ring_or_mod: Option<usize>| -> i64 {
                        match mix_mode {
                            CarcelMixMode::UnsplitSimple => {
                                let r_idx = ring_or_mod.map_or(orig_nr, |ir| r_parents[ir]);
                                g.mix[z_parents[iz] * (orig_nr + 1) + r_idx]
                            }
                            CarcelMixMode::SplitSimple => {
                                let r_idx = ring_or_mod.unwrap_or(nr);
                                g.mix[iz * (nr + 1) + r_idx]
                            }
                            CarcelMixMode::UnsplitQuad => {
                                let q = (z_parents[iz] * orig_ny + y_parents[iy]) * orig_nx
                                    + x_parents[ix];
                                let r_idx = ring_or_mod.map_or(orig_nr, |ir| r_parents[ir]);
                                g.mix[q * (orig_nr + 1) + r_idx]
                            }
                            CarcelMixMode::SplitQuad => {
                                let q = (iz * ny + iy) * nx + ix;
                                let r_idx = ring_or_mod.unwrap_or(nr);
                                g.mix[q * (nr + 1) + r_idx]
                            }
                        }
                    };
                    for ir in 0..nr {
                        let mid = cell_mix(Some(ir));
                        let rad = if ir == 0 {
                            format!("-{} {qbox}", csurfs[0])
                        } else {
                            format!("{} -{} {qbox}", csurfs[ir - 1], csurfs[ir])
                        };
                        em.push_cell(
                            mid,
                            &rad,
                            in_univ,
                            &format!("{} ({ix},{iy},{iz}) ring {ir} mix={mid}", g.name),
                        );
                    }
                    let mod_mid = cell_mix(None);
                    let outer = if let Some(&last_c) = csurfs.last() {
                        format!("{last_c} {qbox}")
                    } else {
                        qbox
                    };
                    em.push_cell(
                        mod_mid,
                        &outer,
                        in_univ,
                        &format!("{} ({ix},{iy},{iz}) mod mix={mod_mid}", g.name),
                    );
                }
            }
        }
    }

    if in_univ.is_none() {
        Ok(Some([
            xsurfs[0],
            *xsurfs.last().unwrap(),
            ysurfs[0],
            *ysurfs.last().unwrap(),
            zsurfs[0],
            *zsurfs.last().unwrap(),
        ]))
    } else {
        Ok(None)
    }
}

fn emit_tube(g: &DragonGeom, em: &mut McnpEmitter) -> Result<Vec<String>, DragonError> {
    emit_tube_into(g, em, None, false)
}

fn emit_tube_into(
    g: &DragonGeom,
    em: &mut McnpEmitter,
    u: Option<i64>,
    center_local: bool,
) -> Result<Vec<String>, DragonError> {
    validate_radii(&g.radii, &g.name)?;
    if g.radii.is_empty() {
        return Err(DragonError::Parse(format!(
            "TUBE `{}` requires at least one positive RADIUS",
            g.name
        )));
    }
    let raw_znodes = if g.meshz.is_empty() {
        vec![-10.0, 10.0]
    } else {
        bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
        g.meshz.clone()
    };
    let orig_nr = g.radii.len();
    let orig_nz = raw_znodes.len() - 1;
    let (radii, r_parents) = expand_radii(&g.radii, &g.splitr, &g.name)?;
    let (mut znodes, z_parents) =
        expand_linear_mesh(&raw_znodes, &g.splitz, &format!("{} MESHZ", g.name))?;
    if center_local {
        let shift_z = 0.5 * (znodes[0] + *znodes.last().unwrap());
        for z in &mut znodes {
            *z -= shift_z;
        }
    }
    let nr = radii.len();
    let nz = znodes.len() - 1;
    let unsplit_expected = orig_nr * orig_nz;
    let split_expected = nr * nz;
    let use_split_mix = if g.mix.len() == unsplit_expected {
        false
    } else if g.mix.len() == split_expected {
        true
    } else {
        return Err(DragonError::Parse(format!(
            "TUBE `{}` MIX has {} entries, expected {unsplit_expected} ({orig_nr} rings x {orig_nz} z-slices){}",
            g.name,
            g.mix.len(),
            if split_expected != unsplit_expected {
                format!(" or {split_expected} for SPLITR/SPLITZ")
            } else {
                String::new()
            }
        )));
    };

    let csurfs: Vec<i64> = radii.iter().map(|&r| em.push_surf("cz", &[r])).collect();
    let zsurfs: Vec<i64> = znodes.iter().map(|&z| em.push_surf("pz", &[z])).collect();
    for iz in 0..nz {
        let zbox = format!("{} -{}", zsurfs[iz], zsurfs[iz + 1]);
        for ir in 0..nr {
            let mid = if use_split_mix {
                g.mix[iz * nr + ir]
            } else {
                g.mix[z_parents[iz] * orig_nr + r_parents[ir]]
            };
            let expr = if ir == 0 {
                format!("-{} {zbox}", csurfs[0])
            } else {
                format!("{} -{} {zbox}", csurfs[ir - 1], csurfs[ir])
            };
            em.push_cell(
                mid,
                &expr,
                u,
                &format!("{} TUBE ring {ir} mix={mid}", g.name),
            );
        }
    }
    if u.is_some() {
        let outer_void = format!(
            "({} : -{} : {})",
            csurfs.last().unwrap(),
            zsurfs[0],
            zsurfs.last().unwrap()
        );
        em.push_cell(0, &outer_void, u, &format!("{} TUBE outer void", g.name));
    }

    Ok(vec![
        csurfs.last().unwrap().to_string(),
        format!("-{}", zsurfs[0]),
        zsurfs.last().unwrap().to_string(),
    ])
}

fn emit_hexcel(g: &DragonGeom, em: &mut McnpEmitter) -> Result<String, DragonError> {
    emit_hexcel_into(g, em, None, false)
}

fn emit_hexcel_into(
    g: &DragonGeom,
    em: &mut McnpEmitter,
    u: Option<i64>,
    center_local: bool,
) -> Result<String, DragonError> {
    let side = g
        .side
        .ok_or_else(|| DragonError::Parse(format!("HEXCEL `{}` missing SIDE parameter", g.name)))?;
    validate_radii(&g.radii, &g.name)?;
    let raw_znodes = if g.meshz.is_empty() {
        vec![-10.0, 10.0]
    } else {
        bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
        g.meshz.clone()
    };
    let orig_nr = g.radii.len();
    let orig_nz = raw_znodes.len() - 1;
    let (radii, r_parents) = expand_radii(&g.radii, &g.splitr, &g.name)?;
    let (mut znodes, z_parents) =
        expand_linear_mesh(&raw_znodes, &g.splitz, &format!("{} MESHZ", g.name))?;
    if center_local {
        let shift_z = 0.5 * (znodes[0] + *znodes.last().unwrap());
        for z in &mut znodes {
            *z -= shift_z;
        }
    }
    let nr = radii.len();
    let nz = znodes.len() - 1;
    let unsplit_expected = (orig_nr + 1) * orig_nz;
    let split_expected = (nr + 1) * nz;
    let use_split_mix = if g.mix.len() == unsplit_expected {
        false
    } else if g.mix.len() == split_expected {
        true
    } else {
        return Err(DragonError::Parse(format!(
            "HEXCEL `{}` MIX has {} entries, expected {unsplit_expected} ({orig_nr} rings + moderator across {orig_nz} z-slices){}",
            g.name,
            g.mix.len(),
            if split_expected != unsplit_expected {
                format!(" or {split_expected} for SPLITR/SPLITZ")
            } else {
                String::new()
            }
        )));
    };

    let z0 = znodes[0];
    let dz = *znodes.last().unwrap() - z0;
    let r_flat = side * 3.0_f64.sqrt() * 0.5;
    let hex_surf = em.push_surf("rhp", &[0.0, 0.0, z0, 0.0, 0.0, dz, r_flat, 0.0, 0.0]);
    let csurfs: Vec<i64> = radii.iter().map(|&r| em.push_surf("cz", &[r])).collect();
    let zsurfs: Vec<i64> = znodes.iter().map(|&z| em.push_surf("pz", &[z])).collect();

    for iz in 0..nz {
        let zbox = if u.is_some() {
            format!("{} -{}", zsurfs[iz], zsurfs[iz + 1])
        } else {
            format!("{} -{} -{hex_surf}", zsurfs[iz], zsurfs[iz + 1])
        };
        for ir in 0..nr {
            let mid = if use_split_mix {
                g.mix[iz * (nr + 1) + ir]
            } else {
                g.mix[z_parents[iz] * (orig_nr + 1) + r_parents[ir]]
            };
            let expr = if ir == 0 {
                format!("-{} {zbox}", csurfs[0])
            } else {
                format!("{} -{} {zbox}", csurfs[ir - 1], csurfs[ir])
            };
            em.push_cell(
                mid,
                &expr,
                u,
                &format!("{} HEXCEL ring {ir} mix={mid}", g.name),
            );
        }
        let mod_mid = if use_split_mix {
            g.mix[iz * (nr + 1) + nr]
        } else {
            g.mix[z_parents[iz] * (orig_nr + 1) + orig_nr]
        };
        let outer = if let Some(&last_c) = csurfs.last() {
            format!("{last_c} {zbox}")
        } else {
            zbox
        };
        em.push_cell(
            mod_mid,
            &outer,
            u,
            &format!("{} HEXCEL mod mix={mod_mid}", g.name),
        );
    }

    Ok(hex_surf.to_string())
}

fn sub_span(
    g: &DragonGeom,
    global_subs: &HashMap<String, &DragonGeom>,
) -> Result<GeomSpan, DragonError> {
    match g.kind {
        DragonKind::Carcel => geom_span(g),
        DragonKind::Tube => {
            validate_radii(&g.radii, &g.name)?;
            let r = *g
                .radii
                .last()
                .ok_or_else(|| DragonError::Parse(format!("TUBE `{}` requires RADIUS", g.name)))?;
            let z = if g.meshz.is_empty() {
                vec![-10.0, 10.0]
            } else {
                bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
                g.meshz.clone()
            };
            Ok(([-r, r], [-r, r], z))
        }
        DragonKind::Hexcel => {
            let side = g.side.ok_or_else(|| {
                DragonError::Parse(format!("HEXCEL `{}` missing SIDE parameter", g.name))
            })?;
            let half_flat = side * 3.0_f64.sqrt() * 0.5;
            let z = if g.meshz.is_empty() {
                vec![-10.0, 10.0]
            } else {
                bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
                g.meshz.clone()
            };
            Ok(([-half_flat, half_flat], [-side, side], z))
        }
        DragonKind::Car2d { nx, ny } => {
            let (x0, x1) = if !g.meshx.is_empty() {
                bounds_from_mesh(&g.meshx, &format!("{} MESHX", g.name))?
            } else if let Some(first) = g.cells.first().and_then(|c| {
                let k = c.to_ascii_uppercase();
                global_subs.get(&k).copied().or_else(|| g.sub_geoms.get(&k))
            }) {
                let (xs, _, _) = sub_span(first, global_subs)?;
                (0.0, nx as f64 * (xs[1] - xs[0]))
            } else {
                (0.0, nx as f64)
            };
            let (y0, y1) = if !g.meshy.is_empty() {
                bounds_from_mesh(&g.meshy, &format!("{} MESHY", g.name))?
            } else if let Some(first) = g.cells.first().and_then(|c| {
                let k = c.to_ascii_uppercase();
                global_subs.get(&k).copied().or_else(|| g.sub_geoms.get(&k))
            }) {
                let (_, ys, _) = sub_span(first, global_subs)?;
                (0.0, ny as f64 * (ys[1] - ys[0]))
            } else {
                (0.0, ny as f64)
            };
            let z = if g.meshz.is_empty() {
                vec![-10.0, 10.0]
            } else {
                bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
                g.meshz.clone()
            };
            Ok(([x0, x1], [y0, y1], z))
        }
        DragonKind::Car3d { nx, ny, nz } => {
            let (x0, x1) = if !g.meshx.is_empty() {
                bounds_from_mesh(&g.meshx, &format!("{} MESHX", g.name))?
            } else {
                (0.0, nx as f64)
            };
            let (y0, y1) = if !g.meshy.is_empty() {
                bounds_from_mesh(&g.meshy, &format!("{} MESHY", g.name))?
            } else {
                (0.0, ny as f64)
            };
            let z = if g.meshz.is_empty() {
                vec![-10.0, -10.0 + nz as f64 * 20.0]
            } else {
                bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
                g.meshz.clone()
            };
            Ok(([x0, x1], [y0, y1], z))
        }
        DragonKind::Hex2d | DragonKind::Hex3d => Err(DragonError::Parse(format!(
            "`{}` cannot be nested as a Cartesian sub-cell",
            g.name
        ))),
    }
}

fn is_nonuniform_mesh(nodes: &[f64]) -> bool {
    if nodes.len() < 3 {
        return false;
    }
    let w0 = nodes[1] - nodes[0];
    nodes.windows(2).any(|w| ((w[1] - w[0]) - w0).abs() > 1e-6)
}

fn emit_sub_universe(
    sub: &DragonGeom,
    uid: i64,
    em: &mut McnpEmitter,
    global_subs: &HashMap<String, DragonGeom>,
) -> Result<(), DragonError> {
    match sub.kind {
        DragonKind::Carcel => {
            emit_carcel(sub, em, Some(uid), true)?;
        }
        DragonKind::Tube => {
            emit_tube_into(sub, em, Some(uid), true)?;
        }
        DragonKind::Hexcel => {
            emit_hexcel_into(sub, em, Some(uid), true)?;
        }
        DragonKind::Car2d { nx, ny } => {
            emit_cartesian_grid(sub, [nx, ny, 1], em, global_subs, Some(uid), true)?;
        }
        DragonKind::Car3d { nx, ny, nz } => {
            emit_cartesian_grid(sub, [nx, ny, nz], em, global_subs, Some(uid), true)?;
        }
        DragonKind::Hex2d | DragonKind::Hex3d => {
            return Err(DragonError::Parse(format!(
                "nested hexagonal sub-grid `{}` is not supported inside Cartesian grid",
                sub.name
            )));
        }
    }
    Ok(())
}

fn emit_cartesian_grid(
    g: &DragonGeom,
    [nx, ny, nz]: [usize; 3],
    em: &mut McnpEmitter,
    global_subs: &HashMap<String, DragonGeom>,
    u: Option<i64>,
    center_local: bool,
) -> Result<[i64; 6], DragonError> {
    if !g.cells.is_empty() {
        // Heterogeneous lattice or non-uniform grid referenced via `CELL U1 U2 ...`
        let expected = nx * ny * nz;
        if g.cells.len() != expected {
            return Err(DragonError::Parse(format!(
                "`{}` CELL list has {} entries, expected {expected} ({nx}x{ny}x{nz})",
                g.name,
                g.cells.len()
            )));
        }

        let mut merged_subs: HashMap<String, &DragonGeom> = HashMap::new();
        for (k, v) in global_subs {
            merged_subs.insert(k.clone(), v);
        }
        for (k, v) in &g.sub_geoms {
            merged_subs.insert(k.clone(), v);
        }

        let mut univ_by_name: HashMap<String, i64> = HashMap::new();
        let mut pitch: Option<[f64; 3]> = None;
        let mut sub_spans: HashMap<String, [f64; 3]> = HashMap::new();

        for cname in &g.cells {
            let key = cname.to_ascii_uppercase();
            if univ_by_name.contains_key(&key) {
                continue;
            }
            let Some(&sub) = merged_subs.get(&key) else {
                return Err(DragonError::Parse(format!(
                    "`{}` references undefined sub-geometry `{cname}`",
                    g.name
                )));
            };
            if matches!(
                sub.kind,
                DragonKind::Hex2d | DragonKind::Hex3d | DragonKind::Hexcel
            ) {
                return Err(DragonError::Parse(format!(
                    "`{}` references hexagonal sub-geometry `{cname}` ({:?}) inside Cartesian grid",
                    g.name, sub.kind
                )));
            }
            let ([x0, x1], [y0, y1], znodes) = sub_span(sub, &merged_subs)?;
            let dx = x1 - x0;
            let dy = y1 - y0;
            let dz = *znodes.last().unwrap() - znodes[0];
            if pitch.is_none() {
                pitch = Some([dx, dy, dz]);
            }
            sub_spans.insert(key.clone(), [dx, dy, dz]);
            let uid = em.alloc_univ();
            emit_sub_universe(sub, uid, em, global_subs)?;
            univ_by_name.insert(key, uid);
        }

        let [px, py, pz] = pitch.unwrap_or([1.0, 1.0, 20.0]);
        let has_explicit_x = g.meshx.len() == nx + 1;
        let has_explicit_y = g.meshy.len() == ny + 1;
        let has_explicit_z = g.meshz.len() == nz + 1;
        if has_explicit_x {
            bounds_from_mesh(&g.meshx, &format!("{} MESHX", g.name))?;
        }
        if has_explicit_y {
            bounds_from_mesh(&g.meshy, &format!("{} MESHY", g.name))?;
        }
        if has_explicit_z {
            bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
        }

        let uniform_x: Vec<f64> = if has_explicit_x {
            g.meshx.clone()
        } else {
            let x0 = g.meshx.first().copied().unwrap_or(0.0);
            (0..=nx).map(|k| x0 + k as f64 * px).collect()
        };
        let uniform_y: Vec<f64> = if has_explicit_y {
            g.meshy.clone()
        } else {
            let y0 = g.meshy.first().copied().unwrap_or(0.0);
            (0..=ny).map(|k| y0 + k as f64 * py).collect()
        };
        let uniform_z: Vec<f64> = if has_explicit_z {
            g.meshz.clone()
        } else {
            let z0 = g.meshz.first().copied().unwrap_or(-0.5 * pz);
            (0..=nz).map(|k| z0 + k as f64 * pz).collect()
        };

        let shift_x = if center_local {
            0.5 * (uniform_x[0] + *uniform_x.last().unwrap())
        } else {
            0.0
        };
        let shift_y = if center_local {
            0.5 * (uniform_y[0] + *uniform_y.last().unwrap())
        } else {
            0.0
        };
        let shift_z = if center_local {
            0.5 * (uniform_z[0] + *uniform_z.last().unwrap())
        } else {
            0.0
        };

        let nonuniform = is_nonuniform_mesh(&uniform_x)
            || is_nonuniform_mesh(&uniform_y)
            || is_nonuniform_mesh(&uniform_z);

        if nonuniform {
            let xsurfs: Vec<i64> = uniform_x
                .iter()
                .map(|&x| em.push_surf("px", &[x - shift_x]))
                .collect();
            let ysurfs: Vec<i64> = uniform_y
                .iter()
                .map(|&y| em.push_surf("py", &[y - shift_y]))
                .collect();
            let zsurfs: Vec<i64> = uniform_z
                .iter()
                .map(|&z| em.push_surf("pz", &[z - shift_z]))
                .collect();
            let u_clause = u.map_or(String::new(), |uv| format!(" u={uv}"));
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let cname = &g.cells[(iz * ny + iy) * nx + ix];
                        let sub_uid = univ_by_name[&cname.to_ascii_uppercase()];
                        let cx = 0.5 * (uniform_x[ix] + uniform_x[ix + 1]) - shift_x;
                        let cy = 0.5 * (uniform_y[iy] + uniform_y[iy + 1]) - shift_y;
                        let cz = 0.5 * (uniform_z[iz] + uniform_z[iz + 1]) - shift_z;
                        let tr_id = em.alloc_tr(cx, cy, cz);
                        let cid = em.alloc_cell();
                        em.cells.push(format!(
                            "{cid} 0 {} -{} {} -{} {} -{}{} fill={sub_uid} ({tr_id}) imp:n=1 $ {} slot ({ix},{iy},{iz})",
                            xsurfs[ix],
                            xsurfs[ix + 1],
                            ysurfs[iy],
                            ysurfs[iy + 1],
                            zsurfs[iz],
                            zsurfs[iz + 1],
                            u_clause,
                            g.name,
                        ));
                    }
                }
            }
            return Ok([
                xsurfs[0],
                *xsurfs.last().unwrap(),
                ysurfs[0],
                *ysurfs.last().unwrap(),
                zsurfs[0],
                *zsurfs.last().unwrap(),
            ]);
        }

        let u_lat = em.alloc_univ();
        let x_origin = uniform_x[0] - shift_x;
        let y_origin = uniform_y[0] - shift_y;
        let z_origin = uniform_z[0] - shift_z;

        let ux0 = em.push_surf("px", &[-0.5 * px]);
        let ux1 = em.push_surf("px", &[0.5 * px]);
        let uy0 = em.push_surf("py", &[-0.5 * py]);
        let uy1 = em.push_surf("py", &[0.5 * py]);
        let uz0 = em.push_surf("pz", &[-0.5 * pz]);
        let uz1 = em.push_surf("pz", &[0.5 * pz]);

        let lat_cid = em.alloc_cell();
        let fills: Vec<String> = g
            .cells
            .iter()
            .map(|c| univ_by_name[&c.to_ascii_uppercase()].to_string())
            .collect();
        em.cells.push(format!(
            "{lat_cid} 0 -{ux1} {ux0} -{uy1} {uy0} -{uz1} {uz0} u={u_lat} lat=1 imp:n=1 fill=0:{} 0:{} 0:{} {}",
            nx - 1,
            ny - 1,
            nz - 1,
            fills.join(" ")
        ));

        let gx0 = em.push_surf("px", &[x_origin]);
        let gx1 = em.push_surf("px", &[x_origin + nx as f64 * px]);
        let gy0 = em.push_surf("py", &[y_origin]);
        let gy1 = em.push_surf("py", &[y_origin + ny as f64 * py]);
        let gz0 = em.push_surf("pz", &[z_origin]);
        let gz1 = em.push_surf("pz", &[z_origin + nz as f64 * pz]);

        let tr_id = em.alloc_tr(
            x_origin + 0.5 * px,
            y_origin + 0.5 * py,
            z_origin + 0.5 * pz,
        );
        let env_cid = em.alloc_cell();
        let u_clause = u.map_or(String::new(), |uv| format!(" u={uv}"));
        em.cells.push(format!(
            "{env_cid} 0 {gx0} -{gx1} {gy0} -{gy1} {gz0} -{gz1}{u_clause} fill={u_lat} ({tr_id}) imp:n=1 $ {} assembly",
            g.name
        ));

        return Ok([gx0, gx1, gy0, gy1, gz0, gz1]);
    }

    // Homogeneous grid with MIX
    let (mut xnodes, x_parents) =
        expand_linear_mesh(&g.meshx, &g.splitx, &format!("{} MESHX", g.name))?;
    let (mut ynodes, y_parents) =
        expand_linear_mesh(&g.meshy, &g.splity, &format!("{} MESHY", g.name))?;
    let raw_znodes = if g.meshz.is_empty() {
        vec![-10.0, 10.0]
    } else {
        if g.meshz.len() != nz + 1 {
            return Err(DragonError::Parse(format!(
                "`{}` expects {} MESHZ nodes",
                g.name,
                nz + 1
            )));
        }
        bounds_from_mesh(&g.meshz, "MESHZ")?;
        g.meshz.clone()
    };
    let (mut znodes, z_parents) =
        expand_linear_mesh(&raw_znodes, &g.splitz, &format!("{} MESHZ", g.name))?;

    if g.meshx.len() != nx + 1 || g.meshy.len() != ny + 1 {
        return Err(DragonError::Parse(format!(
            "`{}` expects {} MESHX nodes and {} MESHY nodes",
            g.name,
            nx + 1,
            ny + 1
        )));
    }
    bounds_from_mesh(&g.meshx, "MESHX")?;
    bounds_from_mesh(&g.meshy, "MESHY")?;

    if center_local {
        let sx = 0.5 * (xnodes[0] + *xnodes.last().unwrap());
        let sy = 0.5 * (ynodes[0] + *ynodes.last().unwrap());
        let sz = 0.5 * (znodes[0] + *znodes.last().unwrap());
        for v in &mut xnodes {
            *v -= sx;
        }
        for v in &mut ynodes {
            *v -= sy;
        }
        for v in &mut znodes {
            *v -= sz;
        }
    }

    let snx = xnodes.len() - 1;
    let sny = ynodes.len() - 1;
    let snz = znodes.len() - 1;
    let unsplit_expected = nx * ny * nz;
    let split_expected = snx * sny * snz;
    let use_split_mix = if g.mix.len() == unsplit_expected {
        false
    } else if g.mix.len() == split_expected {
        true
    } else {
        return Err(DragonError::Parse(format!(
            "`{}` MIX has {} entries, expected {unsplit_expected} ({nx}x{ny}x{nz}){}",
            g.name,
            g.mix.len(),
            if split_expected != unsplit_expected {
                format!(" or {split_expected} for SPLITX/SPLITY/SPLITZ")
            } else {
                String::new()
            }
        )));
    };

    let xsurfs: Vec<i64> = xnodes.iter().map(|&x| em.push_surf("px", &[x])).collect();
    let ysurfs: Vec<i64> = ynodes.iter().map(|&y| em.push_surf("py", &[y])).collect();
    let zsurfs: Vec<i64> = znodes.iter().map(|&z| em.push_surf("pz", &[z])).collect();

    for iz in 0..snz {
        for iy in 0..sny {
            for ix in 0..snx {
                let mid = if use_split_mix {
                    g.mix[(iz * sny + iy) * snx + ix]
                } else {
                    g.mix[(z_parents[iz] * ny + y_parents[iy]) * nx + x_parents[ix]]
                };
                let region = format!(
                    "{} -{} {} -{} {} -{}",
                    xsurfs[ix],
                    xsurfs[ix + 1],
                    ysurfs[iy],
                    ysurfs[iy + 1],
                    zsurfs[iz],
                    zsurfs[iz + 1]
                );
                em.push_cell(
                    mid,
                    &region,
                    u,
                    &format!("{} ({ix},{iy},{iz}) mix={mid}", g.name),
                );
            }
        }
    }

    Ok([
        xsurfs[0],
        *xsurfs.last().unwrap(),
        ysurfs[0],
        *ysurfs.last().unwrap(),
        zsurfs[0],
        *zsurfs.last().unwrap(),
    ])
}

fn hex_spiral_coords(n_cells: usize) -> (Vec<(i64, i64)>, i64) {
    let mut coords = Vec::with_capacity(n_cells);
    coords.push((0, 0));
    let mut ring = 1i64;
    let dirs = [(0, -1), (-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1)];
    while coords.len() < n_cells {
        let mut cur = (ring, 0);
        for &(di, dj) in &dirs {
            for _ in 0..ring {
                if coords.len() >= n_cells {
                    break;
                }
                coords.push(cur);
                cur = (cur.0 + di, cur.1 + dj);
            }
        }
        ring += 1;
    }
    let max_ring = (ring - 1).max(0);
    (coords, max_ring)
}

fn emit_hex_grid(
    g: &DragonGeom,
    is_3d: bool,
    em: &mut McnpEmitter,
    global_subs: &HashMap<String, DragonGeom>,
) -> Result<Vec<String>, DragonError> {
    let mut merged_subs: HashMap<String, &DragonGeom> = HashMap::new();
    for (k, v) in global_subs {
        merged_subs.insert(k.clone(), v);
    }
    for (k, v) in &g.sub_geoms {
        merged_subs.insert(k.clone(), v);
    }

    let znodes = if g.meshz.is_empty() {
        vec![-10.0, 10.0]
    } else {
        bounds_from_mesh(&g.meshz, &format!("{} MESHZ", g.name))?;
        g.meshz.clone()
    };
    let z0 = znodes[0];
    let z1 = *znodes.last().unwrap();
    let dz = z1 - z0;
    let z_mid = 0.5 * (z0 + z1);
    let nz = if is_3d { znodes.len() - 1 } else { 1 };

    let mut side = g.side;
    let slot_univs: Vec<i64> = if !g.cells.is_empty() {
        let mut univ_by_name: HashMap<String, i64> = HashMap::new();
        for cname in &g.cells {
            let key = cname.to_ascii_uppercase();
            if univ_by_name.contains_key(&key) {
                continue;
            }
            let Some(&sub) = merged_subs.get(&key) else {
                return Err(DragonError::Parse(format!(
                    "`{}` references undefined sub-geometry `{cname}`",
                    g.name
                )));
            };
            if side.is_none() {
                side = sub.side;
            }
            let uid = em.alloc_univ();
            emit_sub_universe(sub, uid, em, global_subs)?;
            univ_by_name.insert(key, uid);
        }
        g.cells
            .iter()
            .map(|c| univ_by_name[&c.to_ascii_uppercase()])
            .collect()
    } else if !g.mix.is_empty() {
        let mut univ_by_mix: HashMap<i64, i64> = HashMap::new();
        let big_s = em.push_surf("cz", &[1.0e5]);
        let mut out = Vec::with_capacity(g.mix.len());
        for &mid in &g.mix {
            let uid = *univ_by_mix.entry(mid).or_insert_with(|| {
                let u = em.alloc_univ();
                em.push_cell(
                    mid,
                    &format!("-{big_s}"),
                    Some(u),
                    &format!("{} hex mix={mid}", g.name),
                );
                u
            });
            out.push(uid);
        }
        out
    } else {
        return Err(DragonError::Parse(format!(
            "`{}` HEX grid requires either CELL or MIX entries",
            g.name
        )));
    };

    let side_val = side.ok_or_else(|| {
        DragonError::Parse(format!("HEX grid `{}` missing SIDE parameter", g.name))
    })?;
    let n_per_plane = (slot_univs.len() / nz.max(1)).max(1);
    let (coords, r_max) = hex_spiral_coords(n_per_plane);

    let sqrt3_half = 3.0_f64.sqrt() * 0.5;
    let hp = side_val * sqrt3_half;
    let s0 = em.push_surf("px", &[hp]);
    let s1 = em.push_surf("px", &[-hp]);
    let s2 = em.push_surf("p", &[0.5, sqrt3_half, 0.0, hp]);
    let s3 = em.push_surf("p", &[0.5, sqrt3_half, 0.0, -hp]);
    let s4 = em.push_surf("p", &[-0.5, sqrt3_half, 0.0, hp]);
    let s5 = em.push_surf("p", &[-0.5, sqrt3_half, 0.0, -hp]);

    let mut region = format!("-{s0} {s1} -{s2} {s3} -{s4} {s5}");
    let kz_len = if is_3d {
        let z_pitch = dz / nz as f64;
        let sz_hi = em.push_surf("pz", &[0.5 * z_pitch]);
        let sz_lo = em.push_surf("pz", &[-0.5 * z_pitch]);
        region.push_str(&format!(" -{sz_hi} {sz_lo}"));
        nz as i64
    } else {
        1
    };

    let u_lat = em.alloc_univ();
    let mut coord_to_slot: HashMap<(i64, i64), usize> = HashMap::new();
    for (idx, &c) in coords.iter().enumerate() {
        coord_to_slot.insert(c, idx);
    }
    let i_lo = -r_max;
    let i_hi = r_max;
    let j_lo = -r_max;
    let j_hi = r_max;
    let k_lo = 0i64;
    let k_hi = kz_len - 1;

    let mut fills = Vec::new();
    for k in k_lo..=k_hi {
        let plane_base = (k as usize) * n_per_plane;
        for j in j_lo..=j_hi {
            for i in i_lo..=i_hi {
                let target_u = coord_to_slot
                    .get(&(i, j))
                    .and_then(|&slot| slot_univs.get(plane_base + slot).copied())
                    .unwrap_or(u_lat);
                fills.push(target_u.to_string());
            }
        }
    }

    let lat_cid = em.alloc_cell();
    em.cells.push(format!(
        "{lat_cid} 0 {region} u={u_lat} lat=2 imp:n=1 fill={i_lo}:{i_hi} {j_lo}:{j_hi} {k_lo}:{k_hi} {}",
        fills.join(" ")
    ));

    let r_env = ((r_max + 1) as f64) * side_val * 2.0;
    let env_surf = em.push_surf("rcc", &[0.0, 0.0, z0, 0.0, 0.0, dz, r_env]);
    let env_cid = em.alloc_cell();
    let fill_clause = if z_mid.abs() > 1e-12 {
        let tr_id = em.alloc_tr(0.0, 0.0, z_mid);
        format!("fill={u_lat} ({tr_id})")
    } else {
        format!("fill={u_lat}")
    };
    em.cells.push(format!(
        "{env_cid} 0 -{env_surf} {fill_clause} imp:n=1 $ {} hex assembly",
        g.name
    ));
    Ok(vec![env_surf.to_string()])
}

/// Translate a DRAGON5 CLE-2000 input file containing `GEO:` definitions
/// into canonical MCNP input text and warnings.
pub fn dragon_to_mcnp_with_warnings(src: &str) -> Result<DragonTranslation, DragonError> {
    let toks = tokenize(src);
    let densities = parse_lib_mix_densities(&toks);
    let warnings: Vec<String> = Vec::new();
    let mut geoms: Vec<DragonGeom> = Vec::new();
    let mut i = 0usize;

    while i + 1 < toks.len() {
        if toks[i + 1] == ":="
            && toks
                .get(i + 2)
                .is_some_and(|t| t.eq_ignore_ascii_case("GEO:"))
        {
            let name = toks[i].clone();
            i += 3;
            geoms.push(parse_geo_block(name, &toks, &mut i)?);
        } else {
            i += 1;
        }
    }

    if geoms.is_empty() {
        return Err(DragonError::Parse(
            "no `:= GEO:` module definitions found in DRAGON5 input".into(),
        ));
    }

    let root = geoms.pop().unwrap();
    let mut global_subs = HashMap::new();
    for g in geoms {
        global_subs.insert(g.name.to_ascii_uppercase(), g);
    }
    if !global_subs.is_empty() {
        let referenced: HashSet<String> =
            root.cells.iter().map(|c| c.to_ascii_uppercase()).collect();
        let unreferenced: Vec<String> = global_subs
            .keys()
            .filter(|k| !referenced.contains(*k) && !root.sub_geoms.contains_key(*k))
            .cloned()
            .collect();
        if !unreferenced.is_empty() {
            return Err(DragonError::Parse(format!(
                "multiple independent `:= GEO:` modules found (unreferenced: {}); select or pass a single root geometry",
                unreferenced.join(", ")
            )));
        }
    }

    let mut em = McnpEmitter::new(densities);
    let ext_terms: Vec<String> = match root.kind {
        DragonKind::Carcel => {
            let b = emit_carcel(&root, &mut em, None, false)?.unwrap();
            vec![
                format!("-{}", b[0]),
                b[1].to_string(),
                format!("-{}", b[2]),
                b[3].to_string(),
                format!("-{}", b[4]),
                b[5].to_string(),
            ]
        }
        DragonKind::Tube => emit_tube(&root, &mut em)?,
        DragonKind::Hexcel => vec![emit_hexcel(&root, &mut em)?],
        DragonKind::Car2d { nx, ny } => {
            let b = emit_cartesian_grid(&root, [nx, ny, 1], &mut em, &global_subs, None, false)?;
            vec![
                format!("-{}", b[0]),
                b[1].to_string(),
                format!("-{}", b[2]),
                b[3].to_string(),
                format!("-{}", b[4]),
                b[5].to_string(),
            ]
        }
        DragonKind::Car3d { nx, ny, nz } => {
            let b = emit_cartesian_grid(&root, [nx, ny, nz], &mut em, &global_subs, None, false)?;
            vec![
                format!("-{}", b[0]),
                b[1].to_string(),
                format!("-{}", b[2]),
                b[3].to_string(),
                format!("-{}", b[4]),
                b[5].to_string(),
            ]
        }
        DragonKind::Hex2d => emit_hex_grid(&root, false, &mut em, &global_subs)?,
        DragonKind::Hex3d => emit_hex_grid(&root, true, &mut em, &global_subs)?,
    };

    if em.densities.is_empty() {
        // Keep informational comment (existing models without LIB:/MIX: omit mass density)
    }

    let grave_id = (em.next_cell_id + 100).max(99999);
    let grave_expr = if ext_terms.len() == 1 {
        ext_terms[0].clone()
    } else {
        format!("({})", ext_terms.join(" : "))
    };
    em.cells.push(format!(
        "{grave_id} 0 {grave_expr} imp:n=0 $ DRAGON5 exterior graveyard"
    ));

    let mut mcnp = String::with_capacity(2048);
    let _ = writeln!(
        mcnp,
        "DRAGON5 GEO: `{}` loaded natively by llevant-dragon",
        root.name
    );
    if em.densities.is_empty() {
        let _ = writeln!(
            mcnp,
            "c DRAGON5 GEO: has no material densities; mass is unset"
        );
    } else {
        let _ = writeln!(
            mcnp,
            "c DRAGON5 densities extracted from LIB:/MIX: for {} mixtures",
            em.densities.len()
        );
    }
    if !root.boundaries.is_empty() {
        let bsummary: Vec<String> = root
            .boundaries
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let _ = writeln!(mcnp, "c DRAGON5 boundaries: {}", bsummary.join(", "));
    }
    for c in &em.cells {
        mcnp.push_str(c);
        mcnp.push('\n');
    }
    mcnp.push('\n');
    for s in &em.surfaces {
        mcnp.push_str(s);
        mcnp.push('\n');
    }
    mcnp.push_str("\nmode n\n");
    for tr in &em.transforms {
        mcnp.push_str(tr);
        mcnp.push('\n');
    }
    Ok(DragonTranslation { mcnp, warnings })
}

/// Translate a DRAGON5 CLE-2000 input file containing `GEO:` definitions
/// into canonical MCNP input text ready for `llevant`.
pub fn dragon_to_mcnp(src: &str) -> Result<String, DragonError> {
    dragon_to_mcnp_with_warnings(src).map(|t| t.mcnp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_carcel_and_validates_mix_count() {
        let good = r#"
PIN := GEO: :: CARCEL 2
  X- REFL X+ REFL Y- REFL Y+ REFL
  MESHX 0.0 1.26 MESHY 0.0 1.26
  RADIUS 0.0 0.41 0.475
  MIX 1 2 3 ;
"#;
        assert!(is_dragon_bytes(good.as_bytes()));
        let mcnp = dragon_to_mcnp(good).expect("translate CARCEL");
        assert!(mcnp.contains("mix=1"));
        assert!(mcnp.contains("mix=2"));
        assert!(mcnp.contains("mix=3"));
        assert!(mcnp.contains("imp:n=0"));

        let bad_mix = r#"
BAD := GEO: :: CARCEL 2
  MESHX 0.0 1.26 MESHY 0.0 1.26
  RADIUS 0.0 0.41 0.475
  MIX 1 2 ;
"#;
        let err = dragon_to_mcnp(bad_mix).unwrap_err().to_string();
        assert!(err.contains("expected 3"), "{err}");
    }

    #[test]
    fn translates_car2d_lattice_and_hexcel_and_tube() {
        let ass = include_str!("../../../docs/examples/dragon5/pwr_3x3_assembly.x2m");
        let mcnp = dragon_to_mcnp(ass).expect("translate pwr_3x3_assembly.x2m");
        assert!(mcnp.contains("lat=1"));
        assert!(mcnp.contains("fill=0:2 0:2 0:0"));

        let hex = r#"
H := GEO: :: HEXCEL 2
  SIDE 1.0713
  RADIUS 0.0 0.40 0.45
  MIX 1 2 3 ;
"#;
        let h_mcnp = dragon_to_mcnp(hex).expect("translate HEXCEL");
        assert!(h_mcnp.contains("rhp 0 0 -10 0 0 20"));

        let tube = r#"
T := GEO: :: TUBE 2
  RADIUS 0.0 0.5 1.0
  MESHZ 0.0 15.0
  MIX 10 20 ;
"#;
        let t_mcnp = dragon_to_mcnp(tube).expect("translate TUBE");
        assert!(t_mcnp.contains("cz 0.5"));
        assert!(t_mcnp.contains("1 10 1 -1"));
        assert!(t_mcnp.contains("mass is unset"));
    }

    #[test]
    fn expands_splitr_splitx_splity_splitz_and_records_boundaries() {
        let carcel = r#"
PIN := GEO: :: CARCEL 2
  X- REFL X+ REFL Y- REFL Y+ REFL
  MESHX 0.0 1.26 MESHY 0.0 1.26
  RADIUS 0.0 0.45 0.50
  SPLITR 3 1
  MIX 1 2 3 ;
"#;
        let mcnp = dragon_to_mcnp(carcel).expect("translate SPLITR CARCEL");
        assert!(mcnp.contains("c DRAGON5 boundaries: X-=REFL, X+=REFL, Y-=REFL, Y+=REFL"));
        // 3 equal-area sub-rings inside r=0.45 plus outer r=0.50 plus moderator = 5 material cells + graveyard.
        let r1 = 0.45 * (1.0_f64 / 3.0).sqrt();
        let r2 = 0.45 * (2.0_f64 / 3.0).sqrt();
        assert!(
            mcnp.contains(&format!("c/z 0.63 0.63 {}", fmt_num(r1))),
            "{mcnp}"
        );
        assert!(
            mcnp.contains(&format!("c/z 0.63 0.63 {}", fmt_num(r2))),
            "{mcnp}"
        );
        assert!(mcnp.contains("c/z 0.63 0.63 0.45"), "{mcnp}");
        assert!(mcnp.contains("c/z 0.63 0.63 0.5"), "{mcnp}");
        assert!(mcnp.contains("ring 0 z=0 mix=1"));
        assert!(mcnp.contains("ring 2 z=0 mix=1"));
        assert!(mcnp.contains("ring 3 z=0 mix=2"));
        assert!(mcnp.contains("moderator z=0 mix=3"));

        // Explicit per-subring MIX (e.g. depletion rings):
        let burnup = r#"
BURN := GEO: :: CARCEL 2
  MESHX 0.0 1.26 MESHY 0.0 1.26
  RADIUS 0.0 0.45 0.50
  SPLITR 3 1
  MIX 11 12 13 20 30 ;
"#;
        let b_mcnp = dragon_to_mcnp(burnup).expect("translate burnup SPLITR");
        assert!(b_mcnp.contains("mix=11"));
        assert!(b_mcnp.contains("mix=12"));
        assert!(b_mcnp.contains("mix=13"));
        assert!(b_mcnp.contains("mix=20"));
        assert!(b_mcnp.contains("mix=30"));

        // Negative SPLITR (equal-radius) + SPLITZ on TUBE:
        let tube = r#"
T := GEO: :: TUBE 2
  RADIUS 0.0 0.6 1.0
  MESHZ 0.0 10.0
  SPLITR -2 1
  SPLITZ 2
  MIX 5 6 ;
"#;
        let t_mcnp = dragon_to_mcnp(tube).expect("translate SPLITR/SPLITZ TUBE");
        assert!(t_mcnp.contains("cz 0.3"));
        assert!(t_mcnp.contains("pz 5"));

        // Homogeneous CAR2D with SPLITX/SPLITY and HEXCEL with SPLITR + HBC:
        let grid = r#"
G := GEO: :: CAR2D 2 1
  X- VOID X+ REFL Y- REFL Y+ REFL
  MESHX 0.0 1.0 2.0
  MESHY 0.0 2.0
  SPLITX 2 1 SPLITY 2
  MIX 1 2 ;
"#;
        let g_mcnp = dragon_to_mcnp(grid).expect("translate SPLITX/SPLITY CAR2D");
        assert!(g_mcnp.contains("px 0.5"));
        assert!(g_mcnp.contains("py 1"));
        assert!(g_mcnp.contains("(0,0,0) mix=1"));
        assert!(g_mcnp.contains("(2,1,0) mix=2"));

        let hex = r#"
H := GEO: :: HEXCEL 2
  HBC COMPLETE REFL
  SIDE 1.0
  RADIUS 0.0 0.4 0.5
  SPLITR 2 1
  MIX 1 2 3 ;
"#;
        let h_mcnp = dragon_to_mcnp(hex).expect("translate SPLITR HEXCEL");
        assert!(h_mcnp.contains("c DRAGON5 boundaries: HBC=COMPLETE REFL"));
        assert!(h_mcnp.contains(&format!("cz {}", fmt_num(0.4 * 0.5_f64.sqrt()))));
    }

    #[test]
    fn rejects_sect_turn_bihet_multi_geo_and_tube_in_car2d() {
        let sect = "G := GEO: :: CARCEL 1 MESHX 0 1 MESHY 0 1 RADIUS 0 0.4 SECT 4 0 MIX 1 2 ;";
        assert!(dragon_to_mcnp(sect)
            .unwrap_err()
            .to_string()
            .contains("SECT"));

        let bihet = "G := GEO: :: CARCEL 1 MESHX 0 1 MESHY 0 1 RADIUS 0 0.4 BIHET SPHE MIX 1 2 ;";
        assert!(dragon_to_mcnp(bihet)
            .unwrap_err()
            .to_string()
            .contains("BIHET"));

        let multi = r#"
G1 := GEO: :: CARCEL 1 MESHX 0 1 MESHY 0 1 RADIUS 0 0.3 MIX 1 2 ;
G2 := GEO: :: CARCEL 1 MESHX 0 2 MESHY 0 2 RADIUS 0 0.5 MIX 1 2 ;
"#;
        assert!(dragon_to_mcnp(multi)
            .unwrap_err()
            .to_string()
            .contains("multiple independent"));

        let tube_car2d = r#"
ASS := GEO: :: CAR2D 1 1 CELL TB ::: TB := GEO: TUBE 1 RADIUS 0 0.4 MESHZ 0 10 MIX 1 ; ;
"#;
        let mcnp = dragon_to_mcnp(tube_car2d).expect("TUBE sub-geometry inside CAR2D");
        assert!(mcnp.contains("lat=1"), "{mcnp}");
        assert!(mcnp.contains("TUBE outer void"), "{mcnp}");
    }

    #[test]
    fn phase2b_car2d_subgeom_nonuniform_hex_and_lib_densities() {
        // Non-uniform MESHX + nested CAR2D + LIB:/MIX: densities
        let deck = r#"
LIBRARY := LIB: :: MIX 1 600.0 10.4 MIX 2 600.0 DENS 1.0 ;
INNER := GEO: :: CAR2D 1 1 MESHX 0 1 MESHY 0 1 MIX 2 ;
PIN := GEO: :: CARCEL 1 MESHX 0 1 MESHY 0 1 RADIUS 0 0.3 MIX 1 2 ;
ASS := GEO: :: CAR2D 2 1 MESHX 0.0 1.0 3.0 MESHY 0.0 1.0 CELL PIN INNER ;
"#;
        let tr = dragon_to_mcnp_with_warnings(deck).expect("translate non-uniform + nested CAR2D");
        assert!(tr.mcnp.contains("-10.4"), "fuel density: {}", tr.mcnp);
        assert!(tr.mcnp.contains("-1 "), "mod density: {}", tr.mcnp);
        assert!(tr.mcnp.contains("slot (0,0,0)"), "{}", tr.mcnp);
        assert!(tr.mcnp.contains("slot (1,0,0)"), "{}", tr.mcnp);

        // HEX2D / HEX3D with LAT=2
        let hex2d = r#"
H := GEO: :: HEXCEL 1 SIDE 1.0 RADIUS 0.0 0.3 MIX 1 2 ;
ASS := GEO: :: HEX2D 7 SIDE 1.0 CELL H H H H H H H ;
"#;
        let h2_mcnp = dragon_to_mcnp(hex2d).expect("translate HEX2D LAT=2");
        assert!(h2_mcnp.contains("lat=2"), "{h2_mcnp}");

        let hex3d = r#"
ASS := GEO: :: HEX3D 7 2 SIDE 1.0 MESHZ 0 10 20 MIX 1 1 1 1 1 1 1  2 2 2 2 2 2 2 ;
"#;
        let h3_mcnp = dragon_to_mcnp(hex3d).expect("translate HEX3D LAT=2");
        assert!(h3_mcnp.contains("lat=2"), "{h3_mcnp}");
    }
}
