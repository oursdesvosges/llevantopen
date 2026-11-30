//! Pure-Rust DAGMC (`.h5m`), `.stl`, and `.obj` surface-mesh reader for `llevant`.
//!
//! Parses MOAB/DAGMC HDF5 files (volumes, surfaces, forward/reverse `GEOM_SENSE_2`
//! windings, `mat:*` / `Graveyard` group tags), binary & ASCII STL solids, and
//! Wavefront OBJ meshes without linking C/C++ HDF5 or MOAB libraries.

mod h5m;
pub mod hdf5;
mod obj;
mod stl;

use std::fmt;
use std::fs;
use std::path::Path;

/// Detected CAD / faceted geometry container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CadFormat {
    /// MOAB / DAGMC HDF5 surface mesh (`.h5m`).
    DagmcH5m,
    /// Binary or ASCII stereolithography triangle soup (`.stl`).
    Stl,
    /// Wavefront OBJ polygonal surface mesh (`.obj`).
    Obj,
}

/// Errors produced when reading or parsing a CAD/DAGMC file.
#[derive(Debug)]
pub enum CadError {
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    Parse(String),
}

impl fmt::Display for CadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CadError::Io { path, source } => {
                write!(f, "reading CAD input {}: {source}", path.display())
            }
            CadError::Parse(msg) => write!(f, "CAD/DAGMC error: {msg}"),
        }
    }
}

impl std::error::Error for CadError {}

/// Triangle mesh with outward-oriented triangle indices.
#[derive(Clone, Debug, PartialEq)]
pub struct CadMesh {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// One volumetric solid extracted from a DAGMC `.h5m`, STL, or OBJ model.
#[derive(Clone, Debug, PartialEq)]
pub struct CadVolume {
    pub id: i64,
    pub name: String,
    pub material_name: Option<String>,
    pub material_id: Option<i64>,
    pub density_g_cm3: Option<f64>,
    pub is_graveyard: bool,
    pub boundary: Option<String>,
    pub mesh: CadMesh,
}

/// Parsed collection of CAD/DAGMC solid volumes plus non-fatal warnings.
#[derive(Clone, Debug, PartialEq)]
pub struct CadModel {
    pub format: CadFormat,
    pub volumes: Vec<CadVolume>,
    pub warnings: Vec<String>,
}

/// Returns `true` if `path` has a supported CAD/DAGMC extension (`.h5m`, `.stl`, `.obj`).
pub fn is_cad_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "h5m" | "stl" | "obj"))
}

/// Returns `true` if `bytes` start with an HDF5/DAGMC signature or binary/ASCII STL header.
pub fn is_cad_bytes(bytes: &[u8]) -> bool {
    hdf5::has_hdf5_signature(bytes) || stl::is_binary_stl(bytes) || stl::is_ascii_stl(bytes)
}

/// Read and parse a `.h5m`, `.stl`, or `.obj` file from disk.
pub fn read_cad_file(path: &Path) -> Result<CadModel, CadError> {
    let bytes = fs::read(path).map_err(|source| CadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let hint = path.extension().and_then(|e| e.to_str()).and_then(|e| {
        match e.to_ascii_lowercase().as_str() {
            "h5m" => Some(CadFormat::DagmcH5m),
            "stl" => Some(CadFormat::Stl),
            "obj" => Some(CadFormat::Obj),
            _ => None,
        }
    });
    read_cad_bytes(&bytes, hint)
}

/// Parse CAD/DAGMC bytes given an optional [`CadFormat`] hint.
pub fn read_cad_bytes(bytes: &[u8], hint: Option<CadFormat>) -> Result<CadModel, CadError> {
    if hdf5::has_hdf5_signature(bytes) || hint == Some(CadFormat::DagmcH5m) {
        return h5m::parse_h5m(bytes);
    }
    if hint == Some(CadFormat::Stl) || stl::is_binary_stl(bytes) || stl::is_ascii_stl(bytes) {
        return stl::parse_stl(bytes);
    }
    if hint == Some(CadFormat::Obj) {
        return obj::parse_obj(bytes);
    }
    Err(CadError::Parse(
        "unrecognized CAD format (expected .h5m HDF5 DAGMC, .stl, or .obj)".into(),
    ))
}

/// Extract DAGMC/naming metadata such as `mat:steel`, `rho:7.85`, `boundary:vacuum`, `Graveyard`.
pub(crate) fn parse_volume_metadata(
    raw: &str,
) -> (Option<String>, Option<f64>, bool, Option<String>) {
    let mut mat_name: Option<String> = None;
    let mut rho: Option<f64> = None;
    let mut is_graveyard = false;
    let mut boundary: Option<String> = None;

    for token in raw.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '|')) {
        let tok = token.trim();
        if tok.is_empty() {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("mat:") {
            let orig_val = &tok[4..];
            if rest == "graveyard" || rest == "vacuum_graveyard" {
                is_graveyard = true;
                mat_name = Some("Graveyard".to_string());
            } else if !orig_val.is_empty() {
                mat_name = Some(orig_val.to_string());
            }
        } else if lower == "graveyard" {
            is_graveyard = true;
            if mat_name.is_none() {
                mat_name = Some("Graveyard".to_string());
            }
        } else if let Some(val) = lower
            .strip_prefix("rho:")
            .or_else(|| lower.strip_prefix("density:"))
        {
            if let Ok(v) = val.parse::<f64>() {
                if v > 0.0 && v.is_finite() {
                    rho = Some(v);
                }
            }
        } else if let Some(b) = lower.strip_prefix("boundary:") {
            if !b.is_empty() {
                boundary = Some(b.to_string());
            }
        }
    }

    (mat_name, rho, is_graveyard, boundary)
}
