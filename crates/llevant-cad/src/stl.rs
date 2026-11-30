//! Pure-Rust binary & ASCII STL mesh reader.

use crate::{parse_volume_metadata, CadError, CadFormat, CadMesh, CadModel, CadVolume};

/// Returns `true` if `bytes` is a valid binary STL (`80`-byte header + `u32` count + `50 * n` bytes).
pub(crate) fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    bytes.len() == 84usize.saturating_add(count.saturating_mul(50))
}

/// Returns `true` if raw bytes look like an ASCII STL file (`solid ... facet normal`).
pub(crate) fn is_ascii_stl(bytes: &[u8]) -> bool {
    if is_binary_stl(bytes) {
        return false;
    }
    let prefix = std::str::from_utf8(&bytes[..bytes.len().min(4096)]).unwrap_or("");
    let trimmed = prefix.trim_start_matches('\u{feff}').trim_start();
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("solid") && lower.contains("facet")
}

/// Parse either binary or ASCII STL bytes into a [`CadModel`].
pub(crate) fn parse_stl(bytes: &[u8]) -> Result<CadModel, CadError> {
    if is_binary_stl(bytes) {
        parse_binary_stl(bytes)
    } else {
        parse_ascii_stl(bytes)
    }
}

fn parse_binary_stl(bytes: &[u8]) -> Result<CadModel, CadError> {
    if bytes.len() < 84 {
        return Err(CadError::Parse("binary STL truncated (< 84 bytes)".into()));
    }
    let header_raw = String::from_utf8_lossy(&bytes[..80]);
    let header_name = header_raw.trim_matches('\0').trim();
    let name = if header_name.is_empty() {
        "stl_solid_1".to_string()
    } else {
        header_name.to_string()
    };

    let count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected = 84usize
        .checked_add(
            count
                .checked_mul(50)
                .ok_or_else(|| CadError::Parse("binary STL triangle count overflows".into()))?,
        )
        .ok_or_else(|| CadError::Parse("binary STL size overflows".into()))?;
    if bytes.len() != expected {
        return Err(CadError::Parse(format!(
            "binary STL length {} does not match {} triangles ({expected} bytes)",
            bytes.len(),
            count
        )));
    }

    let mut vertices = Vec::with_capacity(count * 3);
    let mut triangles = Vec::with_capacity(count);
    let read_vec3 = |slice: &[u8]| -> [f64; 3] {
        [
            f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as f64,
            f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]) as f64,
            f32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]) as f64,
        ]
    };

    for i in 0..count {
        let rec = &bytes[84 + i * 50..84 + (i + 1) * 50];
        let v0 = read_vec3(&rec[12..24]);
        let v1 = read_vec3(&rec[24..36]);
        let v2 = read_vec3(&rec[36..48]);
        let base = vertices.len() as u32;
        vertices.push(v0);
        vertices.push(v1);
        vertices.push(v2);
        triangles.push([base, base + 1, base + 2]);
    }

    let (mat_name, rho, is_graveyard, boundary) = parse_volume_metadata(&name);
    let warnings = if count == 0 {
        vec!["binary STL contains zero triangles".to_string()]
    } else {
        Vec::new()
    };

    Ok(CadModel {
        format: CadFormat::Stl,
        volumes: vec![CadVolume {
            id: 1,
            name,
            material_name: mat_name,
            material_id: None,
            density_g_cm3: rho,
            is_graveyard,
            boundary,
            mesh: CadMesh {
                vertices,
                triangles,
            },
        }],
        warnings,
    })
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<CadModel, CadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::Parse(format!("invalid UTF-8 in ASCII STL: {e}")))?;
    let mut volumes = Vec::new();
    let mut current_name = String::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut current_loop: Vec<[f64; 3]> = Vec::with_capacity(3);
    let mut in_solid = false;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("endsolid") {
            if !triangles.is_empty() {
                let id = (volumes.len() + 1) as i64;
                let name = if current_name.is_empty() {
                    format!("stl_solid_{id}")
                } else {
                    std::mem::take(&mut current_name)
                };
                let (mat_name, rho, is_graveyard, boundary) = parse_volume_metadata(&name);
                volumes.push(CadVolume {
                    id,
                    name,
                    material_name: mat_name,
                    material_id: None,
                    density_g_cm3: rho,
                    is_graveyard,
                    boundary,
                    mesh: CadMesh {
                        vertices: std::mem::take(&mut vertices),
                        triangles: std::mem::take(&mut triangles),
                    },
                });
            }
            in_solid = false;
            continue;
        }
        if lower.starts_with("solid") {
            current_name = line[5..].trim().to_string();
            in_solid = true;
            continue;
        }
        if lower.starts_with("outer loop") {
            current_loop.clear();
            continue;
        }
        if lower.starts_with("vertex") {
            let mut toks = line.split_whitespace();
            let _kw = toks.next();
            let coords: Vec<f64> = toks
                .take(3)
                .map(|s| {
                    s.parse::<f64>().map_err(|_| {
                        CadError::Parse(format!(
                            "line {}: invalid vertex coordinate `{s}`",
                            line_no + 1
                        ))
                    })
                })
                .collect::<Result<_, _>>()?;
            if coords.len() != 3 {
                return Err(CadError::Parse(format!(
                    "line {}: expected 3 coordinates after `vertex`",
                    line_no + 1
                )));
            }
            current_loop.push([coords[0], coords[1], coords[2]]);
            continue;
        }
        if lower.starts_with("endloop") {
            if current_loop.len() >= 3 {
                let base = vertices.len() as u32;
                for &v in &current_loop {
                    vertices.push(v);
                }
                for k in 1..(current_loop.len() - 1) {
                    triangles.push([base, base + k as u32, base + k as u32 + 1]);
                }
            }
            current_loop.clear();
        }
    }

    if in_solid && !triangles.is_empty() {
        let id = (volumes.len() + 1) as i64;
        let name = if current_name.is_empty() {
            format!("stl_solid_{id}")
        } else {
            current_name
        };
        let (mat_name, rho, is_graveyard, boundary) = parse_volume_metadata(&name);
        volumes.push(CadVolume {
            id,
            name,
            material_name: mat_name,
            material_id: None,
            density_g_cm3: rho,
            is_graveyard,
            boundary,
            mesh: CadMesh {
                vertices,
                triangles,
            },
        });
    }

    if volumes.is_empty() {
        return Err(CadError::Parse(
            "STL file contains no faceted solids".into(),
        ));
    }
    Ok(CadModel {
        format: CadFormat::Stl,
        volumes,
        warnings: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_multi_solid_stl_parses_volumes_and_metadata() {
        let src = "\
solid mat:steel rho:7.85
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 1 1 0
    endloop
  endfacet
endsolid
solid mat:Graveyard
  facet normal 0 0 1
    outer loop
      vertex -5 -5 -5
      vertex 5 -5 -5
      vertex 5 5 -5
    endloop
  endfacet
endsolid
";
        let cad = parse_stl(src.as_bytes()).unwrap();
        assert_eq!(cad.volumes.len(), 2);
        assert_eq!(cad.volumes[0].material_name.as_deref(), Some("steel"));
        assert_eq!(cad.volumes[0].density_g_cm3, Some(7.85));
        assert!(!cad.volumes[0].is_graveyard);
        assert!(cad.volumes[1].is_graveyard);
    }

    #[test]
    fn binary_stl_whose_header_starts_with_solid_still_parses_as_binary() {
        let mut bytes = [0u8; 84 + 50];
        bytes[..5].copy_from_slice(b"solid");
        bytes[5..15].copy_from_slice(b" mat:water");
        bytes[80..84].copy_from_slice(&1u32.to_le_bytes());
        let write_v = |dst: &mut [u8], v: [f32; 3]| {
            dst[0..4].copy_from_slice(&v[0].to_le_bytes());
            dst[4..8].copy_from_slice(&v[1].to_le_bytes());
            dst[8..12].copy_from_slice(&v[2].to_le_bytes());
        };
        write_v(&mut bytes[84 + 12..84 + 24], [0.0, 0.0, 0.0]);
        write_v(&mut bytes[84 + 24..84 + 36], [1.0, 0.0, 0.0]);
        write_v(&mut bytes[84 + 36..84 + 48], [0.0, 1.0, 0.0]);

        let cad = parse_stl(&bytes).unwrap();
        assert_eq!(cad.volumes.len(), 1);
        assert_eq!(cad.volumes[0].mesh.triangles.len(), 1);
        assert_eq!(cad.volumes[0].material_name.as_deref(), Some("water"));
    }
}
