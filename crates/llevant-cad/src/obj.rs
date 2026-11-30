//! Pure-Rust Wavefront `.obj` surface-mesh reader.

use std::collections::BTreeMap;

use crate::{parse_volume_metadata, CadError, CadFormat, CadMesh, CadModel, CadVolume};

/// Parse Wavefront OBJ bytes, grouping faces by object (`o`), group (`g`), or `usemtl`.
pub(crate) fn parse_obj(bytes: &[u8]) -> Result<CadModel, CadError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| CadError::Parse(format!("invalid UTF-8 in OBJ: {e}")))?;

    let mut global_verts: Vec<[f64; 3]> = Vec::new();
    let mut current_group = String::from("obj_solid_1");
    let mut grouped_faces: BTreeMap<String, Vec<[u32; 3]>> = BTreeMap::new();

    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut toks = line.split_whitespace();
        let Some(cmd) = toks.next() else {
            continue;
        };
        match cmd {
            "v" => {
                let coords: Vec<f64> = toks
                    .take(3)
                    .map(|s| {
                        s.parse::<f64>().map_err(|_| {
                            CadError::Parse(format!(
                                "OBJ line {}: invalid vertex coordinate `{s}`",
                                line_no + 1
                            ))
                        })
                    })
                    .collect::<Result<_, _>>()?;
                if coords.len() != 3 {
                    return Err(CadError::Parse(format!(
                        "OBJ line {}: expected 3 vertex coordinates",
                        line_no + 1
                    )));
                }
                global_verts.push([coords[0], coords[1], coords[2]]);
            }
            "o" | "g" | "usemtl" => {
                let rest: Vec<&str> = toks.collect();
                if !rest.is_empty() {
                    let candidate = rest.join(" ");
                    if cmd == "usemtl" && !current_group.contains("mat:") {
                        current_group = format!("{current_group} mat:{candidate}");
                    } else {
                        current_group = candidate;
                    }
                }
            }
            "f" => {
                let mut indices = Vec::new();
                for spec in toks {
                    let vtok = spec.split('/').next().unwrap_or("");
                    let raw_idx: i64 = vtok.parse().map_err(|_| {
                        CadError::Parse(format!(
                            "OBJ line {}: invalid vertex index `{spec}`",
                            line_no + 1
                        ))
                    })?;
                    let n = global_verts.len() as i64;
                    let resolved = if raw_idx > 0 {
                        raw_idx - 1
                    } else if raw_idx < 0 {
                        n + raw_idx
                    } else {
                        return Err(CadError::Parse(format!(
                            "OBJ line {}: vertex index 0 is invalid",
                            line_no + 1
                        )));
                    };
                    if resolved < 0 || resolved >= n {
                        return Err(CadError::Parse(format!(
                            "OBJ line {}: vertex index {raw_idx} out of bounds (have {n})",
                            line_no + 1
                        )));
                    }
                    indices.push(resolved as u32);
                }
                if indices.len() >= 3 {
                    let bucket = grouped_faces.entry(current_group.clone()).or_default();
                    for k in 1..(indices.len() - 1) {
                        bucket.push([indices[0], indices[k], indices[k + 1]]);
                    }
                }
            }
            _ => {}
        }
    }

    if grouped_faces.is_empty() {
        return Err(CadError::Parse(
            "OBJ file contains no polygonal faces".into(),
        ));
    }

    let mut volumes = Vec::with_capacity(grouped_faces.len());
    for (idx, (name, tris)) in grouped_faces.into_iter().enumerate() {
        let (verts, compact_tris) = compact_mesh(&global_verts, &tris);
        let (mat_name, rho, is_graveyard, boundary) = parse_volume_metadata(&name);
        volumes.push(CadVolume {
            id: (idx + 1) as i64,
            name,
            material_name: mat_name,
            material_id: None,
            density_g_cm3: rho,
            is_graveyard,
            boundary,
            mesh: CadMesh {
                vertices: verts,
                triangles: compact_tris,
            },
        });
    }

    Ok(CadModel {
        format: CadFormat::Obj,
        volumes,
        warnings: Vec::new(),
    })
}

pub(crate) fn compact_mesh(
    global_verts: &[[f64; 3]],
    tris: &[[u32; 3]],
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut out_verts = Vec::new();
    let mut out_tris = Vec::with_capacity(tris.len());
    for &t in tris {
        let mut nt = [0u32; 3];
        for (slot, &old) in nt.iter_mut().zip(&t) {
            *slot = *remap.entry(old).or_insert_with(|| {
                let idx = out_verts.len() as u32;
                out_verts.push(global_verts[old as usize]);
                idx
            });
        }
        out_tris.push(nt);
    }
    (out_verts, out_tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obj_quads_negative_indices_and_groups() {
        let src = "\
o core_box mat:steel rho:7.9
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f -4 -3 -2 -1
";
        let cad = parse_obj(src.as_bytes()).unwrap();
        assert_eq!(cad.volumes.len(), 1);
        assert_eq!(cad.volumes[0].mesh.vertices.len(), 4);
        assert_eq!(cad.volumes[0].mesh.triangles.len(), 2);
        assert_eq!(cad.volumes[0].material_name.as_deref(), Some("steel"));
        assert_eq!(cad.volumes[0].density_g_cm3, Some(7.9));
    }
}
