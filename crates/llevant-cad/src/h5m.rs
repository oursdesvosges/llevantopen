//! MOAB / DAGMC `.h5m` geometry loader on top of pure-Rust [`crate::hdf5`].

use std::collections::{BTreeMap, HashMap};

use crate::hdf5::{Dataset, Hdf5File};
use crate::obj::compact_mesh;
use crate::{parse_volume_metadata, CadError, CadFormat, CadMesh, CadModel, CadVolume};

const MHDF_SET_RANGE_BIT: i64 = 0x08;

fn err(msg: impl Into<String>) -> CadError {
    CadError::Parse(msg.into())
}

#[derive(Clone, Debug)]
enum TagValues {
    Ints(Vec<i64>),
    U64Pairs(Vec<[u64; 2]>),
    Strings(Vec<String>),
}

/// Read tag `(id_dataset, val_dataset)` for a named MOAB tag under `/tstt/tags/<name>/`.
/// Supports dense entity-range tags and sparse `(id_list, values)` tags.
fn read_sparse_or_dense_tag(
    h5: &Hdf5File<'_>,
    tag_name: &str,
) -> Result<Option<HashMap<u64, TagEntry>>, CadError> {
    let base = format!("/tstt/tags/{tag_name}");
    let Ok(links) = h5.list_group(&base) else {
        return Ok(None);
    };
    let has_values = links.iter().any(|l| l == "values");
    if !has_values {
        return Ok(None);
    }
    let val_ds = h5.dataset(&format!("{base}/values"))?;
    let force_str =
        tag_name.eq_ignore_ascii_case("NAME") || tag_name.eq_ignore_ascii_case("CATEGORY");
    let vals = if force_str
        || matches!(val_ds.datatype, crate::hdf5::Datatype::FixedString { .. })
        || matches!(val_ds.datatype, crate::hdf5::Datatype::Opaque { size } if size != 8 && size != 16)
    {
        TagValues::Strings(val_ds.read_fixed_strings()?)
    } else if val_ds.dims.len() == 2 && val_ds.dims[1] == 2
        || matches!(val_ds.datatype, crate::hdf5::Datatype::Array { ref dims, .. } if dims == &[2])
    {
        let flat = val_ds.read_u64s()?;
        let pairs = flat.as_chunks::<2>().0.to_vec();
        TagValues::U64Pairs(pairs)
    } else {
        TagValues::Ints(val_ds.read_i64s()?)
    };

    let mut out = HashMap::new();
    if links.iter().any(|l| l == "id_list") {
        let id_ds = h5.dataset(&format!("{base}/id_list"))?;
        let ids = id_ds.read_u64s()?;
        let n = ids.len();
        match vals {
            TagValues::Ints(v) => {
                for i in 0..n.min(v.len()) {
                    out.insert(ids[i], TagEntry::Int(v[i]));
                }
            }
            TagValues::U64Pairs(v) => {
                for i in 0..n.min(v.len()) {
                    out.insert(ids[i], TagEntry::U64Pair(v[i]));
                }
            }
            TagValues::Strings(v) => {
                for i in 0..n.min(v.len()) {
                    out.insert(ids[i], TagEntry::Str(v[i].clone()));
                }
            }
        }
    } else if let Some(start_id) = val_ds.attr_i64("start_id") {
        let s = start_id.max(0) as u64;
        match vals {
            TagValues::Ints(v) => {
                for (i, &val) in v.iter().enumerate() {
                    out.insert(s + i as u64, TagEntry::Int(val));
                }
            }
            TagValues::U64Pairs(v) => {
                for (i, &val) in v.iter().enumerate() {
                    out.insert(s + i as u64, TagEntry::U64Pair(val));
                }
            }
            TagValues::Strings(v) => {
                for (i, val) in v.into_iter().enumerate() {
                    out.insert(s + i as u64, TagEntry::Str(val));
                }
            }
        }
    }
    Ok(Some(out))
}

#[derive(Clone, Debug)]
enum TagEntry {
    Int(i64),
    U64Pair([u64; 2]),
    Str(String),
}

impl TagEntry {
    fn as_int(&self) -> Option<i64> {
        match self {
            TagEntry::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn as_pair(&self) -> Option<[u64; 2]> {
        match self {
            TagEntry::U64Pair(p) => Some(*p),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            TagEntry::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn read_nodes(h5: &Hdf5File<'_>) -> Result<(u64, Vec<[f64; 3]>), CadError> {
    let ds = h5.dataset("/tstt/nodes/coordinates")?;
    let start_id = ds.attr_i64("start_id").unwrap_or(1).max(0) as u64;
    let flat = ds.read_f64s()?;
    if !flat.len().is_multiple_of(3) {
        return Err(err("MOAB /tstt/nodes/coordinates is not Nx3"));
    }
    let coords = flat.as_chunks::<3>().0.to_vec();
    Ok((start_id, coords))
}

fn read_tri3(h5: &Hdf5File<'_>) -> Result<(u64, Vec<[u64; 3]>), CadError> {
    let ds = h5.dataset("/tstt/elements/Tri3/connectivity")?;
    let start_id = ds.attr_i64("start_id").unwrap_or(1).max(0) as u64;
    let flat = ds.read_u64s()?;
    if !flat.len().is_multiple_of(3) {
        return Err(err("MOAB /tstt/elements/Tri3/connectivity is not Mx3"));
    }
    let conn = flat.as_chunks::<3>().0.to_vec();
    Ok((start_id, conn))
}

fn slice_set_table(end_idx: i64, prev_end_idx: i64, arr: &[u64]) -> Vec<u64> {
    if end_idx < 0 || end_idx <= prev_end_idx {
        return Vec::new();
    }
    let start = if prev_end_idx < 0 {
        0usize
    } else {
        (prev_end_idx + 1) as usize
    };
    let end = ((end_idx + 1) as usize).min(arr.len());
    if start >= end {
        return Vec::new();
    }
    arr[start..end].to_vec()
}

fn expand_set_contents(raw: &[u64], is_ranged: bool) -> Vec<u64> {
    if !is_ranged {
        return raw.to_vec();
    }
    let mut out = Vec::new();
    for pair in raw.as_chunks::<2>().0 {
        let start = pair[0];
        let count = pair[1].min(1_000_000);
        for k in 0..count {
            out.push(start + k);
        }
    }
    out
}

fn optional_u64_dataset(h5: &Hdf5File<'_>, path: &str) -> Result<Vec<u64>, CadError> {
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return Ok(Vec::new());
    }
    let parent = format!("/{}", parts[..parts.len() - 1].join("/"));
    let name = parts[parts.len() - 1];
    let Ok(links) = h5.list_group(&parent) else {
        return Ok(Vec::new());
    };
    if !links.iter().any(|l| l == name) {
        return Ok(Vec::new());
    }
    let ds: Dataset = h5.dataset(path)?;
    ds.read_u64s()
}

/// Parse a MOAB / DAGMC `.h5m` HDF5 file into [`CadModel`].
pub(crate) fn parse_h5m(bytes: &[u8]) -> Result<CadModel, CadError> {
    let h5 = Hdf5File::from_bytes(bytes)?;
    let (node_start, node_coords) = read_nodes(&h5)?;
    let (tri_start, tri_conn) = read_tri3(&h5)?;
    let mut warnings = Vec::new();

    // Check if MOAB entity sets exist; if missing, treat all Tri3 elements as a single CAD volume.
    let tstt_children = h5.list_group("/tstt").unwrap_or_default();
    if !tstt_children.iter().any(|c| c == "sets") {
        let tris_local: Result<Vec<[u32; 3]>, CadError> = tri_conn
            .iter()
            .map(|c| {
                let mut out = [0u32; 3];
                for (slot, &h) in out.iter_mut().zip(c) {
                    let rel = h
                        .checked_sub(node_start)
                        .filter(|&v| (v as usize) < node_coords.len())
                        .ok_or_else(|| err(format!("Tri3 vertex handle {h} out of node range")))?;
                    *slot = rel as u32;
                }
                Ok(out)
            })
            .collect();
        let (verts, compact_tris) = compact_mesh(&node_coords, &tris_local?);
        warnings.push(
            "h5m file has no /tstt/sets topology; loaded all Tri3 elements as Volume 1".into(),
        );
        return Ok(CadModel {
            format: CadFormat::DagmcH5m,
            volumes: vec![CadVolume {
                id: 1,
                name: "h5m_volume_1".to_string(),
                material_name: None,
                material_id: None,
                density_g_cm3: None,
                is_graveyard: false,
                boundary: None,
                mesh: CadMesh {
                    vertices: verts,
                    triangles: compact_tris,
                },
            }],
            warnings,
        });
    }

    let sets_list_ds = h5.dataset("/tstt/sets/list")?;
    let set_start = sets_list_ds.attr_i64("start_id").unwrap_or(1).max(0) as u64;
    let set_list_flat = sets_list_ds.read_i64s()?;
    if !set_list_flat.len().is_multiple_of(4) {
        return Err(err("MOAB /tstt/sets/list is not Sx4"));
    }
    let contents_arr = optional_u64_dataset(&h5, "/tstt/sets/contents")?;
    let children_arr = optional_u64_dataset(&h5, "/tstt/sets/children")?;

    let n_sets = set_list_flat.len() / 4;
    struct SetInfo {
        handle: u64,
        contents: Vec<u64>,
        children: Vec<u64>,
    }
    let mut sets = Vec::with_capacity(n_sets);
    let mut handle_to_set: HashMap<u64, usize> = HashMap::with_capacity(n_sets);
    let mut prev_c_end = -1i64;
    let mut prev_ch_end = -1i64;
    for i in 0..n_sets {
        let c_end = set_list_flat[4 * i];
        let ch_end = set_list_flat[4 * i + 1];
        let _p_end = set_list_flat[4 * i + 2];
        let flags = set_list_flat[4 * i + 3];
        let raw_c = slice_set_table(c_end, prev_c_end, &contents_arr);
        let ch = slice_set_table(ch_end, prev_ch_end, &children_arr);
        prev_c_end = c_end.max(prev_c_end);
        prev_ch_end = ch_end.max(prev_ch_end);
        let contents = expand_set_contents(&raw_c, (flags & MHDF_SET_RANGE_BIT) != 0);
        let handle = set_start + i as u64;
        handle_to_set.insert(handle, i);
        sets.push(SetInfo {
            handle,
            contents,
            children: ch,
        });
    }

    let geom_dim = read_sparse_or_dense_tag(&h5, "GEOM_DIMENSION")?.unwrap_or_default();
    let category = read_sparse_or_dense_tag(&h5, "CATEGORY")?.unwrap_or_default();
    let names = read_sparse_or_dense_tag(&h5, "NAME")?.unwrap_or_default();
    let global_ids = read_sparse_or_dense_tag(&h5, "GLOBAL_ID")?.unwrap_or_default();
    let senses = read_sparse_or_dense_tag(&h5, "GEOM_SENSE_2")?.unwrap_or_default();

    // Map each volume/surface handle -> group metadata (material, rho, boundary, graveyard).
    let mut entity_meta: HashMap<u64, String> = HashMap::new();
    for s in &sets {
        let is_group = category
            .get(&s.handle)
            .and_then(TagEntry::as_str)
            .is_some_and(|c| c.eq_ignore_ascii_case("Group"))
            || names
                .get(&s.handle)
                .and_then(TagEntry::as_str)
                .is_some_and(|n| {
                    let l = n.to_ascii_lowercase();
                    l.contains("mat:") || l.contains("graveyard") || l.contains("boundary:")
                });
        if !is_group {
            continue;
        }
        let Some(group_name) = names.get(&s.handle).and_then(TagEntry::as_str) else {
            continue;
        };
        for &member in s.contents.iter().chain(s.children.iter()) {
            entity_meta
                .entry(member)
                .and_modify(|existing| {
                    existing.push(' ');
                    existing.push_str(group_name);
                })
                .or_insert_with(|| group_name.to_string());
        }
    }

    // Collect volume sets (`GEOM_DIMENSION == 3` or `CATEGORY == "Volume"`).
    let mut vol_sets: Vec<(i64, usize)> = Vec::new();
    for (idx, s) in sets.iter().enumerate() {
        let is_vol = geom_dim
            .get(&s.handle)
            .and_then(TagEntry::as_int)
            .is_some_and(|d| d == 3)
            || category
                .get(&s.handle)
                .and_then(TagEntry::as_str)
                .is_some_and(|c| c.eq_ignore_ascii_case("Volume"));
        if is_vol {
            let gid = global_ids
                .get(&s.handle)
                .and_then(TagEntry::as_int)
                .unwrap_or((vol_sets.len() + 1) as i64);
            vol_sets.push((gid, idx));
        }
    }

    let tri_end = tri_start + tri_conn.len() as u64;
    let node_end = node_start + node_coords.len() as u64;
    let mut volumes = Vec::new();

    if vol_sets.is_empty() {
        // Fallback: check surface sets or load all Tri3 directly.
        let all_tris: Vec<[u32; 3]> = tri_conn
            .iter()
            .filter_map(|c| {
                if c.iter().all(|&h| h >= node_start && h < node_end) {
                    Some([
                        (c[0] - node_start) as u32,
                        (c[1] - node_start) as u32,
                        (c[2] - node_start) as u32,
                    ])
                } else {
                    None
                }
            })
            .collect();
        let (verts, compact_tris) = compact_mesh(&node_coords, &all_tris);
        warnings
            .push("h5m file contains no Volume sets; loaded all Tri3 elements as Volume 1".into());
        volumes.push(CadVolume {
            id: 1,
            name: "h5m_volume_1".to_string(),
            material_name: None,
            material_id: None,
            density_g_cm3: None,
            is_graveyard: false,
            boundary: None,
            mesh: CadMesh {
                vertices: verts,
                triangles: compact_tris,
            },
        });
        return Ok(CadModel {
            format: CadFormat::DagmcH5m,
            volumes,
            warnings,
        });
    }

    // Deduplicate volumes by handle order, preserving GLOBAL_ID.
    let mut vol_map: BTreeMap<i64, usize> = BTreeMap::new();
    for (gid, sidx) in vol_sets {
        let mut chosen_id = gid;
        while vol_map.contains_key(&chosen_id) {
            chosen_id += 1;
        }
        vol_map.insert(chosen_id, sidx);
    }

    for (vol_id, vol_idx) in vol_map {
        let vol_handle = sets[vol_idx].handle;
        let mut vol_tris: Vec<[u32; 3]> = Vec::new();
        let mut combined_meta = String::new();
        if let Some(m) = entity_meta.get(&vol_handle) {
            combined_meta.push_str(m);
        }
        if let Some(n) = names.get(&vol_handle).and_then(TagEntry::as_str) {
            if !combined_meta.is_empty() {
                combined_meta.push(' ');
            }
            combined_meta.push_str(n);
        }

        // Gather triangles from direct Tri3 contents + child Surface sets.
        let mut append_tri_handle = |th: u64, flip: bool| {
            if th >= tri_start && th < tri_end {
                let c = tri_conn[(th - tri_start) as usize];
                if c.iter().all(|&nh| nh >= node_start && nh < node_end) {
                    let i0 = (c[0] - node_start) as u32;
                    let i1 = (c[1] - node_start) as u32;
                    let i2 = (c[2] - node_start) as u32;
                    if flip {
                        vol_tris.push([i0, i2, i1]);
                    } else {
                        vol_tris.push([i0, i1, i2]);
                    }
                }
            }
        };

        for &eh in &sets[vol_idx].contents {
            append_tri_handle(eh, false);
        }

        for &surf_handle in &sets[vol_idx].children {
            let Some(&surf_idx) = handle_to_set.get(&surf_handle) else {
                continue;
            };
            if let Some(sm) = entity_meta.get(&surf_handle) {
                if !combined_meta.is_empty() {
                    combined_meta.push(' ');
                }
                combined_meta.push_str(sm);
            }
            // GEOM_SENSE_2 stores [forward_vol, reverse_vol]: flip winding if reverse.
            let flip = senses
                .get(&surf_handle)
                .and_then(TagEntry::as_pair)
                .is_some_and(|[fwd, rev]| rev == vol_handle && fwd != vol_handle);

            for &eh in &sets[surf_idx].contents {
                append_tri_handle(eh, flip);
            }
        }

        if vol_tris.is_empty() {
            warnings.push(format!(
                "DAGMC volume {vol_id} has zero Tri3 triangles; skipped"
            ));
            continue;
        }
        let (verts, compact_tris) = compact_mesh(&node_coords, &vol_tris);
        let (mat_name, rho, is_graveyard, boundary) = parse_volume_metadata(&combined_meta);
        let name = if combined_meta.trim().is_empty() {
            format!("Volume_{vol_id}")
        } else {
            combined_meta.trim().to_string()
        };

        volumes.push(CadVolume {
            id: vol_id,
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

    if volumes.is_empty() {
        return Err(err("DAGMC .h5m file produced zero non-empty volumes"));
    }

    Ok(CadModel {
        format: CadFormat::DagmcH5m,
        volumes,
        warnings,
    })
}
