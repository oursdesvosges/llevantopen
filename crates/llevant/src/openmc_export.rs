//! Export any compiled [`Model`] to self-contained OpenMC XML (`<model>`).
//!
//! Works uniformly regardless of how the model was originally loaded (MCNP,
//! OpenMC XML, TRIPOLI-4, DRAGON5, or [`ModelBuilder`](crate::ModelBuilder)).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use crate::bbox::Aabb;
use crate::builder::SurfaceBoundary;
use crate::expr;
use crate::lattice::LatticeFill;
use crate::model::{Cell, Fill, Model};
use crate::surface::Shape;
use crate::transform::Affine;
use crate::vec3::{dot, norm, Vec3};

/// Result of exporting a compiled [`Model`] as an OpenMC `<model>` XML document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenMcExport {
    /// Complete OpenMC XML text (`<model>` containing `<materials>` and `<geometry>`).
    pub xml: String,
    /// Non-fatal warnings emitted when translating features without an exact
    /// OpenMC XML equivalent (for example, rotated tori or skewed lattices).
    pub warnings: Vec<String>,
}

const ELEMENTS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

fn fmt_num(v: f64) -> String {
    if v == 0.0 || v.abs() < 1e-15 {
        return "0".to_string();
    }
    let abs = v.abs();
    let s = if abs >= 1e9 || abs < 1e-6 {
        format!("{v:.10e}")
    } else {
        format!("{v:.10}")
    };
    if !s.contains('e') {
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            return "0".to_string();
        }
        return trimmed.to_string();
    }
    s
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Convert an MCNP ZAID (`ZZZAAA[.XXc]`) into an OpenMC nuclide/element name
/// and whether it represents a natural element (`A == 0`).
fn zaid_to_openmc(zaid_raw: &str) -> Option<(String, bool)> {
    let main = zaid_raw.trim().split('.').next()?.trim();
    if main.is_empty() {
        return None;
    }
    if let Ok(num) = main.parse::<u32>() {
        let z = num / 1000;
        let a = num % 1000;
        if z == 0 || z as usize > ELEMENTS.len() {
            return None;
        }
        let sym = ELEMENTS[(z - 1) as usize];
        if a == 0 {
            return Some((sym.to_string(), true));
        }
        if (400..700).contains(&a) {
            let level = a / 100 - 3;
            let mass = a % 100 + if a >= 500 { 100 } else { 0 };
            // Standard MCNP isomer encoding sets A_iso = A + 400 (+ 100 per level)
            if let Some(a_ground) = a.checked_sub(300 + level * 100) {
                let _ = mass;
                if a_ground > 0 {
                    return Some((format!("{sym}{a_ground}_m{level}"), false));
                }
            }
        }
        return Some((format!("{sym}{a}"), false));
    }
    // Already symbol/nuclide name?
    Some((main.to_string(), !main.chars().any(|c| c.is_ascii_digit())))
}

#[derive(Clone, Copy)]
enum ExportedShape {
    Single { sid: i64 },
    Cone { quad_sid: i64, plane_sid: i64 },
}

struct OpenMcSurfaceSpec {
    id: i64,
    stype: &'static str,
    coeffs: Vec<f64>,
    boundary: &'static str,
}

fn expand_quadric_coeffs(q: &crate::surface::Quadric) -> [f64; 10] {
    let [ox, oy, oz] = q.origin;
    let a = &q.a;
    let b = &q.b;
    let ao_x = a[0] * ox + a[3] * oy + a[5] * oz;
    let ao_y = a[3] * ox + a[1] * oy + a[4] * oz;
    let ao_z = a[5] * ox + a[4] * oy + a[2] * oz;
    let big_d = 2.0 * a[3];
    let big_e = 2.0 * a[4];
    let big_f = 2.0 * a[5];
    let big_g = b[0] - 2.0 * ao_x;
    let big_h = b[1] - 2.0 * ao_y;
    let big_j = b[2] - 2.0 * ao_z;
    let big_k = q.c - (b[0] * ox + b[1] * oy + b[2] * oz) + (ox * ao_x + oy * ao_y + oz * ao_z);
    [
        a[0], a[1], a[2], big_d, big_e, big_f, big_g, big_h, big_j, big_k,
    ]
}

fn quadric_to_openmc(q: &crate::surface::Quadric) -> (&'static str, Vec<f64>) {
    let a = &q.a;
    let b = &q.b;
    let o = q.origin;
    let off_diag_zero = a[3].abs() < 1e-12 && a[4].abs() < 1e-12 && a[5].abs() < 1e-12;
    if off_diag_zero {
        // Sphere: a0 == a1 == a2 > 0
        let k = a[0];
        if k > 1e-15 && (a[1] - k).abs() <= 1e-11 * k && (a[2] - k).abs() <= 1e-11 * k {
            let cx = o[0] - b[0] / (2.0 * k);
            let cy = o[1] - b[1] / (2.0 * k);
            let cz = o[2] - b[2] / (2.0 * k);
            let r2 = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) / (4.0 * k * k) - q.c / k;
            if r2 > 0.0 {
                return ("sphere", vec![cx, cy, cz, r2.sqrt()]);
            }
        }
        // Axis-aligned cylinders
        for (axis, u, v, stype) in [
            (0usize, 1usize, 2usize, "x-cylinder"),
            (1usize, 0usize, 2usize, "y-cylinder"),
            (2usize, 0usize, 1usize, "z-cylinder"),
        ] {
            let ku = a[u];
            let kv = a[v];
            if a[axis].abs() < 1e-12
                && b[axis].abs() < 1e-12
                && ku > 1e-15
                && (kv - ku).abs() <= 1e-11 * ku
            {
                let cu = o[u] - b[u] / (2.0 * ku);
                let cv = o[v] - b[v] / (2.0 * ku);
                let r2 = (b[u] * b[u] + b[v] * b[v]) / (4.0 * ku * ku) - q.c / ku;
                if r2 > 0.0 {
                    return (stype, vec![cu, cv, r2.sqrt()]);
                }
            }
        }
    }
    ("quadric", expand_quadric_coeffs(q).to_vec())
}

fn plane_to_openmc(n: Vec3, d: f64) -> (&'static str, Vec<f64>) {
    if (n[0] - 1.0).abs() < 1e-12 && n[1].abs() < 1e-12 && n[2].abs() < 1e-12 {
        ("x-plane", vec![d])
    } else if n[0].abs() < 1e-12 && (n[1] - 1.0).abs() < 1e-12 && n[2].abs() < 1e-12 {
        ("y-plane", vec![d])
    } else if n[0].abs() < 1e-12 && n[1].abs() < 1e-12 && (n[2] - 1.0).abs() < 1e-12 {
        ("z-plane", vec![d])
    } else {
        ("plane", vec![n[0], n[1], n[2], d])
    }
}

fn collect_code_senses(code: &[u32], out: &mut HashMap<usize, (bool, bool)>) {
    for (s, want_pos) in expr::leaves(code) {
        let entry = out.entry(s as usize).or_insert((false, false));
        if want_pos {
            entry.1 = true;
        } else {
            entry.0 = true;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ExprKind {
    Leaf,
    And,
    Or,
    EmptyTrue,
    EmptyFalse,
}

fn decompile_node(
    code: &[u32],
    idx: usize,
    shape_map: &[ExportedShape],
) -> (String, ExprKind, usize) {
    let w = code[idx];
    if w & expr::NODE == 0 {
        let shape_idx = (w & expr::MASK) as usize;
        let want_pos = (w & expr::POS) != 0;
        let s = match shape_map[shape_idx] {
            ExportedShape::Single { sid } => {
                if want_pos {
                    sid.to_string()
                } else {
                    format!("-{sid}")
                }
            }
            ExportedShape::Cone {
                quad_sid,
                plane_sid,
            } => {
                if want_pos {
                    format!("({quad_sid} | -{plane_sid})")
                } else {
                    format!("(-{quad_sid} {plane_sid})")
                }
            }
        };
        return (s, ExprKind::Leaf, idx + 1);
    }

    let is_or = (w & expr::OR) != 0;
    let len = (w & expr::MASK) as usize;
    let end = idx + 1 + len;
    // Skip the node header and its box word (`code[idx + 1]`).
    let mut cur = idx + 2;
    let mut parts: Vec<(String, ExprKind)> = Vec::new();
    while cur < end {
        let (text, kind, next) = decompile_node(code, cur, shape_map);
        cur = next;
        match (is_or, kind) {
            (false, ExprKind::EmptyTrue) => {}
            (true, ExprKind::EmptyFalse) => {}
            (false, ExprKind::And) | (true, ExprKind::Or) => {
                parts.push((text, if is_or { ExprKind::Or } else { ExprKind::And }));
            }
            (_, k) => parts.push((text, k)),
        }
    }

    if parts.is_empty() {
        return if is_or {
            (String::new(), ExprKind::EmptyFalse, end)
        } else {
            (String::new(), ExprKind::EmptyTrue, end)
        };
    }

    if parts.len() == 1 {
        let (text, kind) = parts.into_iter().next().unwrap();
        return (text, kind, end);
    }

    let sep = if is_or { " | " } else { " " };
    let my_kind = if is_or { ExprKind::Or } else { ExprKind::And };
    let mut out = String::new();
    for (k, (text, child_kind)) in parts.into_iter().enumerate() {
        if k > 0 {
            out.push_str(sep);
        }
        let needs_parens = (is_or && child_kind == ExprKind::And)
            || (!is_or && child_kind == ExprKind::Or)
            || child_kind == ExprKind::EmptyFalse;
        if needs_parens && !(text.starts_with('(') && text.ends_with(')')) {
            out.push('(');
            out.push_str(&text);
            out.push(')');
        } else {
            out.push_str(&text);
        }
    }
    (out, my_kind, end)
}

fn format_transform_attrs(aff: &Affine) -> String {
    let mut out = String::new();
    let t = aff.inverse().disp;
    if norm(t) > 1e-12 {
        let _ = write!(
            out,
            " translation=\"{} {} {}\"",
            fmt_num(t[0]),
            fmt_num(t[1]),
            fmt_num(t[2])
        );
    }
    if !aff.is_identity_rotation() {
        let r = aff.rot;
        let _ = write!(
            out,
            " rotation=\"{} {} {} {} {} {} {} {} {}\"",
            fmt_num(r[0][0]),
            fmt_num(r[0][1]),
            fmt_num(r[0][2]),
            fmt_num(r[1][0]),
            fmt_num(r[1][1]),
            fmt_num(r[1][2]),
            fmt_num(r[2][0]),
            fmt_num(r[2][1]),
            fmt_num(r[2][2]),
        );
    }
    out
}

fn near_zero(v: f64, scale: f64) -> bool {
    v.abs() <= 1e-9 * scale.max(1.0)
}

enum RectBasisKind {
    Aligned {
        dims: usize, // 2 or 3
        lower_left: Vec<f64>,
        pitch: Vec<f64>,
    },
    Unsupported(&'static str),
}

fn inspect_rect_lattice_basis(lat: &crate::lattice::Lattice, lo: [i32; 3]) -> RectBasisKind {
    let bx = lat.basis[0];
    let by = lat.basis[1];
    let bz = lat.basis[2];
    let px = bx[0];
    let py = by[1];
    if px <= 0.0
        || py <= 0.0
        || !near_zero(bx[1], px)
        || !near_zero(bx[2], px)
        || !near_zero(by[0], py)
        || !near_zero(by[2], py)
    {
        return RectBasisKind::Unsupported("non-axis-aligned or negative-step LAT=1 lattice basis");
    }
    let c_lo = [
        lat.center[0] + lo[0] as f64 * bx[0] + lo[1] as f64 * by[0] + lo[2] as f64 * bz[0],
        lat.center[1] + lo[0] as f64 * bx[1] + lo[1] as f64 * by[1] + lo[2] as f64 * bz[1],
        lat.center[2] + lo[0] as f64 * bx[2] + lo[1] as f64 * by[2] + lo[2] as f64 * bz[2],
    ];
    if lat.bounded[2] {
        let pz = bz[2];
        if pz <= 0.0 || !near_zero(bz[0], pz) || !near_zero(bz[1], pz) {
            return RectBasisKind::Unsupported(
                "non-axis-aligned or negative-step 3D LAT=1 z-basis",
            );
        }
        RectBasisKind::Aligned {
            dims: 3,
            lower_left: vec![c_lo[0] - 0.5 * px, c_lo[1] - 0.5 * py, c_lo[2] - 0.5 * pz],
            pitch: vec![px, py, pz],
        }
    } else {
        RectBasisKind::Aligned {
            dims: 2,
            lower_left: vec![c_lo[0] - 0.5 * px, c_lo[1] - 0.5 * py],
            pitch: vec![px, py],
        }
    }
}

fn bounds_for_uniform_lattice(bbox: &Aabb, lat: &crate::lattice::Lattice) -> ([i32; 3], [i32; 3]) {
    let px = lat.basis[0][0].abs().max(1e-6);
    let py = lat.basis[1][1].abs().max(1e-6);
    let i_min = if bbox.lo[0].is_finite() {
        ((bbox.lo[0] - lat.center[0]) / px - 0.5).floor() as i32
    } else {
        -2
    };
    let i_max = if bbox.hi[0].is_finite() {
        ((bbox.hi[0] - lat.center[0]) / px + 0.5).ceil() as i32
    } else {
        2
    };
    let j_min = if bbox.lo[1].is_finite() {
        ((bbox.lo[1] - lat.center[1]) / py - 0.5).floor() as i32
    } else {
        -2
    };
    let j_max = if bbox.hi[1].is_finite() {
        ((bbox.hi[1] - lat.center[1]) / py + 0.5).ceil() as i32
    } else {
        2
    };
    let (k_min, k_max) = if lat.bounded[2] {
        let pz = lat.basis[2][2].abs().max(1e-6);
        let kl = if bbox.lo[2].is_finite() {
            ((bbox.lo[2] - lat.center[2]) / pz - 0.5).floor() as i32
        } else {
            -2
        };
        let kh = if bbox.hi[2].is_finite() {
            ((bbox.hi[2] - lat.center[2]) / pz + 0.5).ceil() as i32
        } else {
            2
        };
        (kl, kh.max(kl))
    } else {
        (0, 0)
    };
    let lo = [i_min, j_min, k_min];
    let size = [
        (i_max - i_min + 1).clamp(1, 64),
        (j_max - j_min + 1).clamp(1, 64),
        (k_max - k_min + 1).clamp(1, 64),
    ];
    (lo, size)
}

impl Model {
    /// Export this compiled geometry and its material definitions as a
    /// self-contained OpenMC `<model>` XML document.
    ///
    /// Returns [`OpenMcExport`] containing the XML string and any non-fatal
    /// warnings about features without an exact OpenMC XML equivalent.
    pub fn to_openmc_xml(&self) -> OpenMcExport {
        let mut warnings: Vec<String> = Vec::new();

        // Analyze root vs child surface usage for automatic vacuum promotion
        // on outer graveyard boundary surfaces.
        let mut live_root_senses: HashMap<usize, (bool, bool)> = HashMap::new();
        let mut grave_root_senses: HashMap<usize, (bool, bool)> = HashMap::new();
        let mut child_senses: HashMap<usize, (bool, bool)> = HashMap::new();
        for cell in &self.cells {
            if cell.unsupported.is_some() {
                continue;
            }
            let code = &self.code[cell.code_start..cell.code_start + cell.code_len as usize];
            if cell.unit == 0 {
                if cell.imp_zero {
                    collect_code_senses(code, &mut grave_root_senses);
                } else {
                    collect_code_senses(code, &mut live_root_senses);
                }
            } else {
                collect_code_senses(code, &mut child_senses);
            }
        }

        let mut next_surf_id: i64 = 1;
        let mut next_cell_id: i64 = self.cells.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        next_cell_id = next_cell_id.max(1);

        let mut exported_shapes: Vec<ExportedShape> = Vec::with_capacity(self.shapes.len());
        let mut openmc_surfaces: Vec<OpenMcSurfaceSpec> = Vec::with_capacity(self.shapes.len());

        for (shape_idx, shape) in self.shapes.iter().enumerate() {
            let orig_sid = self.surface_ids[shape_idx].id;
            let explicit_bnd = self.surface_boundary(orig_sid);
            let promoted_vacuum =
                matches!(explicit_bnd, None | Some(SurfaceBoundary::Transmission))
                    && !child_senses.contains_key(&shape_idx)
                    && grave_root_senses.contains_key(&shape_idx)
                    && matches!(
                        live_root_senses.get(&shape_idx),
                        Some((true, false)) | Some((false, true))
                    );

            let boundary = match explicit_bnd {
                Some(SurfaceBoundary::Reflective) => "reflective",
                Some(SurfaceBoundary::White) => "white",
                Some(SurfaceBoundary::Vacuum) => "vacuum",
                Some(SurfaceBoundary::Periodic(_)) => {
                    warnings.push(format!(
                        "MCNP surface {orig_sid} has periodic boundary condition; exported as `periodic`"
                    ));
                    "periodic"
                }
                _ if promoted_vacuum => "vacuum",
                _ => "transmission",
            };

            match shape {
                Shape::Plane { n, d } => {
                    let sid = next_surf_id;
                    next_surf_id += 1;
                    let (stype, coeffs) = plane_to_openmc(*n, *d);
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: sid,
                        stype,
                        coeffs,
                        boundary,
                    });
                    exported_shapes.push(ExportedShape::Single { sid });
                }
                Shape::Quadric(q) => {
                    let sid = next_surf_id;
                    next_surf_id += 1;
                    let (stype, coeffs) = quadric_to_openmc(q);
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: sid,
                        stype,
                        coeffs,
                        boundary,
                    });
                    exported_shapes.push(ExportedShape::Single { sid });
                }
                Shape::Cone(cone) => {
                    let quad_sid = next_surf_id;
                    let plane_sid = next_surf_id + 1;
                    next_surf_id += 2;
                    let (_, q_coeffs) = quadric_to_openmc(&cone.q);
                    let q_type = if q_coeffs.len() == 10 {
                        "quadric"
                    } else {
                        warnings.push(format!(
                            "cone shape on surface {orig_sid} degenerated to non-quadric form"
                        ));
                        "quadric"
                    };
                    let q_coeffs = if q_coeffs.len() == 10 {
                        q_coeffs
                    } else {
                        expand_quadric_coeffs(&cone.q).to_vec()
                    };
                    let d_plane = dot(cone.axis, cone.apex);
                    let (p_type, p_coeffs) = plane_to_openmc(cone.axis, d_plane);
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: quad_sid,
                        stype: q_type,
                        coeffs: q_coeffs,
                        boundary,
                    });
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: plane_sid,
                        stype: p_type,
                        coeffs: p_coeffs,
                        boundary: "transmission",
                    });
                    exported_shapes.push(ExportedShape::Cone {
                        quad_sid,
                        plane_sid,
                    });
                }
                Shape::Torus(tor) => {
                    let sid = next_surf_id;
                    next_surf_id += 1;
                    if !tor.frame.is_identity_rotation() {
                        warnings.push(format!(
                            "rotated torus on surface {orig_sid} cannot be represented identically in OpenMC XML; exporting unrotated frame origin"
                        ));
                    }
                    let center = tor.frame.inverse().disp;
                    let stype = match tor.axis {
                        0 => "x-torus",
                        1 => "y-torus",
                        _ => "z-torus",
                    };
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: sid,
                        stype,
                        coeffs: vec![center[0], center[1], center[2], tor.a, tor.b, tor.c],
                        boundary,
                    });
                    exported_shapes.push(ExportedShape::Single { sid });
                }
                Shape::Mesh(m) => {
                    let sid = next_surf_id;
                    next_surf_id += 1;
                    warnings.push(format!(
                        "surface {orig_sid} is a DAGMC faceted mesh ({} triangles); exporting bounding sphere placeholder instead of exact mesh",
                        m.triangles.len()
                    ));
                    let c = m.bbox.center();
                    let dx = m.bbox.hi[0] - c[0];
                    let dy = m.bbox.hi[1] - c[1];
                    let dz = m.bbox.hi[2] - c[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
                    openmc_surfaces.push(OpenMcSurfaceSpec {
                        id: sid,
                        stype: "sphere",
                        coeffs: vec![c[0], c[1], c[2], r],
                        boundary,
                    });
                    exported_shapes.push(ExportedShape::Single { sid });
                }
            }
        }

        // Map `(material_id, density_bits)` -> unique OpenMC material ID.
        // Cells referencing the same MCNP `Mn` card at multiple densities get separate OpenMC `<material>` tags.
        let mut mat_key_to_omc: BTreeMap<(i64, u64), i64> = BTreeMap::new();
        let mut first_mat_id_used: HashMap<i64, u64> = HashMap::new();
        let mut next_mat_id: i64 = 1;
        for cell in &self.cells {
            if cell.material > 0 {
                next_mat_id = next_mat_id.max(cell.material + 1);
            }
        }
        let mut mat_entries: Vec<(i64, i64, f64)> = Vec::new();
        for cell in &self.cells {
            if cell.imp_zero && cell.unit == 0 {
                continue;
            }
            if cell.material <= 0 {
                continue;
            }
            let key = (cell.material, cell.density.to_bits());
            if mat_key_to_omc.contains_key(&key) {
                continue;
            }
            let omc_id = match first_mat_id_used.get(&cell.material) {
                None => {
                    first_mat_id_used.insert(cell.material, cell.density.to_bits());
                    cell.material
                }
                Some(_) => {
                    let fresh = next_mat_id;
                    next_mat_id += 1;
                    warnings.push(format!(
                        "MCNP material {} is used at multiple densities; assigning OpenMC material {fresh} for density {}",
                        cell.material,
                        fmt_num(cell.density)
                    ));
                    fresh
                }
            };
            mat_key_to_omc.insert(key, omc_id);
            mat_entries.push((omc_id, cell.material, cell.density));
        }

        // Map unit indices to OpenMC universe IDs; unit 0 becomes universe 0.
        let mut max_univ_id: i64 = 0;
        for (uidx, u) in self.units.iter().enumerate() {
            if uidx > 0 {
                max_univ_id = max_univ_id.max(u.universe);
            }
        }
        let mut next_univ_id = (max_univ_id + 1).max(1000);
        let unit_omc_ids: Vec<i64> = (0..self.units.len())
            .map(|uidx| {
                if uidx == 0 {
                    0
                } else {
                    let raw = self.units[uidx].universe;
                    if raw == 0 {
                        let id = next_univ_id;
                        next_univ_id += 1;
                        id
                    } else {
                        raw
                    }
                }
            })
            .collect();
        let unit_id_of = |unit_idx: u32| -> i64 { unit_omc_ids[unit_idx as usize] };

        // Helper cells/universes/lattices synthesized for Lattice fills.
        let mut extra_cells_xml: Vec<String> = Vec::new();
        let mut lattices_xml: Vec<String> = Vec::new();
        let mut own_helper_univ: HashMap<(i64, u64), i64> = HashMap::new();
        let mut wrap_helper_univ: HashMap<(i64, String), i64> = HashMap::new();

        // Pre-pass cells to collect unique cell IDs and emit <cell> XML strings.
        let mut used_cell_ids: BTreeSet<i64> = BTreeSet::new();
        let mut cells_xml: Vec<String> = Vec::new();
        let mut alloc_cell_id = |preferred: i64| -> i64 {
            if preferred > 0 && !used_cell_ids.contains(&preferred) {
                used_cell_ids.insert(preferred);
                preferred
            } else {
                while used_cell_ids.contains(&next_cell_id) {
                    next_cell_id += 1;
                }
                let id = next_cell_id;
                used_cell_ids.insert(id);
                next_cell_id += 1;
                id
            }
        };

        let wrap_target_if_transformed = |target: &crate::lattice::Target,
                                          unit_id_of: &dyn Fn(u32) -> i64,
                                          next_univ_id: &mut i64,
                                          alloc_cell: &mut dyn FnMut(i64) -> i64,
                                          extra_cells_xml: &mut Vec<String>,
                                          wrap_helper_univ: &mut HashMap<(i64, String), i64>|
         -> i64 {
            let base_u = unit_id_of(target.unit);
            let Some(aff) = target.transform() else {
                return base_u;
            };
            let tr_attrs = format_transform_attrs(aff);
            if tr_attrs.is_empty() {
                return base_u;
            }
            if let Some(&cached) = wrap_helper_univ.get(&(base_u, tr_attrs.clone())) {
                return cached;
            }
            let hu = *next_univ_id;
            *next_univ_id += 1;
            let hc = alloc_cell(0);
            extra_cells_xml.push(format!(
                "    <cell id=\"{hc}\" universe=\"{hu}\" fill=\"{base_u}\"{tr_attrs}/>"
            ));
            wrap_helper_univ.insert((base_u, tr_attrs), hu);
            hu
        };

        let alloc_own_universe = |cell: &Cell,
                                  mat_key_to_omc: &BTreeMap<(i64, u64), i64>,
                                  next_univ_id: &mut i64,
                                  alloc_cell: &mut dyn FnMut(i64) -> i64,
                                  extra_cells_xml: &mut Vec<String>,
                                  own_helper_univ: &mut HashMap<(i64, u64), i64>|
         -> i64 {
            let key = (cell.material, cell.density.to_bits());
            if let Some(&hu) = own_helper_univ.get(&key) {
                return hu;
            }
            let hu = *next_univ_id;
            *next_univ_id += 1;
            let hc = alloc_cell(0);
            let mat_attr = if cell.material > 0 {
                let omc_m = mat_key_to_omc.get(&key).copied().unwrap_or(cell.material);
                format!(" material=\"{omc_m}\"")
            } else {
                " material=\"void\"".to_string()
            };
            extra_cells_xml.push(format!(
                "    <cell id=\"{hc}\" universe=\"{hu}\"{mat_attr}/>"
            ));
            own_helper_univ.insert(key, hu);
            hu
        };

        for cell in &self.cells {
            if cell.imp_zero && cell.unit == 0 {
                continue;
            }
            if let Some(reason) = &cell.unsupported {
                warnings.push(format!(
                    "skipping unsupported MCNP cell {}: {reason}",
                    cell.id
                ));
                continue;
            }

            let cid = alloc_cell_id(cell.id);
            let uid = unit_id_of(cell.unit);
            let code = &self.code[cell.code_start..cell.code_start + cell.code_len as usize];
            let (region_str, kind, _) = decompile_node(code, 0, &exported_shapes);
            if kind == ExprKind::EmptyFalse {
                warnings.push(format!(
                    "cell {} compiled to empty union expression; skipped",
                    cell.id
                ));
                continue;
            }

            let mut attrs = format!("id=\"{cid}\"");
            if uid != 0 {
                let _ = write!(attrs, " universe=\"{uid}\"");
            }

            let mut tr_attrs = String::new();
            match &cell.fill {
                None => {
                    if cell.material > 0 {
                        let omc_m = mat_key_to_omc
                            .get(&(cell.material, cell.density.to_bits()))
                            .copied()
                            .unwrap_or(cell.material);
                        let _ = write!(attrs, " material=\"{omc_m}\"");
                    } else {
                        attrs.push_str(" material=\"void\"");
                    }
                }
                Some(Fill::Universe(target)) => {
                    let fill_u = unit_id_of(target.unit);
                    let _ = write!(attrs, " fill=\"{fill_u}\"");
                    if let Some(aff) = target.transform() {
                        tr_attrs = format_transform_attrs(aff);
                    }
                }
                Some(Fill::Lattice(lat_idx)) => {
                    let lat = &self.lattices[*lat_idx as usize];
                    let lat_id = next_univ_id;
                    next_univ_id += 1;

                    if lat.hexagonal {
                        if let Some(xml_lat) = build_openmc_hex_lattice(
                            lat_id,
                            lat,
                            cell,
                            &unit_id_of,
                            &mut next_univ_id,
                            &mut alloc_cell_id,
                            &mat_key_to_omc,
                            &mut extra_cells_xml,
                            &mut own_helper_univ,
                            &mut wrap_helper_univ,
                            &mut warnings,
                        ) {
                            lattices_xml.push(xml_lat);
                            let _ = write!(attrs, " fill=\"{lat_id}\"");
                        } else {
                            let fallback_u = lat
                                .targets()
                                .next()
                                .map(|t| unit_id_of(t.unit))
                                .unwrap_or(0);
                            if fallback_u > 0 {
                                let _ = write!(attrs, " fill=\"{fallback_u}\"");
                            } else {
                                attrs.push_str(" material=\"void\"");
                            }
                        }
                    } else {
                        let (lo, size, is_uniform, uniform_u) = match &lat.fill {
                            LatticeFill::Uniform(t) => {
                                let (lo, size) = bounds_for_uniform_lattice(&cell.bbox, lat);
                                let tu = wrap_target_if_transformed(
                                    t,
                                    &unit_id_of,
                                    &mut next_univ_id,
                                    &mut alloc_cell_id,
                                    &mut extra_cells_xml,
                                    &mut wrap_helper_univ,
                                );
                                (lo, size, true, Some(tu))
                            }
                            LatticeFill::Array { lo, size, .. } => (*lo, *size, false, None),
                        };

                        match inspect_rect_lattice_basis(lat, lo) {
                            RectBasisKind::Aligned {
                                dims,
                                lower_left,
                                pitch,
                            } => {
                                let nx = size[0].max(1) as usize;
                                let ny = size[1].max(1) as usize;
                                let nz = if dims == 3 {
                                    size[2].max(1) as usize
                                } else {
                                    1
                                };
                                let mut univ_tokens = Vec::with_capacity(nx * ny * nz);

                                for k in 0..nz {
                                    for j in (0..ny).rev() {
                                        for i in 0..nx {
                                            let ix = [
                                                lo[0] + i as i32,
                                                lo[1] + j as i32,
                                                lo[2] + k as i32,
                                            ];
                                            let u_elem = match lat.element(ix) {
                                                crate::lattice::Element::Fill(t) => {
                                                    wrap_target_if_transformed(
                                                        t,
                                                        &unit_id_of,
                                                        &mut next_univ_id,
                                                        &mut alloc_cell_id,
                                                        &mut extra_cells_xml,
                                                        &mut wrap_helper_univ,
                                                    )
                                                }
                                                crate::lattice::Element::Own
                                                | crate::lattice::Element::Missing => {
                                                    alloc_own_universe(
                                                        cell,
                                                        &mat_key_to_omc,
                                                        &mut next_univ_id,
                                                        &mut alloc_cell_id,
                                                        &mut extra_cells_xml,
                                                        &mut own_helper_univ,
                                                    )
                                                }
                                            };
                                            univ_tokens.push(u_elem.to_string());
                                        }
                                    }
                                }

                                let dim_str = if dims == 3 {
                                    format!("{nx} {ny} {nz}")
                                } else {
                                    format!("{nx} {ny}")
                                };
                                let ll_str = lower_left
                                    .iter()
                                    .map(|&v| fmt_num(v))
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                let pitch_str = pitch
                                    .iter()
                                    .map(|&v| fmt_num(v))
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                let outer_tag = if is_uniform {
                                    uniform_u
                                        .map(|u| format!("\n      <outer>{u}</outer>"))
                                        .unwrap_or_default()
                                } else {
                                    String::new()
                                };

                                lattices_xml.push(format!(
                                    "    <lattice id=\"{lat_id}\">\n      <dimension>{dim_str}</dimension>\n      <lower_left>{ll_str}</lower_left>\n      <pitch>{pitch_str}</pitch>{outer_tag}\n      <universes>\n        {}\n      </universes>\n    </lattice>",
                                    univ_tokens.join(" ")
                                ));
                                let _ = write!(attrs, " fill=\"{lat_id}\"");
                            }
                            RectBasisKind::Unsupported(reason) => {
                                warnings.push(format!(
                                    "cell {}: {reason}; OpenMC <lattice> cannot represent skewed or negative lattice vectors identically",
                                    cell.id
                                ));
                                let fallback_u = lat
                                    .targets()
                                    .next()
                                    .map(|t| unit_id_of(t.unit))
                                    .unwrap_or(0);
                                if fallback_u > 0 {
                                    let _ = write!(attrs, " fill=\"{fallback_u}\"");
                                } else {
                                    attrs.push_str(" material=\"void\"");
                                }
                            }
                        }
                    }
                }
            }

            if let Some(temp) = cell.temperature_k {
                let _ = write!(attrs, " temperature=\"{}\"", fmt_num(temp));
            }
            if !matches!(cell.fill, Some(Fill::Lattice(_))) && !region_str.is_empty() {
                let _ = write!(attrs, " region=\"{}\"", xml_escape(&region_str));
            }
            attrs.push_str(&tr_attrs);
            cells_xml.push(format!("    <cell {attrs}/>"));
        }

        // Format <materials> section
        let mut xml = String::with_capacity(8192);
        xml.push_str("<?xml version='1.0' encoding='utf-8'?>\n");
        xml.push_str("<!-- Exported from compiled geometry by llevant -->\n");
        xml.push_str("<model>\n");

        if !mat_entries.is_empty() {
            xml.push_str("  <materials>\n");
            for (omc_mat_id, orig_mat_id, density) in &mat_entries {
                let _ = writeln!(xml, "    <material id=\"{omc_mat_id}\">");
                if *density < 0.0 {
                    let _ = writeln!(
                        xml,
                        "      <density units=\"g/cm3\" value=\"{}\"/>",
                        fmt_num(density.abs())
                    );
                } else if *density > 0.0 {
                    let _ = writeln!(
                        xml,
                        "      <density units=\"atom/b-cm\" value=\"{}\"/>",
                        fmt_num(*density)
                    );
                } else {
                    xml.push_str("      <density units=\"g/cm3\" value=\"1\"/>\n");
                }

                if let Some(nuclides) = self.material(*orig_mat_id) {
                    if nuclides.is_empty() {
                        warnings.push(format!(
                            "material {orig_mat_id} has no nuclides; emitting placeholder H1"
                        ));
                        xml.push_str("      <nuclide name=\"H1\" ao=\"1\"/>\n");
                    } else {
                        for (zaid, frac) in nuclides {
                            let (attr_name, val) = if *frac < 0.0 {
                                ("wo", -*frac)
                            } else {
                                ("ao", *frac)
                            };
                            match zaid_to_openmc(zaid) {
                                Some((name, true)) => {
                                    let _ = writeln!(
                                        xml,
                                        "      <nuclide name=\"{}0\" {attr_name}=\"{}\"/>",
                                        xml_escape(&name),
                                        fmt_num(val)
                                    );
                                }
                                Some((name, false)) => {
                                    let _ = writeln!(
                                        xml,
                                        "      <nuclide name=\"{}\" {attr_name}=\"{}\"/>",
                                        xml_escape(&name),
                                        fmt_num(val)
                                    );
                                }
                                None => {
                                    warnings.push(format!(
                                        "material {orig_mat_id}: unrecognized ZAID `{zaid}`; skipped"
                                    ));
                                }
                            }
                        }
                    }
                } else {
                    warnings.push(format!(
                        "material {orig_mat_id} missing Mn card definition; emitting placeholder H1"
                    ));
                    xml.push_str("      <nuclide name=\"H1\" ao=\"1\"/>\n");
                }

                if let Some(sabs) = self.material_sab(*orig_mat_id) {
                    for s in sabs {
                        let _ = writeln!(xml, "      <sab name=\"{}\"/>", xml_escape(s));
                    }
                }
                xml.push_str("    </material>\n");
            }
            xml.push_str("  </materials>\n");
        } else {
            xml.push_str("  <materials/>\n");
        }

        // Format <geometry> section
        xml.push_str("  <geometry>\n");
        for s in &openmc_surfaces {
            let coeff_str = s
                .coeffs
                .iter()
                .map(|&v| fmt_num(v))
                .collect::<Vec<_>>()
                .join(" ");
            if s.boundary == "transmission" {
                let _ = writeln!(
                    xml,
                    "    <surface id=\"{}\" type=\"{}\" coeffs=\"{}\"/>",
                    s.id, s.stype, coeff_str
                );
            } else {
                let _ = writeln!(
                    xml,
                    "    <surface id=\"{}\" type=\"{}\" coeffs=\"{}\" boundary=\"{}\"/>",
                    s.id, s.stype, coeff_str, s.boundary
                );
            }
        }
        for c in &cells_xml {
            xml.push_str(c);
            xml.push('\n');
        }
        for c in &extra_cells_xml {
            xml.push_str(c);
            xml.push('\n');
        }
        for l in &lattices_xml {
            xml.push_str(l);
            xml.push('\n');
        }
        xml.push_str("  </geometry>\n");
        xml.push_str("</model>\n");

        OpenMcExport { xml, warnings }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_openmc_hex_lattice(
    lat_id: i64,
    lat: &crate::lattice::Lattice,
    cell: &Cell,
    unit_id_of: &dyn Fn(u32) -> i64,
    next_univ_id: &mut i64,
    alloc_cell: &mut dyn FnMut(i64) -> i64,
    mat_key_to_omc: &BTreeMap<(i64, u64), i64>,
    extra_cells_xml: &mut Vec<String>,
    own_helper_univ: &mut HashMap<(i64, u64), i64>,
    wrap_helper_univ: &mut HashMap<(i64, String), i64>,
    warnings: &mut Vec<String>,
) -> Option<String> {
    let LatticeFill::Array { lo, size, .. } = &lat.fill else {
        warnings.push(format!(
            "cell {}: uniform LAT=2 hexagonal lattice cannot be exported without finite ring count",
            cell.id
        ));
        return None;
    };

    // Determine OpenMC orientation (`x` or `y`) from basis vectors:
    // y-orientation: basis[0] = (sqrt(3)/2*p, 0.5*p, 0), basis[1] = (0, p, 0)
    // x-orientation: basis[0] = (p, 0, 0), basis[1] = (0.5*p, sqrt(3)/2*p, 0)
    let bx = lat.basis[0];
    let by = lat.basis[1];
    let pitch_xy = norm(by);
    if pitch_xy <= 0.0 || !near_zero(bx[2], pitch_xy) || !near_zero(by[2], pitch_xy) {
        warnings.push(format!(
            "cell {}: non-planar LAT=2 hexagonal lattice cannot be exported to OpenMC <hex_lattice>",
            cell.id
        ));
        return None;
    }

    let sqrt3_half = 3.0_f64.sqrt() * 0.5;
    let orientation = if near_zero(bx[1], pitch_xy)
        && (bx[0] - pitch_xy).abs() <= 1e-6 * pitch_xy
        && (by[0] - 0.5 * pitch_xy).abs() <= 1e-6 * pitch_xy
        && (by[1] - sqrt3_half * pitch_xy).abs() <= 1e-6 * pitch_xy
    {
        'x'
    } else if near_zero(by[0], pitch_xy)
        && (by[1] - pitch_xy).abs() <= 1e-6 * pitch_xy
        && (bx[0] - sqrt3_half * pitch_xy).abs() <= 1e-6 * pitch_xy
        && (bx[1] - 0.5 * pitch_xy).abs() <= 1e-6 * pitch_xy
    {
        'y'
    } else {
        warnings.push(format!(
            "cell {}: rotated or custom LAT=2 basis cannot be exported as OpenMC <hex_lattice>",
            cell.id
        ));
        return None;
    };

    // Determine n_rings covering valid ring elements in the MCNP array.
    let mut max_r: i32 = 0;
    let mut fallback_own_needed = false;
    for k in 0..size[2] {
        for j in 0..size[1] {
            for i in 0..size[0] {
                let ix = [lo[0] + i, lo[1] + j, lo[2] + k];
                if let crate::lattice::Element::Fill(_) = lat.element(ix) {
                    let r = ix[0].abs().max(ix[1].abs()).max((-ix[0] - ix[1]).abs());
                    max_r = max_r.max(r);
                }
            }
        }
    }
    let n_rings = (max_r + 1).max(1) as i64;
    let is_3d = lat.bounded[2];
    let nz = if is_3d { size[2].max(1) } else { 1 };
    let pz = if is_3d { lat.basis[2][2].abs() } else { 0.0 };
    if is_3d && (pz <= 0.0 || !near_zero(lat.basis[2][0], pz) || !near_zero(lat.basis[2][1], pz)) {
        warnings.push(format!(
            "cell {}: tilted 3D LAT=2 z-axis cannot be exported to OpenMC <hex_lattice>",
            cell.id
        ));
        return None;
    }

    let k0 = lo[2];
    let center = if is_3d {
        let z_mid = lat.center[2] + (k0 as f64 + 0.5 * (nz as f64 - 1.0)) * pz;
        [lat.center[0], lat.center[1], z_mid]
    } else {
        [lat.center[0], lat.center[1], 0.0]
    };

    let mut resolve_ix = |ix: [i32; 3]| -> i64 {
        match lat.element(ix) {
            crate::lattice::Element::Fill(t) => {
                let base_u = unit_id_of(t.unit);
                if let Some(aff) = t.transform() {
                    let tr_attrs = format_transform_attrs(aff);
                    if tr_attrs.is_empty() {
                        base_u
                    } else if let Some(&cached) = wrap_helper_univ.get(&(base_u, tr_attrs.clone()))
                    {
                        cached
                    } else {
                        let hu = *next_univ_id;
                        *next_univ_id += 1;
                        let hc = alloc_cell(0);
                        extra_cells_xml.push(format!(
                            "    <cell id=\"{hc}\" universe=\"{hu}\" fill=\"{base_u}\"{tr_attrs}/>"
                        ));
                        wrap_helper_univ.insert((base_u, tr_attrs), hu);
                        hu
                    }
                } else {
                    base_u
                }
            }
            _ => {
                fallback_own_needed = true;
                let key = (cell.material, cell.density.to_bits());
                if let Some(&hu) = own_helper_univ.get(&key) {
                    hu
                } else {
                    let hu = *next_univ_id;
                    *next_univ_id += 1;
                    let hc = alloc_cell(0);
                    let mat_attr = if cell.material > 0 {
                        let omc_m = mat_key_to_omc.get(&key).copied().unwrap_or(cell.material);
                        format!(" material=\"{omc_m}\"")
                    } else {
                        " material=\"void\"".to_string()
                    };
                    extra_cells_xml.push(format!(
                        "    <cell id=\"{hc}\" universe=\"{hu}\"{mat_attr}/>"
                    ));
                    own_helper_univ.insert(key, hu);
                    hu
                }
            }
        }
    };

    let is_valid = |i1: i64, i2: i64| i1.abs().max(i2.abs()).max((-i1 - i2).abs()) < n_rings;
    let mut tokens = Vec::new();
    for kz in 0..nz {
        let ik = k0 + kz;
        if orientation == 'y' {
            let mut x = 0i64;
            let mut alpha = n_rings - 1;
            loop {
                tokens.push(resolve_ix([x as i32, alpha as i32, ik]).to_string());
                x += 2;
                alpha -= 1;
                if !is_valid(x, alpha) {
                    alpha += x - 1;
                    x = 1 - x;
                    if !is_valid(x, alpha) {
                        x += 2;
                        alpha -= 1;
                        if !is_valid(x, alpha) {
                            break;
                        }
                    }
                }
            }
        } else {
            let mut alpha = 1 - n_rings;
            let mut y = n_rings - 1;
            loop {
                tokens.push(resolve_ix([alpha as i32, y as i32, ik]).to_string());
                alpha += 1;
                if !is_valid(alpha, y) {
                    alpha = 1 - n_rings;
                    y -= 1;
                    if y == -n_rings {
                        break;
                    }
                    while !is_valid(alpha, y) {
                        alpha += 1;
                    }
                }
            }
        }
    }

    let n_axial_attr = if is_3d {
        format!(" n_axial=\"{nz}\"")
    } else {
        String::new()
    };
    let center_str = if is_3d {
        format!(
            "{} {} {}",
            fmt_num(center[0]),
            fmt_num(center[1]),
            fmt_num(center[2])
        )
    } else {
        format!("{} {}", fmt_num(center[0]), fmt_num(center[1]))
    };
    let pitch_str = if is_3d {
        format!("{} {}", fmt_num(pitch_xy), fmt_num(pz))
    } else {
        fmt_num(pitch_xy)
    };

    Some(format!(
        "    <hex_lattice id=\"{lat_id}\" n_rings=\"{n_rings}\"{n_axial_attr} orientation=\"{orientation}\">\n      <center>{center_str}</center>\n      <pitch>{pitch_str}</pitch>\n      <universes>\n        {}\n      </universes>\n    </hex_lattice>",
        tokens.join(" ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Depth, Options, Status, Subject};

    fn roundtrip_check(
        mcnp: &str,
        bounds: ([f64; 3], [f64; 3]),
        n_pts: usize,
        compare_mat_id: bool,
    ) {
        let orig = Model::try_from_text(mcnp, &Options::default()).unwrap();
        let orig_err_diags: Vec<_> = orig
            .diagnostics()
            .iter()
            .filter(|d| !matches!(d.subject, Subject::Input))
            .collect();
        assert!(
            orig_err_diags.is_empty(),
            "orig model had diagnostics: {orig_err_diags:?}"
        );
        let exported = orig.to_openmc_xml();
        let re = Model::try_from_text(&exported.xml, &Options::default()).unwrap();
        let re_err_diags: Vec<_> = re
            .diagnostics()
            .iter()
            .filter(|d| !matches!(d.subject, Subject::Input))
            .collect();
        assert!(
            re_err_diags.is_empty(),
            "re-imported XML had diagnostics: {re_err_diags:?}\nXML:\n{}",
            exported.xml
        );
        assert!(
            re.cells().iter().all(|c| c.unsupported.is_none()),
            "re-imported XML has unsupported cells.\nXML:\n{}",
            exported.xml
        );

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f = || -> f64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let v = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
            (v >> 11) as f64 / ((1u64 << 53) as f64)
        };
        let mut pts = Vec::with_capacity(n_pts);
        for _ in 0..n_pts {
            pts.push([
                bounds.0[0] + next_f() * (bounds.1[0] - bounds.0[0]),
                bounds.0[1] + next_f() * (bounds.1[1] - bounds.0[1]),
                bounds.0[2] + next_f() * (bounds.1[2] - bounds.0[2]),
            ]);
        }
        let ca = orig.classify(&pts, Depth::All);
        let cb = re.classify(&pts, Depth::All);
        let mut checked = 0usize;
        let mut mismatches = 0usize;
        for i in 0..pts.len() {
            let la = &ca.labels[ca.ids[i] as usize];
            let lb = &cb.labels[cb.ids[i] as usize];
            if la.status == Status::OnSurface || lb.status == Status::OnSurface {
                continue;
            }
            checked += 1;
            let (ma, da) = mat_state(&orig, la);
            let (mb, db) = mat_state(&re, lb);
            let id_ok = if compare_mat_id {
                ma == mb
            } else {
                ma.is_some() == mb.is_some()
            };
            if !id_ok || (da - db).abs() > 1e-6 * da.abs().max(1.0) {
                mismatches += 1;
            }
        }
        assert!(checked > n_pts / 2);
        assert_eq!(
            mismatches, 0,
            "{mismatches} mismatches out of {checked} points.\nXML:\n{}",
            exported.xml
        );
    }

    fn mat_state(m: &Model, l: &crate::Label) -> (Option<i64>, f64) {
        if l.status != Status::Inside {
            return (None, 0.0);
        }
        let c = &m.cells()[l.path.last().unwrap().cell as usize];
        if c.imp_zero {
            (None, 0.0)
        } else {
            (Some(c.material), c.density)
        }
    }

    #[test]
    fn roundtrip_csg_macrobodies_and_cones() {
        let mcnp = "\
Test pin and macrobody cone
1 1 -10.5  -1              imp:n=1
2 2 -1.0    1 -2           imp:n=1
3 3 -7.8    2 -3.1 3.2 -3.3 3.4 -3.5 3.6  imp:n=1
4 4 -2.7   -4 -5 6         imp:n=1
5 0        #1 #2 #3 #4 -99 imp:n=1
99 0        99             imp:n=0

1 so 1.0
2 c/z 0 0 2.0
3 rpp -5 5 -5 5 -4 4
4 k/z 0 0 3 0.25 1
5 pz 7.0
6 pz 4.0
99 so 12.0

m1 92235.80c 0.05 92238.80c 0.95
m2 1001.80c 2 8016.80c 1
mt2 lwtr.20t
m3 26000.80c -1.0
m4 13027.80c 1.0
";
        roundtrip_check(
            mcnp,
            ([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0]),
            1200,
            true,
        );
        let orig = Model::try_from_text(mcnp, &Options::default()).unwrap();
        let exported = orig.to_openmc_xml();
        assert!(exported.xml.contains("<sab name=\"lwtr.20t\"/>"));
        assert!(exported.xml.contains("boundary=\"vacuum\""));
    }

    #[test]
    fn roundtrip_rotated_fill_and_rect_lattice() {
        let mcnp = "\
Lattice + rotated fill test
10 1 -10.0 -1 u=1 imp:n=1
11 2 -1.0   1 u=1 imp:n=1
12 3 -7.8 -11 u=2 imp:n=1
13 2 -1.0  11 u=2 imp:n=1
20 0 -21 22 -23 24 u=10 lat=1 fill=0:1 0:2 0:0
     1 2
     2 1
     1 1
     imp:n=1
100 0 -50 fill=10 (1) imp:n=1
999 0  50              imp:n=0

1 cz 0.4
11 cz 0.35
21 px 1.0
22 px -1.0
23 py 1.0
24 py -1.0
50 rpp -8 8 -8 8 -5 5

*tr1 1.5 -0.5 0  30 120 90  60 30 90  90 90 0
m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
m3 26056.80c 1.0
";
        roundtrip_check(mcnp, ([-7.0, -7.0, -4.0], [7.0, 7.0, 4.0]), 1200, true);
    }

    #[test]
    fn multi_density_material_splits_into_distinct_openmc_materials() {
        let mcnp = "\
Multi density
1 1 -1.0 -1 imp:n=1
2 1 -2.5  1 -2 imp:n=1
99 0      2 imp:n=0

1 so 2.0
2 so 5.0

m1 6000.80c 1.0
";
        let orig = Model::try_from_text(mcnp, &Options::default()).unwrap();
        let exported = orig.to_openmc_xml();
        assert!(!exported.warnings.is_empty());
        assert!(exported.xml.contains("id=\"1\""));
        assert!(exported.xml.contains("value=\"2.5\""));
        roundtrip_check(mcnp, ([-4.5, -4.5, -4.5], [4.5, 4.5, 4.5]), 800, false);
    }
}
