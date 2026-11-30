//! Watertight triangle-mesh solid geometry (`MeshSolid`) for DAGMC (`.h5m`), STL, and OBJ models.
//!
//! Uses double-precision Plücker watertight ray-triangle intersection (Woop–Benthin–Wald 2013)
//! accelerated by a binned-SAH `Bvh` over triangles, enabling exact point classification,
//! ray tracing, slice plotting, CPU rendering, and CSG + CAD hybrid cells.

use std::collections::HashMap;

use crate::bbox::Aabb;
use crate::bvh::Bvh;
use crate::surface::Side;
use crate::transform::Affine;
use crate::vec3::{cross, dot, norm, normalize, scale, sub, Vec3};

const QUERY_STACK: usize = 160;

/// Watertightness and topology diagnostics for a compiled [`MeshSolid`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WatertightReport {
    pub vertices: usize,
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub signed_volume: f64,
    pub is_watertight: bool,
}

/// Closed (or nearly closed) triangle-mesh boundary representation with outward normals.
///
/// Follows llevant's surface convention: inside is [`Side::Neg`] (`-id`), outside is [`Side::Pos`] (`+id`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MeshSolid {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub bbox: Aabb,
    pub(crate) bvh: Bvh,
}

impl PartialEq for MeshSolid {
    fn eq(&self, other: &Self) -> bool {
        self.vertices == other.vertices && self.triangles == other.triangles
    }
}

impl MeshSolid {
    /// Build a [`MeshSolid`] without vertex welding (`weld_tol = 0.0`).
    pub fn from_triangles(
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> Result<(Self, WatertightReport), String> {
        Self::from_triangles_welded(vertices, triangles, 0.0)
    }

    /// Build a [`MeshSolid`], optionally welding vertices within `weld_tol` cm,
    /// stripping degenerate triangles, normalizing outward winding if signed volume
    /// is negative, and constructing a triangle SAH `Bvh`.
    pub fn from_triangles_welded(
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
        weld_tol: f64,
    ) -> Result<(Self, WatertightReport), String> {
        if triangles.is_empty() {
            return Err("mesh has zero triangles".into());
        }

        let (welded_verts, mapped_tris) = if weld_tol > 0.0 && weld_tol.is_finite() {
            weld_vertices(vertices, triangles, weld_tol)?
        } else {
            for t in triangles {
                for &vi in t {
                    if vi as usize >= vertices.len() {
                        return Err(format!(
                            "triangle vertex index {vi} out of bounds (vertices: {})",
                            vertices.len()
                        ));
                    }
                }
            }
            (vertices.to_vec(), triangles.to_vec())
        };

        let mut clean_tris: Vec<[u32; 3]> = Vec::with_capacity(mapped_tris.len());
        for t in mapped_tris {
            if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                continue;
            }
            let v0 = welded_verts[t[0] as usize];
            let v1 = welded_verts[t[1] as usize];
            let v2 = welded_verts[t[2] as usize];
            let cr = cross(sub(v1, v0), sub(v2, v0));
            if dot(cr, cr) <= 1e-28 {
                continue;
            }
            clean_tris.push(t);
        }

        if clean_tris.is_empty() {
            return Err("mesh contains only degenerate zero-area triangles".into());
        }

        // Compact unused vertices after degenerate removal
        let mut used_map = vec![u32::MAX; welded_verts.len()];
        let mut compact_verts = Vec::new();
        for t in &mut clean_tris {
            for slot in t.iter_mut() {
                let old = *slot as usize;
                let mapped = used_map[old];
                if mapped == u32::MAX {
                    let next = compact_verts.len() as u32;
                    compact_verts.push(welded_verts[old]);
                    used_map[old] = next;
                    *slot = next;
                } else {
                    *slot = mapped;
                }
            }
        }

        // Normalize signed volume so normals point outward (V > 0).
        let mut signed_vol = 0.0f64;
        for t in &clean_tris {
            let v0 = compact_verts[t[0] as usize];
            let v1 = compact_verts[t[1] as usize];
            let v2 = compact_verts[t[2] as usize];
            signed_vol += dot(v0, cross(v1, v2));
        }
        signed_vol /= 6.0;
        if signed_vol < 0.0 {
            for t in &mut clean_tris {
                t.swap(1, 2);
            }
            signed_vol = -signed_vol;
        }

        // Topology check: edge multiplicity
        let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(clean_tris.len() * 3 / 2);
        for t in &clean_tris {
            for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let key = if a < b { (a, b) } else { (b, a) };
                *edges.entry(key).or_insert(0) += 1;
            }
        }
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        for &cnt in edges.values() {
            if cnt == 1 {
                boundary_edges += 1;
            } else if cnt > 2 {
                non_manifold_edges += 1;
            }
        }

        let (bbox, bvh) = build_bvh(&compact_verts, &clean_tris);
        let report = WatertightReport {
            vertices: compact_verts.len(),
            triangles: clean_tris.len(),
            boundary_edges,
            non_manifold_edges,
            signed_volume: signed_vol,
            is_watertight: boundary_edges == 0 && non_manifold_edges == 0,
        };
        Ok((
            Self {
                vertices: compact_verts,
                triangles: clean_tris,
                bbox,
                bvh,
            },
            report,
        ))
    }

    /// Return a new [`MeshSolid`] mapped into the parent frame under `t: parent -> local`.
    pub fn transformed(&self, t: &Affine) -> Self {
        let inv = t.inverse();
        let vertices: Vec<Vec3> = self.vertices.iter().map(|&v| inv.apply(v)).collect();
        let (bbox, bvh) = build_bvh(&vertices, &self.triangles);
        Self {
            vertices,
            triangles: self.triangles.clone(),
            bbox,
            bvh,
        }
    }

    /// Conservative AABB test against a query box.
    #[inline]
    pub fn side_over(&self, b: &Aabb, tol: f64) -> Side {
        if b.is_empty() || self.bbox.is_empty() {
            return Side::Pos;
        }
        let padded = Aabb {
            lo: [
                self.bbox.lo[0] - tol,
                self.bbox.lo[1] - tol,
                self.bbox.lo[2] - tol,
            ],
            hi: [
                self.bbox.hi[0] + tol,
                self.bbox.hi[1] + tol,
                self.bbox.hi[2] + tol,
            ],
        };
        if b.intersect(&padded).is_empty() {
            Side::Pos
        } else {
            Side::On
        }
    }

    /// Outward surface normal near `p` (taken from the closest triangle in `self.bvh`).
    pub fn normal(&self, p: Vec3) -> Vec3 {
        if self.bvh.nodes.is_empty() {
            return [0.0, 0.0, 1.0];
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_n = [0.0, 0.0, 1.0];
        self.visit_bvh_nearest(0, p, &mut best_d2, &mut best_n);
        let l = norm(best_n);
        if l > 0.0 {
            scale(best_n, 1.0 / l)
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    fn visit_bvh_nearest(&self, node_idx: usize, p: Vec3, best_d2: &mut f64, best_n: &mut Vec3) {
        let node = self.bvh.nodes[node_idx];
        if aabb_dist_sq(&node.bbox, p) >= *best_d2 {
            return;
        }
        if node.count > 0 {
            let s = node.start as usize;
            for k in s..s + node.count as usize {
                if aabb_dist_sq(&self.bvh.boxes[k], p) >= *best_d2 {
                    continue;
                }
                let tri = self.triangles[self.bvh.items[k] as usize];
                let v0 = self.vertices[tri[0] as usize];
                let v1 = self.vertices[tri[1] as usize];
                let v2 = self.vertices[tri[2] as usize];
                let d2 = point_tri_dist_sq(p, v0, v1, v2);
                if d2 < *best_d2 {
                    *best_d2 = d2;
                    *best_n = cross(sub(v1, v0), sub(v2, v0));
                }
            }
            return;
        }
        let left = node.start as usize;
        let right = left + 1;
        let dl = aabb_dist_sq(&self.bvh.nodes[left].bbox, p);
        let dr = aabb_dist_sq(&self.bvh.nodes[right].bbox, p);
        if dl <= dr {
            self.visit_bvh_nearest(left, p, best_d2, best_n);
            self.visit_bvh_nearest(right, p, best_d2, best_n);
        } else {
            self.visit_bvh_nearest(right, p, best_d2, best_n);
            self.visit_bvh_nearest(left, p, best_d2, best_n);
        }
    }

    /// Watertight ray crossings `t in [lo, hi]` along `o + t * d` (unit `d`).
    pub fn crossings(&self, o: Vec3, d: Vec3, lo: f64, hi: f64, out: &mut Vec<f64>) {
        if self.bvh.nodes.is_empty() {
            return;
        }
        let base_len = out.len();
        self.bvh.query_ray(o, d, lo, hi, |item, _, _| {
            let tri = self.triangles[item as usize];
            let v0 = self.vertices[tri[0] as usize];
            let v1 = self.vertices[tri[1] as usize];
            let v2 = self.vertices[tri[2] as usize];
            if let Some((t, _edge)) = intersect_triangle_watertight(o, d, v0, v1, v2, lo, hi) {
                out.push(t);
            }
        });
        if out.len() > base_len + 1 {
            out[base_len..].sort_by(f64::total_cmp);
            // Deduplicate identical shared-edge hits within floating-point rounding.
            let mut write = base_len + 1;
            for read in (base_len + 1)..out.len() {
                let prev = out[write - 1];
                let cur = out[read];
                if (cur - prev).abs() > 1e-13 * (1.0 + prev.abs()) {
                    out[write] = cur;
                    write += 1;
                }
            }
            out.truncate(write);
        }
    }

    /// Point classification relative to this solid (`Side::Neg` inside, `Side::Pos` outside, `Side::On` within `tol`).
    pub fn side(&self, p: Vec3, tol: f64) -> Side {
        let padded = Aabb {
            lo: [
                self.bbox.lo[0] - tol,
                self.bbox.lo[1] - tol,
                self.bbox.lo[2] - tol,
            ],
            hi: [
                self.bbox.hi[0] + tol,
                self.bbox.hi[1] + tol,
                self.bbox.hi[2] + tol,
            ],
        };
        if !padded.contains(p) {
            return Side::Pos;
        }

        // Check surface proximity within `tol`.
        if self.point_near_surface(p, tol) {
            return Side::On;
        }

        // Cast deterministic irrational rays to guarantee edge-hit-free watertight parity.
        let dirs = [
            normalize([0.931572103, 0.271828182, 0.241421356]),
            normalize([-0.371390676, 0.852802865, 0.366900182]),
            normalize([0.294883912, -0.517992104, 0.803121423]),
        ];
        for dir in dirs {
            if let Some(inside) = self.ray_parity_clean(p, dir) {
                return if inside { Side::Neg } else { Side::Pos };
            }
        }

        // Exact solid-angle winding number fallback if all 3 rays grazed an edge.
        let w = self.winding_number(p);
        if w > 0.5 {
            Side::Neg
        } else {
            Side::Pos
        }
    }

    fn point_near_surface(&self, p: Vec3, tol: f64) -> bool {
        if self.bvh.nodes.is_empty() {
            return false;
        }
        let qbox = Aabb {
            lo: [p[0] - tol, p[1] - tol, p[2] - tol],
            hi: [p[0] + tol, p[1] + tol, p[2] + tol],
        };
        let tol2 = tol * tol;
        let mut stack = [0u32; QUERY_STACK];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let node = &self.bvh.nodes[stack[sp] as usize];
            if node.bbox.intersect(&qbox).is_empty() {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for k in s..s + node.count as usize {
                    if self.bvh.boxes[k].intersect(&qbox).is_empty() {
                        continue;
                    }
                    let tri = self.triangles[self.bvh.items[k] as usize];
                    let d2 = point_tri_dist_sq(
                        p,
                        self.vertices[tri[0] as usize],
                        self.vertices[tri[1] as usize],
                        self.vertices[tri[2] as usize],
                    );
                    if d2 <= tol2 {
                        return true;
                    }
                }
            } else {
                stack[sp] = node.start;
                stack[sp + 1] = node.start + 1;
                sp += 2;
            }
        }
        false
    }

    fn ray_parity_clean(&self, o: Vec3, d: Vec3) -> Option<bool> {
        let mut count = 0usize;
        let mut tainted = false;
        self.bvh.query_ray(o, d, 0.0, f64::INFINITY, |item, _, _| {
            if tainted {
                return;
            }
            let tri = self.triangles[item as usize];
            if let Some((_t, on_edge)) = intersect_triangle_watertight(
                o,
                d,
                self.vertices[tri[0] as usize],
                self.vertices[tri[1] as usize],
                self.vertices[tri[2] as usize],
                0.0,
                f64::INFINITY,
            ) {
                if on_edge {
                    tainted = true;
                } else {
                    count += 1;
                }
            }
        });
        if tainted {
            None
        } else {
            Some(count % 2 == 1)
        }
    }

    /// Van Oosterom–Strackee exact normalized winding number over all triangles.
    fn winding_number(&self, p: Vec3) -> f64 {
        let mut sum = 0.0f64;
        for tri in &self.triangles {
            let a = sub(self.vertices[tri[0] as usize], p);
            let b = sub(self.vertices[tri[1] as usize], p);
            let c = sub(self.vertices[tri[2] as usize], p);
            let la = norm(a);
            let lb = norm(b);
            let lc = norm(c);
            let det = dot(a, cross(b, c));
            let denom = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
            sum += 2.0 * det.atan2(denom);
        }
        sum / (4.0 * std::f64::consts::PI)
    }
}

fn build_bvh(vertices: &[Vec3], triangles: &[[u32; 3]]) -> (Aabb, Bvh) {
    let mut bbox = Aabb::EMPTY;
    let prims: Vec<(u32, Aabb)> = triangles
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let v0 = vertices[t[0] as usize];
            let v1 = vertices[t[1] as usize];
            let v2 = vertices[t[2] as usize];
            let tb = Aabb {
                lo: [0, 1, 2].map(|a| v0[a].min(v1[a]).min(v2[a])),
                hi: [0, 1, 2].map(|a| v0[a].max(v1[a]).max(v2[a])),
            };
            bbox = bbox.union(&tb);
            (i as u32, tb)
        })
        .collect();
    let bvh = Bvh::build(&prims);
    (bbox, bvh)
}

fn weld_vertices(
    vertices: &[Vec3],
    triangles: &[[u32; 3]],
    tol: f64,
) -> Result<(Vec<Vec3>, Vec<[u32; 3]>), String> {
    let cell = tol.max(1e-12);
    let tol2 = tol * tol;
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::new();
    let mut out_verts: Vec<Vec3> = Vec::with_capacity(vertices.len());
    let mut remap = vec![u32::MAX; vertices.len()];

    for (vi, &v) in vertices.iter().enumerate() {
        let gx = (v[0] / cell).floor() as i64;
        let gy = (v[1] / cell).floor() as i64;
        let gz = (v[2] / cell).floor() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &cand in bucket {
                            let d = sub(out_verts[cand as usize], v);
                            if dot(d, d) <= tol2 {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let id = match found {
            Some(id) => id,
            None => {
                let id = out_verts.len() as u32;
                out_verts.push(v);
                grid.entry((gx, gy, gz)).or_default().push(id);
                id
            }
        };
        remap[vi] = id;
    }

    let mut mapped_tris = Vec::with_capacity(triangles.len());
    for t in triangles {
        for &vi in t {
            if vi as usize >= remap.len() {
                return Err(format!(
                    "triangle vertex index {vi} out of bounds (vertices: {})",
                    remap.len()
                ));
            }
        }
        mapped_tris.push([
            remap[t[0] as usize],
            remap[t[1] as usize],
            remap[t[2] as usize],
        ]);
    }
    Ok((out_verts, mapped_tris))
}

/// Watertight Woop–Benthin–Wald 2013 ray-triangle intersection in double precision.
/// Returns `Some((t, on_edge))` when the ray `o + t * d` hits `(v0, v1, v2)` within `[lo, hi]`.
#[inline]
pub(crate) fn intersect_triangle_watertight(
    o: Vec3,
    d: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    lo: f64,
    hi: f64,
) -> Option<(f64, bool)> {
    let kz = if d[0].abs() >= d[1].abs() && d[0].abs() >= d[2].abs() {
        0
    } else if d[1].abs() >= d[2].abs() {
        1
    } else {
        2
    };
    let kx = (kz + 1) % 3;
    let ky = (kx + 1) % 3;
    let sz = 1.0 / d[kz];
    let sx = d[kx] * sz;
    let sy = d[ky] * sz;

    let a = sub(v0, o);
    let b = sub(v1, o);
    let c = sub(v2, o);

    let ax = a[kx] - sx * a[kz];
    let ay = a[ky] - sy * a[kz];
    let bx = b[kx] - sx * b[kz];
    let by = b[ky] - sy * b[kz];
    let cx = c[kx] - sx * c[kz];
    let cy = c[ky] - sy * c[kz];

    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;

    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 {
        return None;
    }

    let az = sz * a[kz];
    let bz = sz * b[kz];
    let cz = sz * c[kz];
    let t_num = u * az + v * bz + w * cz;
    if (det > 0.0 && (t_num < lo * det || t_num > hi * det))
        || (det < 0.0 && (t_num > lo * det || t_num < hi * det))
    {
        return None;
    }

    let t = t_num / det;
    let on_edge = u == 0.0 || v == 0.0 || w == 0.0;
    Some((t, on_edge))
}

#[inline]
fn aabb_dist_sq(b: &Aabb, p: Vec3) -> f64 {
    let dx = (b.lo[0] - p[0]).max(0.0).max(p[0] - b.hi[0]);
    let dy = (b.lo[1] - p[1]).max(0.0).max(p[1] - b.hi[1]);
    let dz = (b.lo[2] - p[2]).max(0.0).max(p[2] - b.hi[2]);
    dx * dx + dy * dy + dz * dz
}

/// Exact squared Euclidean distance from point `p` to triangle `(a, b, c)`.
#[inline]
fn point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return dot(ap, ap);
    }

    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return dot(bp, bp);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        let d = sub(p, q);
        return dot(d, d);
    }

    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return dot(cp, cp);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        let d = sub(p, q);
        return dot(d, d);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub(c, b);
        let q = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        let d = sub(p, q);
        return dot(d, d);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let d = sub(p, q);
    dot(d, d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{BuilderCell, BuilderMaterial, BuilderSurface, CsExpr, ModelBuilder};
    use crate::{Depth, Line, Model, Options, Scope, Status, VolumeGrid};

    pub(crate) fn unit_box_mesh(lo: Vec3, hi: Vec3) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let verts = vec![
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ];
        // Outward-facing CCW triangles for each face
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2], // z = lo
            [4, 5, 6],
            [4, 6, 7], // z = hi
            [0, 1, 5],
            [0, 5, 4], // y = lo
            [2, 3, 7],
            [2, 7, 6], // y = hi
            [1, 2, 6],
            [1, 6, 5], // x = hi
            [3, 0, 4],
            [3, 4, 7], // x = lo
        ];
        (verts, tris)
    }

    pub(crate) fn icosphere_mesh(
        center: Vec3,
        radius: f64,
        subdivs: usize,
    ) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
        let mut verts = vec![
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ];
        for v in &mut verts {
            *v = normalize(*v);
        }
        let mut tris = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivs {
            let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            let mut midpoint = |a: u32, b: u32, vs: &mut Vec<Vec3>| -> u32 {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let m = normalize([
                    0.5 * (vs[a as usize][0] + vs[b as usize][0]),
                    0.5 * (vs[a as usize][1] + vs[b as usize][1]),
                    0.5 * (vs[a as usize][2] + vs[b as usize][2]),
                ]);
                let idx = vs.len() as u32;
                vs.push(m);
                mid_cache.insert(key, idx);
                idx
            };
            for &[a, b, c] in &tris {
                let ab = midpoint(a, b, &mut verts);
                let bc = midpoint(b, c, &mut verts);
                let ca = midpoint(c, a, &mut verts);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }
        for v in &mut verts {
            *v = [
                center[0] + v[0] * radius,
                center[1] + v[1] * radius,
                center[2] + v[2] * radius,
            ];
        }
        (verts, tris)
    }

    #[test]
    fn watertight_mesh_50k_rays_and_analytical_volume() {
        let (verts, tris) = icosphere_mesh([0.0, 0.0, 0.0], 2.0, 2);
        let (mesh, rep) = MeshSolid::from_triangles(&verts, &tris).unwrap();
        assert!(rep.is_watertight);
        assert_eq!(rep.boundary_edges, 0);
        assert_eq!(rep.non_manifold_edges, 0);

        let mut b = ModelBuilder::new();
        b.add_material(BuilderMaterial::new(1, vec![("26056.80c".into(), 1.0)]));
        b.add_surface(BuilderSurface::mesh(1, mesh));
        b.add_surface(BuilderSurface::sphere(99, [0.0, 0.0, 0.0], 4.0));
        b.add_cell(BuilderCell::new(1, CsExpr::neg(1)).with_material(1, 7.8));
        b.add_cell(BuilderCell::new(
            2,
            CsExpr::And(vec![CsExpr::pos(1), CsExpr::neg(99)]),
        ));
        b.add_cell(BuilderCell::new(99, CsExpr::pos(99)).with_imp_zero(true));
        let model = b.build(&Options::default()).unwrap();

        // Trace 50,000 rays across the mesh sphere and verify 0 Gap / Overlap defects
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_f = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / ((1u64 << 53) as f64)
        };
        let mut lines = Vec::with_capacity(50_000);
        for _ in 0..50_000 {
            let o = [-3.0 + 6.0 * next_f(), -3.0 + 6.0 * next_f(), -3.5];
            let target = [-3.0 + 6.0 * next_f(), -3.0 + 6.0 * next_f(), 3.5];
            lines.push(Line::between(o, target));
        }
        let tr = model.trace(&lines, Depth::All).unwrap();
        assert!(
            tr.labels
                .iter()
                .all(|l| l.status != Status::Gap && !l.status.is_problem()),
            "found defect labels across 50k rays: {:?}",
            tr.labels
        );

        let vols = model
            .volumes(
                &VolumeGrid::seeded(model.extent(Scope::Problem, 64), 0.25, 1),
                None,
            )
            .unwrap();
        let by_cell = vols.grouped(&model, crate::GroupBy::Cell);
        let g1 = by_cell.iter().find(|g| g.number == Some(1)).unwrap();
        let expected_vol = rep.signed_volume;
        assert!(
            (g1.volume.estimate - expected_vol).abs() <= 4.0 * g1.volume.sigma.max(0.05),
            "est={} vs exact={}, sigma={}",
            g1.volume.estimate,
            expected_vol,
            g1.volume.sigma
        );
    }

    #[test]
    fn csg_plus_cad_hybrid_and_saved_cache_roundtrip() {
        let (verts, tris) = unit_box_mesh([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]);
        let (mesh, rep) = MeshSolid::from_triangles_welded(&verts, &tris, 1e-6).unwrap();
        assert!(rep.is_watertight);
        assert!((rep.signed_volume - 64.0).abs() < 1e-9);

        let mut b = ModelBuilder::new();
        b.add_material(BuilderMaterial::new(1, vec![("1001.80c".into(), 2.0)]));
        b.add_surface(BuilderSurface::mesh(1, mesh));
        b.add_surface(BuilderSurface::plane(2, [0.0, 0.0, 1.0], 0.0));
        b.add_surface(BuilderSurface::sphere(99, [0.0, 0.0, 0.0], 6.0));
        // Upper half of CAD box only (`-1 2`)
        b.add_cell(
            BuilderCell::new(1, CsExpr::And(vec![CsExpr::neg(1), CsExpr::pos(2)]))
                .with_material(1, 1.0),
        );
        b.add_cell(BuilderCell::new(
            2,
            CsExpr::And(vec![
                CsExpr::Not(Box::new(CsExpr::And(vec![CsExpr::neg(1), CsExpr::pos(2)]))),
                CsExpr::neg(99),
            ]),
        ));
        b.add_cell(BuilderCell::new(99, CsExpr::pos(99)).with_imp_zero(true));
        let model = b.build(&Options::default()).unwrap();

        let pts = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [5.0, 0.0, 0.0]];
        let cl = model.classify(&pts, Depth::All);
        assert_eq!(model.describe(&cl.labels[cl.ids[0] as usize]), "inside 1");
        assert_eq!(model.describe(&cl.labels[cl.ids[1] as usize]), "inside 2");
        assert_eq!(model.describe(&cl.labels[cl.ids[2] as usize]), "inside 2");

        // Save / reload cache round-trip
        let mut buf = Vec::new();
        model.save(&mut buf).unwrap();
        let restored = Model::from_bytes(&buf).unwrap();
        let cl2 = restored.classify(&pts, Depth::All);
        assert_eq!(cl.ids, cl2.ids);
    }
}
