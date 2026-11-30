//! Lockstep quantitative geometry and inventory comparison between two models.
//!
//! Compares any two [`llevant::Model`] instances (regardless of originating
//! format: MCNP, OpenMC XML, TRIPOLI-4, DRAGON5, or [`llevant::ModelBuilder`])
//! at identical 3D sample coordinates and, optionally, along identical
//! [`llevant::VolumeGrid`] line lattices.

use std::cmp::Ordering;
use std::collections::HashMap;

use llevant::{Aabb, Depth, GroupBy, Label, Model, Scope, Status, Vec3, VolumeGrid};

use crate::materials::{cell_mass, group_masses, Looks};

/// Comparison granularity when comparing two [`Label`] values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiffBy {
    /// Compare material presence, ID (within same-code comparisons) or
    /// status/density equivalence, treating all `imp_zero` cells as outside.
    #[default]
    Material,
    /// Compare deepest MCNP cell ID and inside/defect status.
    Cell,
    /// Compare full [`Model::describe`] hierarchy path.
    Label,
}

/// Configuration for [`diff_models`].
#[derive(Clone, Debug)]
pub struct DiffOptions {
    /// Bounding box to sample (default: union of both models' `Problem` extents).
    pub region: Option<Aabb>,
    /// What constitutes a match between two point classifications.
    pub by: DiffBy,
    /// Number of deterministic stratified 3D sample points to classify.
    pub samples: usize,
    /// Seed for deterministic sampling and optional volume grids.
    pub seed: u64,
    /// Relative tolerance on material density (`g/cm3` or `atom/b-cm` magnitude).
    pub density_rel_tol: f64,
    /// Optional line spacing (cm) for `VolumeGrid` volume, mass, and defect deltas.
    pub h: Option<f64>,
    /// Number of random probes when `h` is `Some(_)`.
    pub probes: usize,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            region: None,
            by: DiffBy::Material,
            samples: 50_000,
            seed: 1,
            density_rel_tol: 1e-4,
            h: None,
            probes: llevant::DEFAULT_PROBES,
        }
    }
}

/// Summary of geometric defects observed along a [`VolumeGrid`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DefectSummary {
    pub gap_count: usize,
    pub gap_volume: f64,
    pub overlap_count: usize,
    pub overlap_volume: f64,
}

/// A mismatch transition `(state_a -> state_b)` aggregated over sample points.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Transition {
    pub state_a: String,
    pub state_b: String,
    pub count: usize,
    pub fraction: f64,
    pub est_volume_cm3: f64,
    pub sample_point: Vec3,
}

/// Volume (and optional mass) delta for a cell/material/label group when `h` is given.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GroupDelta {
    pub id: Option<i64>,
    pub name: String,
    pub vol_a: f64,
    pub vol_b: f64,
    pub delta_vol: f64,
    pub sigma: f64,
    pub mass_a_g: Option<f64>,
    pub mass_b_g: Option<f64>,
    pub delta_mass_g: Option<f64>,
}

/// Result of comparing two models with [`diff_models`].
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiffReport {
    pub region: Aabb,
    pub by: DiffBy,
    pub total_samples: usize,
    pub skipped_on_surface: usize,
    pub matching: usize,
    pub differing: usize,
    pub agreement_pct: f64,
    pub diff_bbox: Option<Aabb>,
    pub transitions: Vec<Transition>,
    pub volume_deltas: Vec<GroupDelta>,
    pub defects_a: DefectSummary,
    pub defects_b: DefectSummary,
}

#[derive(Clone, Debug, PartialEq)]
enum CanonicalState {
    Outside,
    Void,
    SolidMaterial { material: i64, density: f64 },
    Cell { id: i64 },
    Label { text: String },
    Defect(Status),
}

fn canonical_state(model: &Model, label: &Label, by: DiffBy) -> CanonicalState {
    match label.status {
        Status::Inside => {
            let Some(step) = label.path.last() else {
                return CanonicalState::Void;
            };
            let cell = model.cell(step.cell);
            if cell.imp_zero {
                return CanonicalState::Outside;
            }
            match by {
                DiffBy::Material => {
                    if cell.material == 0 {
                        CanonicalState::Void
                    } else {
                        CanonicalState::SolidMaterial {
                            material: cell.material,
                            density: cell.density,
                        }
                    }
                }
                DiffBy::Cell => CanonicalState::Cell { id: cell.id },
                DiffBy::Label => CanonicalState::Label {
                    text: model.describe(label),
                },
            }
        }
        other => CanonicalState::Defect(other),
    }
}

/// Return true if two point labels from `model_a` and `model_b` match under `by`.
pub fn labels_match(
    model_a: &Model,
    la: &Label,
    model_b: &Model,
    lb: &Label,
    by: DiffBy,
    density_rel_tol: f64,
) -> bool {
    match (
        canonical_state(model_a, la, by),
        canonical_state(model_b, lb, by),
    ) {
        (CanonicalState::Outside, CanonicalState::Outside)
        | (CanonicalState::Void, CanonicalState::Void) => true,
        (
            CanonicalState::SolidMaterial {
                material: ma,
                density: da,
            },
            CanonicalState::SolidMaterial {
                material: mb,
                density: db,
            },
        ) => {
            ma == mb
                && (da - db).abs() <= density_rel_tol.max(0.0) * da.abs().max(db.abs()).max(1e-12)
        }
        (CanonicalState::Cell { id: a }, CanonicalState::Cell { id: b }) => a == b,
        (CanonicalState::Label { text: a }, CanonicalState::Label { text: b }) => a == b,
        (CanonicalState::Defect(a), CanonicalState::Defect(b)) => a == b,
        _ => false,
    }
}

/// Human-readable canonical state description for a [`Label`] under `by`.
pub fn describe_state(model: &Model, label: &Label, by: DiffBy) -> String {
    match label.status {
        Status::Inside => {
            let Some(step) = label.path.last() else {
                return "void".to_string();
            };
            let cell = model.cell(step.cell);
            if cell.imp_zero {
                return "outside (imp=0)".to_string();
            }
            match by {
                DiffBy::Material => {
                    if cell.material == 0 {
                        "void".to_string()
                    } else {
                        format!("m{} ({:.6})", cell.material, cell.density)
                    }
                }
                DiffBy::Cell => format!("cell {}", cell.id),
                DiffBy::Label => model.describe(label),
            }
        }
        Status::Gap => "gap".to_string(),
        Status::Overlap => "overlap".to_string(),
        Status::OnSurface => "on-surface".to_string(),
        Status::Unsupported => "unsupported".to_string(),
        Status::TooDeep => "too-deep".to_string(),
        _ => label.status.name().to_string(),
    }
}

/// Returns whether a label represents a live non-void solid region.
pub fn is_solid(model: &Model, label: &Label) -> bool {
    if label.status != Status::Inside {
        return false;
    }
    let Some(step) = label.path.last() else {
        return false;
    };
    let cell = model.cell(step.cell);
    !cell.imp_zero && cell.material != 0
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn unit_f64(bits: u64) -> f64 {
    (bits >> 11) as f64 / ((1u64 << 53) as f64)
}

fn stratified_samples(region: &Aabb, samples: usize, seed: u64) -> Vec<Vec3> {
    let dx = region.hi[0] - region.lo[0];
    let dy = region.hi[1] - region.lo[1];
    let dz = region.hi[2] - region.lo[2];
    let vol = (dx * dy * dz).max(1e-18);
    let target_cell = vol / (samples as f64);
    let h = target_cell.cbrt().max(1e-9);
    let nx = ((dx / h).round() as usize).max(1);
    let ny = ((dy / h).round() as usize).max(1);
    let nz = ((dz / h).round() as usize).max(1);

    let grid_total = nx.saturating_mul(ny).saturating_mul(nz);
    let mut pts = Vec::with_capacity(samples.min(grid_total).max(samples));

    if grid_total <= samples * 2 {
        let mut idx = 0usize;
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    if pts.len() >= samples {
                        break;
                    }
                    let s0 = splitmix64(seed ^ (idx as u64).wrapping_mul(0x9e37_79b9));
                    let s1 = splitmix64(s0);
                    let s2 = splitmix64(s1);
                    let u = (ix as f64 + 0.05 + 0.90 * unit_f64(s0)) / (nx as f64);
                    let v = (iy as f64 + 0.05 + 0.90 * unit_f64(s1)) / (ny as f64);
                    let w = (iz as f64 + 0.05 + 0.90 * unit_f64(s2)) / (nz as f64);
                    pts.push([
                        region.lo[0] + u * dx,
                        region.lo[1] + v * dy,
                        region.lo[2] + w * dz,
                    ]);
                    idx += 1;
                }
            }
        }
    }

    let mut cur = seed ^ 0xd1b5_4a32_d192_ed03;
    while pts.len() < samples {
        let s0 = splitmix64(cur);
        let s1 = splitmix64(s0);
        let s2 = splitmix64(s1);
        cur = s2;
        pts.push([
            region.lo[0] + unit_f64(s0) * dx,
            region.lo[1] + unit_f64(s1) * dy,
            region.lo[2] + unit_f64(s2) * dz,
        ]);
    }
    pts
}

fn defect_summary(vols: &llevant::Volumes) -> DefectSummary {
    let mut out = DefectSummary::default();
    for &i in &vols.problems() {
        let lbl = &vols.labels[i];
        let v = vols.volumes[i].estimate;
        if lbl.status == Status::Gap {
            out.gap_count += 1;
            out.gap_volume += v;
        } else if lbl.status.is_problem() {
            out.overlap_count += 1;
            out.overlap_volume += v;
        }
    }
    out
}

fn compute_group_masses(
    model: &Model,
    looks: &Looks,
    vols: &llevant::Volumes,
    by: DiffBy,
) -> (Vec<llevant::Group>, Vec<Option<(f64, f64)>>) {
    let gb = match by {
        DiffBy::Material => GroupBy::Material,
        DiffBy::Cell => GroupBy::Cell,
        DiffBy::Label => GroupBy::Label,
    };
    let groups = vols.grouped(model, gb);
    if by == DiffBy::Label {
        let masses = groups
            .iter()
            .map(|g| {
                if g.status != Status::Inside {
                    return None;
                }
                let cid = g
                    .label
                    .as_ref()
                    .and_then(|l| l.path.last())
                    .map(|s| model.cell(s.cell).id)?;
                cell_mass(model, looks, cid, g.volume.estimate, g.volume.sigma)
            })
            .collect();
        return (groups, masses);
    }
    let by_cell = (by == DiffBy::Material).then(|| vols.grouped(model, GroupBy::Cell));
    let masses = group_masses(model, looks, gb, &groups, by_cell.as_deref());
    (groups, masses)
}

/// Quantitatively compare `model_a` and `model_b` over a shared bounding box.
pub fn diff_models(
    model_a: &Model,
    model_b: &Model,
    opts: &DiffOptions,
) -> llevant::Result<DiffReport> {
    if opts.samples == 0 {
        return Err(llevant::Error::Invalid(
            "diff samples must be at least 1".into(),
        ));
    }

    let region = match opts.region {
        Some(r) => r,
        None => {
            let ea = model_a.extent(Scope::Problem, 64);
            let eb = model_b.extent(Scope::Problem, 64);
            ea.union(&eb)
        }
    };

    if !region.is_finite()
        || region.hi[0] <= region.lo[0]
        || region.hi[1] <= region.lo[1]
        || region.hi[2] <= region.lo[2]
    {
        return Err(llevant::Error::Invalid(
            "diff requires a finite non-empty sampling box (--region)".into(),
        ));
    }

    let pts = stratified_samples(&region, opts.samples, opts.seed);
    let ca = model_a.classify(&pts, Depth::All);
    let cb = model_b.classify(&pts, Depth::All);

    let mut skipped_on_surface = 0usize;
    let mut matching = 0usize;
    let mut differing = 0usize;
    let mut diff_bbox = Aabb::EMPTY;
    let mut trans_map: HashMap<(String, String), (usize, Vec3)> = HashMap::new();

    for i in 0..pts.len() {
        let la = &ca.labels[ca.ids[i] as usize];
        let lb = &cb.labels[cb.ids[i] as usize];
        if la.status == Status::OnSurface || lb.status == Status::OnSurface {
            skipped_on_surface += 1;
            continue;
        }
        if labels_match(model_a, la, model_b, lb, opts.by, opts.density_rel_tol) {
            matching += 1;
        } else {
            differing += 1;
            diff_bbox.grow_point(pts[i]);
            let key = (
                describe_state(model_a, la, opts.by),
                describe_state(model_b, lb, opts.by),
            );
            trans_map.entry(key).or_insert((0, pts[i])).0 += 1;
        }
    }

    let decided = matching + differing;
    let agreement_pct = if decided == 0 {
        100.0
    } else {
        100.0 * (matching as f64) / (decided as f64)
    };
    let box_vol = (region.hi[0] - region.lo[0])
        * (region.hi[1] - region.lo[1])
        * (region.hi[2] - region.lo[2]);

    let mut transitions: Vec<Transition> = trans_map
        .into_iter()
        .map(|((state_a, state_b), (count, sample_point))| {
            let fraction = if decided == 0 {
                0.0
            } else {
                count as f64 / decided as f64
            };
            Transition {
                state_a,
                state_b,
                count,
                fraction,
                est_volume_cm3: fraction * box_vol,
                sample_point,
            }
        })
        .collect();
    transitions.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.state_a.cmp(&b.state_a))
            .then_with(|| a.state_b.cmp(&b.state_b))
    });

    let mut volume_deltas = Vec::new();
    let mut defects_a = DefectSummary::default();
    let mut defects_b = DefectSummary::default();

    if let Some(h) = opts.h {
        let mut grid = VolumeGrid::seeded(region, h, opts.seed);
        grid.probes = opts.probes.max(2);
        let va = model_a.volumes(&grid, None)?;
        let vb = model_b.volumes(&grid, None)?;
        defects_a = defect_summary(&va);
        defects_b = defect_summary(&vb);

        let looks_a = Looks::new(model_a, &[])?;
        let looks_b = Looks::new(model_b, &[])?;
        let (ga, ma) = compute_group_masses(model_a, &looks_a, &va, opts.by);
        let (gb, mb) = compute_group_masses(model_b, &looks_b, &vb, opts.by);

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum Key {
            Num(i64),
            Name(String),
        }
        let mut merged: HashMap<Key, GroupDelta> = HashMap::new();
        for (idx, g) in ga.iter().enumerate() {
            if g.status != Status::Inside {
                continue;
            }
            let key = match g.number {
                Some(n) => Key::Num(n),
                None => Key::Name(g.name.clone()),
            };
            let m_a = ma[idx].map(|(m, _)| m);
            let entry = merged.entry(key).or_insert_with(|| GroupDelta {
                id: g.number,
                name: g.name.clone(),
                vol_a: 0.0,
                vol_b: 0.0,
                delta_vol: 0.0,
                sigma: 0.0,
                mass_a_g: None,
                mass_b_g: None,
                delta_mass_g: None,
            });
            entry.vol_a += g.volume.estimate;
            entry.sigma = (entry.sigma * entry.sigma + g.volume.sigma * g.volume.sigma).sqrt();
            if let Some(mv) = m_a {
                entry.mass_a_g = Some(entry.mass_a_g.unwrap_or(0.0) + mv);
            }
        }
        for (idx, g) in gb.iter().enumerate() {
            if g.status != Status::Inside {
                continue;
            }
            let key = match g.number {
                Some(n) => Key::Num(n),
                None => Key::Name(g.name.clone()),
            };
            let m_b = mb[idx].map(|(m, _)| m);
            let entry = merged.entry(key).or_insert_with(|| GroupDelta {
                id: g.number,
                name: g.name.clone(),
                vol_a: 0.0,
                vol_b: 0.0,
                delta_vol: 0.0,
                sigma: 0.0,
                mass_a_g: None,
                mass_b_g: None,
                delta_mass_g: None,
            });
            entry.vol_b += g.volume.estimate;
            entry.sigma = (entry.sigma * entry.sigma + g.volume.sigma * g.volume.sigma).sqrt();
            if let Some(mv) = m_b {
                entry.mass_b_g = Some(entry.mass_b_g.unwrap_or(0.0) + mv);
            }
        }

        volume_deltas = merged
            .into_values()
            .map(|mut d| {
                d.delta_vol = d.vol_b - d.vol_a;
                d.delta_mass_g = match (d.mass_a_g, d.mass_b_g) {
                    (Some(a), Some(b)) => Some(b - a),
                    (Some(a), None) => Some(-a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                d
            })
            .collect();
        volume_deltas.sort_by(|a, b| {
            b.delta_vol
                .abs()
                .partial_cmp(&a.delta_vol.abs())
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.name.cmp(&b.name))
        });
    }

    Ok(DiffReport {
        region,
        by: opts.by,
        total_samples: pts.len(),
        skipped_on_surface,
        matching,
        differing,
        agreement_pct,
        diff_bbox: (!diff_bbox.is_empty()).then_some(diff_bbox),
        transitions,
        volume_deltas,
        defects_a,
        defects_b,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use llevant::Options;

    const PIN_A: &str = "\
Pin A
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 so 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
";

    const PIN_B_SHIFTED: &str = "\
Pin B shifted core
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 s 1.2 0 0 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
";

    #[test]
    fn identical_models_give_100_percent_agreement() {
        let ma = Model::try_from_text(PIN_A, &Options::default()).unwrap();
        let mb = Model::try_from_text(PIN_A, &Options::default()).unwrap();
        let report = diff_models(
            &ma,
            &mb,
            &DiffOptions {
                samples: 5_000,
                h: Some(0.5),
                ..DiffOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.differing, 0);
        assert_eq!(report.agreement_pct, 100.0);
        assert!(report.diff_bbox.is_none());
        assert!(report.transitions.is_empty());
        assert!(report
            .volume_deltas
            .iter()
            .all(|d| d.delta_vol.abs() < 1e-6));
    }

    #[test]
    fn shifted_sphere_reports_diff_bbox_and_transitions() {
        let ma = Model::try_from_text(PIN_A, &Options::default()).unwrap();
        let mb = Model::try_from_text(PIN_B_SHIFTED, &Options::default()).unwrap();
        let report = diff_models(
            &ma,
            &mb,
            &DiffOptions {
                samples: 10_000,
                ..DiffOptions::default()
            },
        )
        .unwrap();
        assert!(report.differing > 10);
        assert!(report.agreement_pct < 100.0);
        assert!(report.diff_bbox.is_some());
        assert!(report
            .transitions
            .iter()
            .any(|t| t.state_a.contains("m1") && t.state_b.contains("m2")));
    }

    #[test]
    fn cross_code_mcnp_vs_exported_openmc_gives_full_agreement() {
        let ma = Model::try_from_text(PIN_A, &Options::default()).unwrap();
        let exported = ma.to_openmc_xml();
        let mb = Model::try_from_text(&exported.xml, &Options::default()).unwrap();
        let report = diff_models(
            &ma,
            &mb,
            &DiffOptions {
                samples: 5_000,
                ..DiffOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.differing, 0);
        assert_eq!(report.agreement_pct, 100.0);
    }
}
