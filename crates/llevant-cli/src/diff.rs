//! `diff`: quantitative and visual geometry comparison between two models.

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::ValueEnum;
use llevant::{Axis, Depth, Slice};
use llevant_render::colours::Outlines;
use llevant_render::diff::diff_slice_rgb;
use llevant_render::png::write_png;
use llevant_scene::diff::{diff_models, DiffBy, DiffOptions, DiffReport};
use llevant_scene::materials::Looks;
use serde_json::json;

use crate::args::{Format, Open};
use crate::common::{err, load, numbers};
use crate::slice::parse_plane;

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum DiffGranularity {
    Material,
    Cell,
    Label,
}

impl From<DiffGranularity> for DiffBy {
    fn from(g: DiffGranularity) -> Self {
        match g {
            DiffGranularity::Material => DiffBy::Material,
            DiffGranularity::Cell => DiffBy::Cell,
            DiffGranularity::Label => DiffBy::Label,
        }
    }
}

#[derive(clap::Args)]
pub(crate) struct DiffArgs {
    /// First (reference) model file or directory.
    model_a: PathBuf,
    /// Second (candidate) model file or directory.
    model_b: PathBuf,
    /// Granularity: material (default), cell ID, or full universe label.
    #[arg(long, value_enum, default_value = "material")]
    by: DiffGranularity,
    /// Bounding box to sample, x0,y0,z0,x1,y1,z1 (default: union of both problem extents).
    #[arg(long, allow_hyphen_values = true)]
    region: Option<String>,
    /// Number of deterministic stratified 3D sample points.
    #[arg(long, default_value_t = 50_000)]
    samples: usize,
    /// Seed for deterministic sampling and optional volume grids.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Optional VolumeGrid line spacing (cm) to compute per-group volume/mass deltas and defect counts.
    #[arg(long)]
    h: Option<f64>,
    /// Number of random line-lattice probes when `--h` is supplied.
    #[arg(long, default_value_t = llevant::DEFAULT_PROBES)]
    probes: usize,
    /// Optional slice plane (`x=…`, `y=…` or `z=…`) to render with `--output`.
    #[arg(long, allow_hyphen_values = true)]
    plane: Option<String>,
    /// Output PNG path for `--plane`.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Write XY/XZ/YZ diff slice PNGs plus `report.json` and `report.md` into this directory.
    #[arg(long)]
    plots: Option<PathBuf>,
    /// Width in pixels for rendered diff slice images.
    #[arg(long, default_value_t = 800)]
    px: usize,
    /// Allowable mismatch percentage (`100 - agreement_pct <= tolerance_pct`) for exit code 0.
    #[arg(long, default_value_t = 0.0)]
    tolerance_pct: f64,
    /// Output format: text (default) or JSON.
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: Format,
}

impl DiffArgs {
    pub(crate) fn run(self, open: &Open) -> Result<u8, String> {
        let DiffArgs {
            model_a,
            model_b,
            by,
            region,
            samples,
            seed,
            h,
            probes,
            plane,
            output,
            plots,
            px,
            tolerance_pct,
            format,
        } = self;

        if plane.is_some() != output.is_some() {
            return Err("--plane and --output must be given together".into());
        }

        let reg = match region {
            Some(ref s) => {
                let v = numbers(s, 6, "region")?;
                let b = llevant::Aabb {
                    lo: [v[0], v[1], v[2]],
                    hi: [v[3], v[4], v[5]],
                };
                if (0..3).any(|i| !(b.lo[i] < b.hi[i])) {
                    return Err(format!("region: empty box `{s}`"));
                }
                Some(b)
            }
            None => None,
        };

        let ma = load(&model_a, open)?;
        let mb = load(&model_b, open)?;
        let diff_by: DiffBy = by.into();

        let opts = DiffOptions {
            region: reg,
            by: diff_by,
            samples,
            seed,
            density_rel_tol: 1e-4,
            h,
            probes,
        };
        let rep = diff_models(&ma, &mb, &opts).map_err(err)?;

        let mut slice_files: Vec<String> = Vec::new();
        if let (Some(plane_str), Some(out_png)) = (plane.as_deref(), output.as_ref()) {
            let (axis, at) = parse_plane(plane_str)?;
            let slice = Slice::axis(axis, at, &rep.region, px.max(1));
            let tra = ma.slice(&slice, Depth::All).map_err(err)?;
            let trb = mb.slice(&slice, Depth::All).map_err(err)?;
            let ida = slice.pixels(&tra);
            let idb = slice.pixels(&trb);
            let looks_b = Looks::new(&mb, &[]).map_err(err)?;
            let (rgb, sstats) = diff_slice_rgb(
                &ma,
                &mb,
                &slice,
                &tra,
                &ida,
                &trb,
                &idb,
                &looks_b,
                diff_by,
                1e-4,
                Some(Outlines::Cell),
            );
            if let Some(parent) = out_png.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            write_png(out_png, slice.nx, slice.ny, &rgb)?;
            open.log(
                "slice",
                &format!(
                    "wrote {} ({}×{}, {:.2}% slice agreement, {} differing px)",
                    out_png.display(),
                    sstats.width,
                    sstats.height,
                    sstats.agreement_pct,
                    sstats.differing_pixels,
                ),
            );
            slice_files.push(out_png.display().to_string());
        }

        let summary = report_to_json(&model_a, &model_b, &rep);

        if let Some(dir) = plots.as_ref() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let center = rep.diff_bbox.unwrap_or(rep.region).center();
            let looks_b = Looks::new(&mb, &[]).map_err(err)?;
            for (fname, axis, at) in [
                ("diff_xy.png", Axis::Z, center[2]),
                ("diff_xz.png", Axis::Y, center[1]),
                ("diff_yz.png", Axis::X, center[0]),
            ] {
                let slice = Slice::axis(axis, at, &rep.region, px.max(1));
                let tra = ma.slice(&slice, Depth::All).map_err(err)?;
                let trb = mb.slice(&slice, Depth::All).map_err(err)?;
                let ida = slice.pixels(&tra);
                let idb = slice.pixels(&trb);
                let (rgb, _) = diff_slice_rgb(
                    &ma,
                    &mb,
                    &slice,
                    &tra,
                    &ida,
                    &trb,
                    &idb,
                    &looks_b,
                    diff_by,
                    1e-4,
                    Some(Outlines::Cell),
                );
                let p = dir.join(fname);
                write_png(&p, slice.nx, slice.ny, &rgb)?;
                slice_files.push(fname.to_string());
            }

            let rep_json_path = dir.join("report.json");
            let json_pretty = serde_json::to_string_pretty(&summary)
                .map_err(|e| format!("serializing diff report: {e}"))?;
            std::fs::write(&rep_json_path, json_pretty)
                .map_err(|e| format!("{}: {e}", rep_json_path.display()))?;

            let rep_md_path = dir.join("report.md");
            let md = render_markdown_report(&model_a, &model_b, &rep);
            std::fs::write(&rep_md_path, md)
                .map_err(|e| format!("{}: {e}", rep_md_path.display()))?;

            open.log(
                "plots",
                &format!(
                    "wrote diff report bundle (diff_xy/xz/yz.png, report.json, report.md) to {}",
                    dir.display()
                ),
            );
        }

        match format {
            Format::Json => {
                let mut out = summary;
                if !slice_files.is_empty() {
                    out["plots"] = json!(slice_files);
                }
                println!("{out}");
            }
            Format::Text | Format::Csv => {
                print_text_report(&model_a, &model_b, &rep);
            }
        }

        let mismatch_pct = 100.0 - rep.agreement_pct;
        let new_defects = h.is_some()
            && (rep.defects_b.gap_count > rep.defects_a.gap_count
                || rep.defects_b.overlap_count > rep.defects_a.overlap_count);
        let ok = mismatch_pct <= tolerance_pct + 1e-12 && !new_defects;
        Ok(if ok { 0 } else { 1 })
    }
}

fn report_to_json(
    model_a: &std::path::Path,
    model_b: &std::path::Path,
    rep: &DiffReport,
) -> serde_json::Value {
    json!({
        "model_a": model_a.display().to_string(),
        "model_b": model_b.display().to_string(),
        "by": match rep.by {
            DiffBy::Material => "material",
            DiffBy::Cell => "cell",
            DiffBy::Label => "label",
        },
        "region": {
            "lo": rep.region.lo,
            "hi": rep.region.hi,
        },
        "total_samples": rep.total_samples,
        "skipped_on_surface": rep.skipped_on_surface,
        "matching": rep.matching,
        "differing": rep.differing,
        "agreement_pct": rep.agreement_pct,
        "diff_bbox": rep.diff_bbox.map(|b| json!({ "lo": b.lo, "hi": b.hi })),
        "transitions": rep.transitions.iter().take(20).map(|t| json!({
            "state_a": t.state_a,
            "state_b": t.state_b,
            "count": t.count,
            "fraction": t.fraction,
            "est_volume_cm3": t.est_volume_cm3,
            "sample_point": t.sample_point,
        })).collect::<Vec<_>>(),
        "volume_deltas": rep.volume_deltas.iter().map(|d| json!({
            "id": d.id,
            "name": d.name,
            "vol_a": d.vol_a,
            "vol_b": d.vol_b,
            "delta_vol": d.delta_vol,
            "sigma": d.sigma,
            "mass_a_g": d.mass_a_g,
            "mass_b_g": d.mass_b_g,
            "delta_mass_g": d.delta_mass_g,
        })).collect::<Vec<_>>(),
        "defects_a": {
            "gaps": rep.defects_a.gap_count,
            "gap_volume": rep.defects_a.gap_volume,
            "overlaps": rep.defects_a.overlap_count,
            "overlap_volume": rep.defects_a.overlap_volume,
        },
        "defects_b": {
            "gaps": rep.defects_b.gap_count,
            "gap_volume": rep.defects_b.gap_volume,
            "overlaps": rep.defects_b.overlap_count,
            "overlap_volume": rep.defects_b.overlap_volume,
        },
    })
}

fn render_markdown_report(
    model_a: &std::path::Path,
    model_b: &std::path::Path,
    rep: &DiffReport,
) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Geometry Diff Report\n");
    let _ = writeln!(md, "- **Model A**: `{}`", model_a.display());
    let _ = writeln!(md, "- **Model B**: `{}`", model_b.display());
    let _ = writeln!(
        md,
        "- **Agreement**: **{:.3}%** ({} matching, {} differing, {} skipped on-surface)",
        rep.agreement_pct, rep.matching, rep.differing, rep.skipped_on_surface
    );
    if let Some(bb) = rep.diff_bbox {
        let _ = writeln!(
            md,
            "- **Diff Bounding Box**: `[{:.3}, {:.3}, {:.3}] .. [{:.3}, {:.3}, {:.3}]`",
            bb.lo[0], bb.lo[1], bb.lo[2], bb.hi[0], bb.hi[1], bb.hi[2]
        );
    }
    if !rep.transitions.is_empty() {
        let _ = writeln!(md, "\n## Top State Transitions\n");
        let _ = writeln!(
            md,
            "| Model A | Model B | Samples | Est. Vol (cm³) | Sample Point |"
        );
        let _ = writeln!(md, "|---|---|---:|---:|---|");
        for t in rep.transitions.iter().take(15) {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {:.3} | `[{:.3}, {:.3}, {:.3}]` |",
                t.state_a,
                t.state_b,
                t.count,
                t.est_volume_cm3,
                t.sample_point[0],
                t.sample_point[1],
                t.sample_point[2]
            );
        }
    }
    if !rep.volume_deltas.is_empty() {
        let _ = writeln!(md, "\n## Top Volume Deltas\n");
        let _ = writeln!(
            md,
            "| Group | Vol A (cm³) | Vol B (cm³) | Delta (cm³) | Sigma |"
        );
        let _ = writeln!(md, "|---|---:|---:|---:|---:|");
        for d in rep.volume_deltas.iter().take(20) {
            let _ = writeln!(
                md,
                "| {} | {:.3} | {:.3} | {:+.3} | {:.3} |",
                d.name, d.vol_a, d.vol_b, d.delta_vol, d.sigma
            );
        }
    }
    let _ = writeln!(md, "\n## Slice Previews\n");
    let _ = writeln!(md, "![XY Diff](diff_xy.png)");
    let _ = writeln!(md, "![XZ Diff](diff_xz.png)");
    let _ = writeln!(md, "![YZ Diff](diff_yz.png)");
    md
}

fn print_text_report(model_a: &std::path::Path, model_b: &std::path::Path, rep: &DiffReport) {
    println!("Diff: {} vs {}", model_a.display(), model_b.display());
    println!(
        "Agreement: {:.3}% ({} matching, {} differing, {} on-surface skipped)",
        rep.agreement_pct, rep.matching, rep.differing, rep.skipped_on_surface
    );
    if let Some(bb) = rep.diff_bbox {
        println!(
            "Diff bbox: [{:.2}, {:.2}, {:.2}] .. [{:.2}, {:.2}, {:.2}]",
            bb.lo[0], bb.lo[1], bb.lo[2], bb.hi[0], bb.hi[1], bb.hi[2]
        );
    }
    if !rep.transitions.is_empty() {
        println!("\nTop transitions:");
        for t in rep.transitions.iter().take(10) {
            println!(
                "  {} -> {}: {} samples (~{:.3} cm³) e.g. [{:.2}, {:.2}, {:.2}]",
                t.state_a,
                t.state_b,
                t.count,
                t.est_volume_cm3,
                t.sample_point[0],
                t.sample_point[1],
                t.sample_point[2]
            );
        }
    }
    if !rep.volume_deltas.is_empty() {
        println!("\nVolume deltas:");
        for d in rep.volume_deltas.iter().take(15) {
            if let Some(dm) = d.delta_mass_g {
                println!(
                    "  {:>8}: {:>10.3} -> {:>10.3} cm³ (delta {:>+10.3}, ±{:.3}), mass delta {:>+.3} g",
                    d.name, d.vol_a, d.vol_b, d.delta_vol, d.sigma, dm
                );
            } else {
                println!(
                    "  {:>8}: {:>10.3} -> {:>10.3} cm³ (delta {:>+10.3}, ±{:.3})",
                    d.name, d.vol_a, d.vol_b, d.delta_vol, d.sigma
                );
            }
        }
    }
}
