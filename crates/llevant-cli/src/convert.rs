//! `convert`: translate between MCNP, OpenMC XML, TRIPOLI-4, and DRAGON5 geometry inputs.

use std::io::Write;
use std::path::PathBuf;

use llevant::Subject;
use llevant_scene::diff::{diff_models, DiffBy, DiffOptions};

use crate::args::{Open, OutFormat};
use crate::common::{err, load};

/// Output syntax for `llevant convert`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum TargetFormat {
    /// MCNP ASCII input deck.
    #[default]
    Mcnp,
    /// OpenMC `<model>` XML document.
    Openmc,
}

#[derive(clap::Args)]
pub(crate) struct ConvertArgs {
    /// Input model (OpenMC XML / directory, TRIPOLI-4, DRAGON5 GEO:, or MCNP).
    model: PathBuf,
    /// Target output format: `mcnp` (default) or `openmc`.
    #[arg(long, value_enum, default_value = "mcnp")]
    to: TargetFormat,
    /// Write the translated model here (default: stdout; with `--to openmc` and a directory path, writes `model.xml` inside it).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Re-compile the translated model with llevant (and with `--to openmc`, verify
    /// 10,000-point lockstep geometric equivalence >= 99.9%), exiting with 1 on mismatch.
    #[arg(long)]
    verify: bool,
    /// Output format: text (default) or JSON summary.
    #[arg(long, value_enum, default_value = "text")]
    pub(crate) format: OutFormat,
}

impl ConvertArgs {
    pub(crate) fn run(self, open: &Open) -> Result<u8, String> {
        let ConvertArgs {
            model,
            to,
            output,
            verify,
            format,
        } = self;

        match to {
            TargetFormat::Mcnp => run_to_mcnp(model, output, verify, format, open),
            TargetFormat::Openmc => run_to_openmc(model, output, verify, format, open),
        }
    }
}

fn write_output(
    out_opt: Option<&PathBuf>,
    default_filename: Option<&str>,
    bytes: &[u8],
    format: OutFormat,
    open: &Open,
) -> Result<Option<PathBuf>, String> {
    if let Some(out) = out_opt {
        let target_path = if let Some(fname) = default_filename {
            let s = out.to_string_lossy();
            if out.is_dir() || s.ends_with('/') || s.ends_with('\\') {
                out.join(fname)
            } else {
                out.clone()
            }
        } else {
            out.clone()
        };
        if let Some(parent) = target_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        std::fs::write(&target_path, bytes)
            .map_err(|e| format!("{}: {e}", target_path.display()))?;
        open.log(
            "write",
            &format!("wrote {} ({} bytes)", target_path.display(), bytes.len()),
        );
        Ok(Some(target_path))
    } else {
        if format == OutFormat::Text {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(bytes).map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
        }
        Ok(None)
    }
}

fn run_to_mcnp(
    model: PathBuf,
    output: Option<PathBuf>,
    verify: bool,
    format: OutFormat,
    open: &Open,
) -> Result<u8, String> {
    let (bytes, warnings) = llevant::read_input_with_warnings(&model).map_err(err)?;

    for w in &warnings {
        open.log("warn", w);
    }

    let written_path = write_output(output.as_ref(), None, &bytes, format, open)?;

    let mut diag_strs: Vec<String> = Vec::new();
    let mut stats_json = serde_json::Value::Null;
    let mut exit_code = 0u8;

    if verify {
        let compiled =
            llevant::Model::compile(&bytes, &llevant::Options::default(), None).map_err(err)?;
        let diags = compiled.diagnostics();
        let stats = compiled.stats();
        stats_json = serde_json::json!({
            "cells": stats.cells,
            "surfaces": stats.surfaces,
            "universes": stats.units,
        });
        if !diags.is_empty() {
            diag_strs = diags.iter().map(|d| d.to_string()).collect();
            open.log(
                "verify",
                &format!("verification found {} compile diagnostics:", diags.len()),
            );
            for d in &diag_strs {
                open.log("verify", &format!("  {d}"));
            }
            exit_code = 1;
        } else {
            open.log(
                "verify",
                &format!(
                    "verified: {} cells, {} surfaces, {} universes (0 compile diagnostics, {} translator warnings)",
                    stats.cells,
                    stats.surfaces,
                    stats.units,
                    warnings.len()
                ),
            );
        }
    }
    if format == OutFormat::Json {
        let mut summary = serde_json::json!({
            "target": "mcnp",
            "model": model.display().to_string(),
            "bytes": bytes.len(),
            "verified": verify && exit_code == 0,
            "warnings": warnings,
            "diagnostics": diag_strs,
        });
        if let Some(p) = &written_path {
            summary["output"] = serde_json::json!(p.display().to_string());
        } else {
            summary["mcnp"] = serde_json::json!(String::from_utf8_lossy(&bytes));
        }
        if !stats_json.is_null() {
            summary["stats"] = stats_json;
        }
        println!("{summary}");
    }
    Ok(exit_code)
}

fn run_to_openmc(
    model: PathBuf,
    output: Option<PathBuf>,
    verify: bool,
    format: OutFormat,
    open: &Open,
) -> Result<u8, String> {
    let orig = load(&model, open)?;
    let exported = orig.to_openmc_xml();
    for w in &exported.warnings {
        open.log("warn", w);
    }

    let bytes = exported.xml.as_bytes();
    let written_path = write_output(output.as_ref(), Some("model.xml"), bytes, format, open)?;

    let mut diag_strs: Vec<String> = Vec::new();
    let mut stats_json = serde_json::Value::Null;
    let mut verify_json = serde_json::Value::Null;
    let mut exit_code = 0u8;

    if verify {
        let re = llevant::Model::try_from_text(&exported.xml, &llevant::Options::default())
            .map_err(err)?;
        let err_diags: Vec<_> = re
            .diagnostics()
            .iter()
            .filter(|d| !matches!(d.subject, Subject::Input))
            .collect();
        let unsupported_count = re
            .cells()
            .iter()
            .filter(|c| c.unsupported.is_some())
            .count();
        let stats = re.stats();
        stats_json = serde_json::json!({
            "cells": stats.cells,
            "surfaces": stats.surfaces,
            "universes": stats.units,
        });

        let diff_opts = DiffOptions {
            by: DiffBy::Material,
            samples: 10_000,
            ..DiffOptions::default()
        };
        let rep = diff_models(&orig, &re, &diff_opts).map_err(err)?;
        verify_json = serde_json::json!({
            "agreement_pct": rep.agreement_pct,
            "differing_points": rep.differing,
            "matching_points": rep.matching,
            "skipped_on_surface": rep.skipped_on_surface,
        });

        if !err_diags.is_empty() || unsupported_count > 0 || rep.agreement_pct < 99.9 {
            diag_strs = err_diags.iter().map(|d| d.to_string()).collect();
            if unsupported_count > 0 {
                diag_strs.push(format!("{unsupported_count} unsupported cells"));
            }
            open.log(
                "verify",
                &format!(
                    "verification failed: {:.3}% geometric agreement ({} differing), {} compile errors, {} unsupported cells",
                    rep.agreement_pct,
                    rep.differing,
                    err_diags.len(),
                    unsupported_count,
                ),
            );
            exit_code = 1;
        } else {
            open.log(
                "verify",
                &format!(
                    "verified OpenMC export: {} cells, {} surfaces, {} universes ({:.3}% agreement over {} samples, {} differing)",
                    stats.cells,
                    stats.surfaces,
                    stats.units,
                    rep.agreement_pct,
                    rep.matching + rep.differing,
                    rep.differing,
                ),
            );
        }
    }

    if format == OutFormat::Json {
        let mut summary = serde_json::json!({
            "target": "openmc",
            "model": model.display().to_string(),
            "bytes": bytes.len(),
            "verified": verify && exit_code == 0,
            "warnings": exported.warnings,
            "diagnostics": diag_strs,
        });
        if let Some(p) = &written_path {
            summary["output"] = serde_json::json!(p.display().to_string());
        } else {
            summary["openmc_xml"] = serde_json::json!(exported.xml);
        }
        if !stats_json.is_null() {
            summary["stats"] = stats_json;
        }
        if let Some(obj) = verify_json.as_object() {
            for (k, v) in obj {
                summary[k] = v.clone();
            }
        }
        println!("{summary}");
    }

    Ok(exit_code)
}
