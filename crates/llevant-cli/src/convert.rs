//! `convert`: translate OpenMC XML, TRIPOLI-4, or DRAGON5 inputs into MCNP syntax.

use std::io::Write;
use std::path::PathBuf;

use crate::args::{Open, OutFormat};
use crate::common::err;

#[derive(clap::Args)]
pub(crate) struct ConvertArgs {
    /// Input model (OpenMC XML / directory, TRIPOLI-4, DRAGON5 GEO:, or MCNP).
    model: PathBuf,
    /// Write the translated MCNP input here (default: stdout).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Compile the translated MCNP input with llevant and exit with 1 if any
    /// compile diagnostics are reported.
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
            output,
            verify,
            format,
        } = self;
        let (bytes, warnings) = llevant::read_input_with_warnings(&model).map_err(err)?;

        for w in &warnings {
            open.log("warn", w);
        }

        if let Some(out) = &output {
            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
            std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
            open.log(
                "write",
                &format!("wrote {} ({} bytes)", out.display(), bytes.len()),
            );
        } else if format == OutFormat::Text {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(&bytes).map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
        }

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
                "model": model.display().to_string(),
                "bytes": bytes.len(),
                "verified": verify && exit_code == 0,
                "warnings": warnings,
                "diagnostics": diag_strs,
            });
            if let Some(out) = &output {
                summary["output"] = serde_json::json!(out.display().to_string());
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
}
