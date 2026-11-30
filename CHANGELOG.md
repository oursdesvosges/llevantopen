# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-11-30

### Added
- **Multi-Code Geometry Loaders**
  - Pure-Rust **OpenMC XML** (`llevant-openmc`), **TRIPOLI-4** (`llevant-tripoli`), and **DRAGON5** (`llevant-dragon`) frontends integrated end-to-end across `llevant`, `llevant-scene`, `llevant-cli`, `llevant-viewer`, and `llevant-py` (`from_openmc`, `from_tripoli`, `from_dragon`, `to_mcnp`, `openmc_to_mcnp`, `tripoli_to_mcnp`, `dragon_to_mcnp`).
  - OpenMC hexagonal lattices, single-surface `~` complements, `<geometry>`/`<materials>` scoping, distributed material warnings, and `<plots>` parsing.
  - TRIPOLI-4 `SURF`/`VOLU`/`ECRASE` priority subtraction, `TRANSFORM MATRIX`, `COMPOSITION`, `GEOMCOMP`, and boundary condition handling.
  - DRAGON5 `CARCEL`, `TUBE`, `HEXCEL`, `CAR2D`, `CAR3D`, `SPLITR`/`SPLITX`/`SPLITY`/`SPLITZ`/`SECT`/`TURN` meshing, and strict `MIX` count validation.
- **Unified `ModelBuilder` IR**
  - Added `llevant::builder::ModelBuilder` and `Model::from_builder` for direct AST-free model compilation, plus warning propagation (`Model::diagnostics` / `Model::push_input_warnings`).
- **CLI & Python Workflows**
  - `llevant convert --verify` for verified cross-code conversion to MCNP.
  - `llevant lost --log --plots` and `diagnose_lost_particles` for lost-particle root-cause diagnostics from coordinates or MCNP/OpenMC logs.
  - `llevant check --plots <DIR>` and `check_report` generating `report.json`, `report.md`, and XY/XZ/YZ defect slice PNGs.
  - Engineering mass balances via `llevant volume --mass`, `Group.mass`, `cell_mass`, `group_mass`, and `mass_balance`.
  - OpenMC tally and plot tools: `llevant plots`, `openmc_plots`, `render_openmc_plots`, `openmc_tallies`, `read_openmc_tally` (with `energy`, `particle`, `nuclide`, `CellInstanceFilter`, and `DistribcellFilter`), and `export_openmc_tally_csv`.
- **Packaged Web Studio (`llevant.web`)**
  - Added in-process `python -m llevant.web` interactive studio with cached `Model` rendering and slicing (zero per-request subprocess overhead), path-traversal hardening, multi-code model switching, and OpenMC tally visualization.

### Changed
- Bumped binary compiled-model cache `FORMAT_VERSION` from `3` to `4` (automatically keyed by `ENGINE_HASH`).
- Improved sparse-world ray tracing and stratified/converged-box `VolumeGrid` acceleration.
- Added disk-cached `wgpu::PipelineCache` in `llevant-gpu`, improved viewer loading state and label-readiness synchronization, and refreshed viewer UX/theme styling.

## [0.1.3] - 2026-11-23

- Upstream release baseline prior to `0.2.0` (`Cargo.toml` version bump following `v0.1.2`).

## [0.1.2] - 2026-11-17

- Earlier upstream release (`llevant-viewer` empty startup support and core MCNP engine/viewer baseline).
