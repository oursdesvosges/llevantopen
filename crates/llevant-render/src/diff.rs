//! Highlighted visual geometry diff on 2D slice planes.

use llevant::{Model, Slice, Status, Tracing};
use llevant_scene::diff::{describe_state, is_solid, labels_match, DiffBy};
use llevant_scene::materials::Looks;

use crate::colours::{self, ColourBy, Outlines, Paint};

/// Summary pixel statistics returned by [`diff_slice_rgb`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SliceDiffStats {
    pub width: usize,
    pub height: usize,
    pub total_pixels: usize,
    pub skipped_on_surface: usize,
    pub differing_pixels: usize,
    pub agreement_pct: f64,
}

const HIGHLIGHT_DEFECT: [u8; 3] = [255, 195, 0];
const HIGHLIGHT_ADDED: [u8; 3] = [30, 210, 90];
const HIGHLIGHT_REMOVED: [u8; 3] = [235, 45, 45];
const HIGHLIGHT_CHANGED: [u8; 3] = [235, 30, 140];

/// Render a visually highlighted RGB comparison image (`3 * nx * ny` bytes)
/// from lockstep `Slice` tracings of `model_a` and `model_b`.
///
/// Pixels where both models agree are muted into a pale greyscale background
/// (preserving cell/material outlines); pixels where they differ are
/// highlighted by defect/addition/removal/change category.
#[allow(clippy::too_many_arguments)]
pub fn diff_slice_rgb(
    model_a: &Model,
    model_b: &Model,
    slice: &Slice,
    tr_a: &Tracing,
    ids_a: &[u32],
    tr_b: &Tracing,
    ids_b: &[u32],
    looks_b: &Looks,
    by: DiffBy,
    density_rel_tol: f64,
    outline: Option<Outlines>,
) -> (Vec<u8>, SliceDiffStats) {
    let base_by = match by {
        DiffBy::Cell => ColourBy::Cell,
        DiffBy::Material | DiffBy::Label => ColourBy::Material,
    };
    let paint_b = Paint::new(model_b, looks_b, base_by);
    let mut rgb = colours::slice_rgb(&paint_b, slice, &tr_b.labels, ids_b, outline);

    let total_pixels = slice.nx * slice.ny;
    let mut skipped_on_surface = 0usize;
    let mut differing_pixels = 0usize;

    for idx in 0..total_pixels.min(ids_a.len()).min(ids_b.len()) {
        let la = &tr_a.labels[ids_a[idx] as usize];
        let lb = &tr_b.labels[ids_b[idx] as usize];
        let off = idx * 3;

        if la.status == Status::OnSurface || lb.status == Status::OnSurface {
            skipped_on_surface += 1;
            let lum = (0.299 * rgb[off] as f64
                + 0.587 * rgb[off + 1] as f64
                + 0.114 * rgb[off + 2] as f64) as u8;
            let muted = 140u8.saturating_add((lum / 3).min(100));
            rgb[off] = muted;
            rgb[off + 1] = muted;
            rgb[off + 2] = muted;
            continue;
        }

        if labels_match(model_a, la, model_b, lb, by, density_rel_tol) {
            let lum =
                0.299 * rgb[off] as f64 + 0.587 * rgb[off + 1] as f64 + 0.114 * rgb[off + 2] as f64;
            let v = if lum < 60.0 {
                // Keep dark boundary outline strokes visible
                lum as u8
            } else {
                (145.0 + 0.42 * lum).round().clamp(0.0, 252.0) as u8
            };
            rgb[off] = v;
            rgb[off + 1] = v;
            rgb[off + 2] = v;
            continue;
        }

        differing_pixels += 1;
        let has_defect = la.status == Status::Gap
            || lb.status == Status::Gap
            || la.status.is_problem()
            || lb.status.is_problem();
        let col = if has_defect {
            HIGHLIGHT_DEFECT
        } else {
            let sa = is_solid(model_a, la);
            let sb = is_solid(model_b, lb);
            if !sa && sb {
                HIGHLIGHT_ADDED
            } else if sa && !sb {
                HIGHLIGHT_REMOVED
            } else {
                let _ = describe_state(model_a, la, by);
                HIGHLIGHT_CHANGED
            }
        };

        // Preserve dark boundary lines if pixel was already an outline
        let lum =
            0.299 * rgb[off] as f64 + 0.587 * rgb[off + 1] as f64 + 0.114 * rgb[off + 2] as f64;
        if outline.is_some() && lum < 30.0 {
            rgb[off] = (col[0] / 3).max(20);
            rgb[off + 1] = (col[1] / 3).max(20);
            rgb[off + 2] = (col[2] / 3).max(20);
        } else {
            rgb[off] = col[0];
            rgb[off + 1] = col[1];
            rgb[off + 2] = col[2];
        }
    }

    let decided = total_pixels.saturating_sub(skipped_on_surface);
    let agreement_pct = if decided == 0 {
        100.0
    } else {
        100.0 * (decided.saturating_sub(differing_pixels) as f64) / (decided as f64)
    };

    let stats = SliceDiffStats {
        width: slice.nx,
        height: slice.ny,
        total_pixels,
        skipped_on_surface,
        differing_pixels,
        agreement_pct,
    };
    (rgb, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llevant::{Axis, Depth, Options, Scope};

    const A: &str = "\
Pin A
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 so 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
";

    const B: &str = "\
Pin B
1 1 -10.0 -1    imp:n=1
2 2 -1.0   1 -2 imp:n=1
9 0        2    imp:n=0

1 s 1.2 0 0 1.0
2 so 4.0

m1 92235.80c 1.0
m2 1001.80c 2 8016.80c 1
";

    #[test]
    fn identical_slices_have_zero_differing_pixels() {
        let ma = Model::try_from_text(A, &Options::default()).unwrap();
        let mb = Model::try_from_text(A, &Options::default()).unwrap();
        let region = ma.extent(Scope::Problem, 32);
        let slice = Slice::axis(Axis::Z, 0.0, &region, 120);
        let tra = ma.slice(&slice, Depth::All).unwrap();
        let trb = mb.slice(&slice, Depth::All).unwrap();
        let ida = slice.pixels(&tra);
        let idb = slice.pixels(&trb);
        let looks_b = Looks::new(&mb, &[]).unwrap();
        let (rgb, stats) = diff_slice_rgb(
            &ma,
            &mb,
            &slice,
            &tra,
            &ida,
            &trb,
            &idb,
            &looks_b,
            DiffBy::Material,
            1e-4,
            Some(Outlines::Cell),
        );
        assert_eq!(rgb.len(), stats.width * stats.height * 3);
        assert_eq!(stats.differing_pixels, 0);
        assert_eq!(stats.agreement_pct, 100.0);
    }

    #[test]
    fn shifted_slice_highlights_differing_pixels() {
        let ma = Model::try_from_text(A, &Options::default()).unwrap();
        let mb = Model::try_from_text(B, &Options::default()).unwrap();
        let region = ma
            .extent(Scope::Problem, 32)
            .union(&mb.extent(Scope::Problem, 32));
        let slice = Slice::axis(Axis::Z, 0.0, &region, 120);
        let tra = ma.slice(&slice, Depth::All).unwrap();
        let trb = mb.slice(&slice, Depth::All).unwrap();
        let ida = slice.pixels(&tra);
        let idb = slice.pixels(&trb);
        let looks_b = Looks::new(&mb, &[]).unwrap();
        let (_rgb, stats) = diff_slice_rgb(
            &ma,
            &mb,
            &slice,
            &tra,
            &ida,
            &trb,
            &idb,
            &looks_b,
            DiffBy::Material,
            1e-4,
            Some(Outlines::Cell),
        );
        assert!(stats.differing_pixels > 20);
        assert!(stats.agreement_pct < 100.0);
    }
}
