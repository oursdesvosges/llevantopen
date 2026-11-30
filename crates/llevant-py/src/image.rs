//! Slice and render images: RGB pixels, the label under each pixel, PNG
//! output (shown inline by Jupyter).

use std::collections::HashMap;
use std::sync::Arc;

use llevant::{Camera, Slice, Status, Step, NO_HIT};
use llevant_render::colours::{self, ColourBy};
use llevant_render::field::Overlay;
use llevant_render::legend;
use llevant_render::scale::Scale;
use llevant_scene::materials::Looks;
use numpy::{IntoPyArray, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyBytes;

use crate::batch::LabelTable;
use crate::convert::{invalid, xyz, Xyz};
use crate::results::Label;

enum Source {
    Slice(Slice),
    /// 3D render: `t` of each pixel's hit (inf for none).
    Render {
        camera: Camera,
        t: Vec<f64>,
    },
}

/// An image of a model: a slice ([`Model.slice`]) or a render
/// ([`Model.render`]). Evaluating it in Jupyter shows it; `save()` writes a
/// PNG; `at(i, j)` tells what is under a pixel (column `i`, row `j` from
/// the top).
#[pyclass(frozen, module = "llevant")]
pub struct Image {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    /// MCNP cell under each pixel, -1 for none.
    cells: Vec<i64>,
    /// Label ids of each pixel and their labels (CPU images).
    labels: Option<(LabelTable, Vec<u32>)>,
    source: Source,
    png: PyOnceLock<Py<PyBytes>>,
}

/// Append a horizontal colourbar strip below `rgb` (`w × h`) when `show_legend` is
/// set and a `field` or `ColourBy::Density` is active; returns `(rgb, total_height)`.
pub fn append_legend(
    mut rgb: Vec<u8>,
    w: usize,
    h: usize,
    by: ColourBy,
    field: Option<&Overlay>,
    show_legend: bool,
) -> (Vec<u8>, usize) {
    if !show_legend {
        return (rgb, h);
    }
    if let Some(f) = field {
        let title = f.field.title();
        let look = &f.look;
        let spec = legend::Spec {
            scale: &look.scale,
            title: &title,
            style: legend::TickStyle::default(),
            vertical: false,
            length: 0.0,
            thickness: 12.0,
            text: 0.0,
            corner: legend::Corner::TopLeft,
            below: look.below,
            above: look.above,
        };
        let (bar, bh) = legend::strip(&spec, w);
        rgb.extend(bar);
        return (rgb, h + bh);
    }
    if by == ColourBy::Density {
        let spec = legend::Spec {
            scale: &Scale::DENSITY,
            title: "density [g/cm³]",
            style: legend::TickStyle::default(),
            vertical: false,
            length: 0.0,
            thickness: 12.0,
            text: 0.0,
            corner: legend::Corner::TopLeft,
            below: None,
            above: None,
        };
        let (bar, bh) = legend::strip(&spec, w);
        rgb.extend(bar);
        return (rgb, h + bh);
    }
    (rgb, h)
}

fn pad_legend_rows(
    width: usize,
    base_h: usize,
    total_h: usize,
    cells: &mut Vec<i64>,
    ids: &mut Vec<u32>,
    t: &mut Vec<f64>,
) {
    let extra = total_h.saturating_sub(base_h) * width;
    if extra > 0 {
        cells.resize(cells.len() + extra, -1);
        ids.resize(ids.len() + extra, NO_HIT);
        t.resize(t.len() + extra, f64::INFINITY);
    }
}

fn gpu_labels(model: &Arc<llevant::Model>, hits: &[llevant_gpu::Hit]) -> (LabelTable, Vec<u32>) {
    let mut table: Vec<llevant::Label> = Vec::new();
    let mut seen: HashMap<(u8, u32, u32, u32), u32> = HashMap::new();
    let mut ids = Vec::with_capacity(hits.len());
    let instances = model.instances();
    for h in hits {
        let status = match h.status {
            llevant_gpu::Status::Inside => Status::Inside,
            llevant_gpu::Status::Gap => Status::Gap,
            llevant_gpu::Status::Problem => Status::Unsupported,
            llevant_gpu::Status::TooDeep => Status::TooDeep,
            llevant_gpu::Status::Miss | llevant_gpu::Status::Steps => {
                ids.push(NO_HIT);
                continue;
            }
        };
        let key = (status as u8, h.cell, h.instance, h.top_cell);
        let id = *seen.entry(key).or_insert_with(|| {
            let path = match status {
                Status::Inside => if h.instance != llevant_gpu::NONE {
                    instances.path(model, h.instance as u64)
                } else {
                    None
                }
                .unwrap_or_else(|| {
                    if h.cell != llevant_gpu::NONE {
                        vec![Step {
                            cell: h.cell,
                            lattice: None,
                        }]
                    } else {
                        Vec::new()
                    }
                }),
                Status::Gap | Status::TooDeep => {
                    if h.top_cell != llevant_gpu::NONE {
                        vec![Step {
                            cell: h.top_cell,
                            lattice: None,
                        }]
                    } else {
                        Vec::new()
                    }
                }
                _ => {
                    if h.cell != llevant_gpu::NONE {
                        vec![Step {
                            cell: h.cell,
                            lattice: None,
                        }]
                    } else {
                        Vec::new()
                    }
                }
            };
            let next = table.len() as u32;
            table.push(llevant::Label {
                status,
                path,
                involved: Vec::new(),
            });
            next
        });
        ids.push(id);
    }
    (LabelTable::new(model.clone(), table), ids)
}

impl Image {
    #[allow(clippy::too_many_arguments)]
    pub fn slice(
        model: Arc<llevant::Model>,
        looks: &Looks,
        field: Option<&llevant_render::field::Overlay>,
        s: Slice,
        tr: llevant::Tracing,
        by: ColourBy,
        outline: Option<colours::Outlines>,
        level: Option<usize>,
        show_legend: bool,
    ) -> Image {
        let mut ids = s.pixels(&tr);
        let paint = colours::Paint::new(&model, looks, by)
            .with_field(field)
            .with_level(level);
        let rgb = colours::slice_rgb(&paint, &s, &tr.labels, &ids, outline);
        let (rgb, height) = append_legend(rgb, s.nx, s.ny, by, field, show_legend);
        let table = LabelTable::new(model.clone(), tr.labels);
        let mut cells = table.cell(&ids);
        let mut unused_t = Vec::new();
        pad_legend_rows(s.nx, s.ny, height, &mut cells, &mut ids, &mut unused_t);
        Image {
            width: s.nx,
            height,
            rgb,
            cells,
            labels: Some((table, ids)),
            source: Source::Slice(s),
            png: PyOnceLock::new(),
        }
    }

    /// A highlighted visual geometry diff slice of `model_a` vs `model_b`.
    #[allow(clippy::too_many_arguments)]
    pub fn diff_slice(
        model_a: &llevant::Model,
        model_b: Arc<llevant::Model>,
        looks_b: &Looks,
        s: Slice,
        tr_a: &llevant::Tracing,
        tr_b: llevant::Tracing,
        by: llevant_scene::diff::DiffBy,
        outline: Option<colours::Outlines>,
    ) -> Image {
        let ids_a = s.pixels(tr_a);
        let ids_b = s.pixels(&tr_b);
        let (rgb, _) = llevant_render::diff::diff_slice_rgb(
            model_a, &model_b, &s, tr_a, &ids_a, &tr_b, &ids_b, looks_b, by, 1e-4, outline,
        );
        let table = LabelTable::new(model_b.clone(), tr_b.labels);
        let cells = table.cell(&ids_b);
        Image {
            width: s.nx,
            height: s.ny,
            rgb,
            cells,
            labels: Some((table, ids_b)),
            source: Source::Slice(s),
            png: PyOnceLock::new(),
        }
    }

    /// A CPU render: the hits and their image.
    pub fn render(
        model: Arc<llevant::Model>,
        camera: Camera,
        mut h: llevant::Hits,
        rgb: Vec<u8>,
        by: ColourBy,
        field: Option<&Overlay>,
        show_legend: bool,
    ) -> Image {
        let (rgb, height) = append_legend(rgb, camera.width, camera.height, by, field, show_legend);
        let table = LabelTable::new(model.clone(), h.labels);
        let mut cells = table.cell(&h.ids);
        pad_legend_rows(
            camera.width,
            camera.height,
            height,
            &mut cells,
            &mut h.ids,
            &mut h.t,
        );
        Image {
            width: camera.width,
            height,
            rgb,
            cells,
            labels: Some((table, h.ids)),
            source: Source::Render { camera, t: h.t },
            png: PyOnceLock::new(),
        }
    }

    /// A GPU render: the frame and its image.
    #[allow(clippy::too_many_arguments)]
    pub fn gpu(
        model: Arc<llevant::Model>,
        camera: Camera,
        f: &llevant_gpu::Frame,
        rgb: Vec<u8>,
        by: ColourBy,
        field: Option<&Overlay>,
        show_legend: bool,
    ) -> Image {
        let (rgb, height) = append_legend(rgb, camera.width, camera.height, by, field, show_legend);
        let (table, mut ids) = gpu_labels(&model, &f.hits);
        let mut cells: Vec<i64> = f
            .hits
            .iter()
            .map(|h| match h.status {
                llevant_gpu::Status::Inside if h.cell != llevant_gpu::NONE => model.cell_id(h.cell),
                _ => -1,
            })
            .collect();
        let mut t: Vec<f64> = f
            .hits
            .iter()
            .map(|h| {
                if h.is_hit() {
                    h.t as f64
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        pad_legend_rows(
            camera.width,
            camera.height,
            height,
            &mut cells,
            &mut ids,
            &mut t,
        );
        Image {
            width: camera.width,
            height,
            rgb,
            cells,
            labels: Some((table, ids)),
            source: Source::Render { camera, t },
            png: PyOnceLock::new(),
        }
    }

    fn pixel(&self, i: usize, j: usize) -> PyResult<usize> {
        if i >= self.width || j >= self.height {
            return Err(invalid(format!(
                "pixel ({i}, {j}) outside the {}×{} image",
                self.width, self.height
            )));
        }
        Ok(j * self.width + i)
    }

    fn png_bytes<'py>(&self, py: Python<'py>) -> PyResult<&Bound<'py, PyBytes>> {
        let p = self.png.get_or_try_init(py, || {
            let b = llevant_render::png::png_bytes(self.width, self.height, &self.rgb)
                .map_err(invalid)?;
            Ok::<_, PyErr>(PyBytes::new(py, &b).unbind())
        })?;
        Ok(p.bind(py))
    }

    fn shape<T: numpy::Element>(&self, py: Python<'_>, v: Vec<T>) -> PyResult<Py<PyArray2<T>>> {
        Ok(v.into_pyarray(py)
            .reshape([self.height, self.width])?
            .unbind())
    }
}

#[pymethods]
impl Image {
    /// Width in pixels.
    #[getter]
    fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    #[getter]
    fn height(&self) -> usize {
        self.height
    }

    /// `slice` or `render`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.source {
            Source::Slice(_) => "slice",
            _ => "render",
        }
    }

    /// The pixels, `(height, width, 3)` `uint8`, rows from the top (for
    /// `matplotlib.pyplot.imshow`).
    #[getter]
    fn rgb<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self
            .rgb
            .clone()
            .into_pyarray(py)
            .reshape([self.height, self.width, 3])?
            .into_any())
    }

    /// MCNP cell under each pixel, `(height, width)` `int64`, -1 for none.
    #[getter]
    fn cell(&self, py: Python<'_>) -> PyResult<Py<PyArray2<i64>>> {
        self.shape(py, self.cells.clone())
    }

    /// Label id under each pixel, `(height, width)` `uint32` into `labels`
    /// (`NO_HIT` where a ray hits nothing).
    #[getter]
    fn ids(&self, py: Python<'_>) -> PyResult<Option<Py<PyArray2<u32>>>> {
        self.labels
            .as_ref()
            .map(|(_, ids)| self.shape(py, ids.clone()))
            .transpose()
    }

    /// The distinct labels in the image.
    #[getter]
    fn labels(&self, py: Python<'_>) -> PyResult<Vec<Py<Label>>> {
        match &self.labels {
            Some((t, _)) => Ok(t.objects(py)?.iter().map(|l| l.clone_ref(py)).collect()),
            None => Ok(vec![]),
        }
    }

    /// What is under pixel `(i, j)` (column `i`, row `j` from the top): the
    /// label at the pixel centre (slices) or the first one the ray hits
    /// (renders; None if it hits nothing).
    fn at(&self, py: Python<'_>, i: usize, j: usize) -> PyResult<Option<Py<Label>>> {
        let k = self.pixel(i, j)?;
        match &self.labels {
            Some((t, ids)) => t.label(py, ids[k]),
            None => Ok(None),
        }
    }

    /// The point under pixel `(i, j)`: its centre on the plane (slices) or
    /// where its ray hits (renders; None if it hits nothing).
    fn point(&self, i: usize, j: usize) -> PyResult<Option<Xyz>> {
        let k = self.pixel(i, j)?;
        Ok(match &self.source {
            Source::Slice(s) => (j < s.ny).then(|| xyz(s.pixel_centre(i, j))),
            Source::Render { camera, t } => (j < camera.height && t[k].is_finite()).then(|| {
                let d = camera.direction(i, j);
                let o = camera.origin(i, j);
                xyz([0, 1, 2].map(|a| o[a] + t[k] * d[a]))
            }),
        })
    }

    /// Statuses found in the image other than `inside` (gaps, overlaps...),
    /// by number of pixels.
    fn problems(&self, py: Python<'_>) -> PyResult<Vec<(Py<Label>, usize)>> {
        let Some((t, ids)) = &self.labels else {
            return Ok(vec![]);
        };
        let mut count = vec![0usize; t.labels.len()];
        for &i in ids {
            if i != NO_HIT {
                count[i as usize] += 1;
            }
        }
        let mut out: Vec<(usize, usize)> = t
            .labels
            .iter()
            .enumerate()
            .filter(|(k, l)| {
                count[*k] > 0 && l.status != Status::Inside && l.status != Status::OnSurface
            })
            .map(|(k, _)| (k, count[k]))
            .collect();
        out.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
        let o = t.objects(py)?;
        Ok(out
            .into_iter()
            .map(|(k, n)| (o[k].clone_ref(py), n))
            .collect())
    }

    /// The image as PNG bytes.
    fn png<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.png_bytes(py).cloned()
    }

    fn _repr_png_<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.png(py)
    }

    /// Write the image as a PNG file.
    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        let b = self.png_bytes(py)?;
        std::fs::write(&path, b.as_bytes())
            .map_err(|e| pyo3::exceptions::PyOSError::new_err(format!("{}: {e}", path.display())))
    }

    fn __repr__(&self) -> String {
        format!("<Image {} {}×{}>", self.kind(), self.width, self.height)
    }
}
