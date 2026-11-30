//! Direct, code-neutral geometry builder (`ModelBuilder`) and source/physics
//! metadata shared across all frontends.
//!
//! Frontends (OpenMC, TRIPOLI-4, DRAGON5, or programmatic Rust callers) can
//! build a [`Model`] directly through [`ModelBuilder`] without serializing MCNP
//! ASCII text through `migjorn`, preserving native source spans, surface
//! boundary conditions, cell temperatures, material S(alpha, beta) tables, and
//! structured compiler diagnostics.

use rustc_hash::FxHashMap;

use crate::bbox::Aabb;
use crate::bvh::Bvh;
use crate::error::{Error, Result};
use crate::expr::{self, SurfSlot};
use crate::lattice::{self, LatticeFill, Target};
use crate::model::{
    break_fill_cycles, build_bvhs, build_grids, build_surface, compute_boxes_with, Cell,
    Diagnostic, Fill, GridMode, Model, Options, Subject, SurfaceId, Unit,
};
use crate::progress::Progress;
use crate::surface::Shape;
use crate::trace::MAX_SURFACES;
use crate::transform::Affine;
use crate::vec3::Vec3;

/// Originating input format of a compiled [`Model`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SourceFormat {
    #[default]
    Mcnp,
    OpenMc,
    Tripoli4,
    Dragon5,
    Dagmc,
    Cad,
    Builder,
}

/// Physical boundary condition associated with a surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SurfaceBoundary {
    #[default]
    Transmission,
    Vacuum,
    Reflective,
    White,
    /// Periodic surface paired with another surface id.
    Periodic(i64),
}

/// Optional source location for preserving native diagnostics across frontends.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SourceSpan {
    pub file: Option<String>,
    pub line: Option<usize>,
    pub column: Option<usize>,
}

/// Code-neutral constructive solid geometry expression over surface ids.
#[derive(Clone, Debug, PartialEq)]
pub enum CsExpr {
    /// Surface half-space: `positive == true` is the `+id` side, `false` is `-id`.
    /// When `facet` is `Some(k)`, refers to 1-based facet `k` of a macrobody.
    Surface {
        id: i64,
        facet: Option<u8>,
        positive: bool,
    },
    /// Complement of another cell's geometry (`#cell_id` in MCNP).
    Complement(i64),
    And(Vec<CsExpr>),
    Or(Vec<CsExpr>),
    Not(Box<CsExpr>),
    /// Unbounded universal region.
    All,
}

impl CsExpr {
    pub fn neg(id: i64) -> Self {
        CsExpr::Surface {
            id,
            facet: None,
            positive: false,
        }
    }

    pub fn pos(id: i64) -> Self {
        CsExpr::Surface {
            id,
            facet: None,
            positive: true,
        }
    }
}

/// A surface definition for [`ModelBuilder`].
#[derive(Clone, Debug)]
pub struct BuilderSurface {
    pub id: i64,
    pub mnemonic: String,
    pub coeffs: Vec<f64>,
    pub mesh: Option<crate::mesh::MeshSolid>,
    pub boundary: SurfaceBoundary,
    pub transform: Option<Affine>,
    pub span: Option<SourceSpan>,
}

impl BuilderSurface {
    pub fn new(id: i64, mnemonic: impl Into<String>, coeffs: impl Into<Vec<f64>>) -> Self {
        Self {
            id,
            mnemonic: mnemonic.into(),
            coeffs: coeffs.into(),
            mesh: None,
            boundary: SurfaceBoundary::Transmission,
            transform: None,
            span: None,
        }
    }

    /// Create a closed or faceted triangle-mesh boundary surface (`-id` inside, `+id` outside).
    pub fn mesh(id: i64, mesh: crate::mesh::MeshSolid) -> Self {
        Self {
            id,
            mnemonic: "mesh".to_string(),
            coeffs: Vec::new(),
            mesh: Some(mesh),
            boundary: SurfaceBoundary::Transmission,
            transform: None,
            span: None,
        }
    }

    pub fn plane(id: i64, normal: Vec3, d: f64) -> Self {
        Self::new(id, "p", vec![normal[0], normal[1], normal[2], d])
    }

    pub fn sphere(id: i64, center: Vec3, r: f64) -> Self {
        Self::new(id, "s", vec![center[0], center[1], center[2], r])
    }

    pub fn box_aabb(id: i64, lo: Vec3, hi: Vec3) -> Self {
        Self::new(id, "rpp", vec![lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])
    }

    pub fn cylinder_z(id: i64, cx: f64, cy: f64, r: f64) -> Self {
        Self::new(id, "c/z", vec![cx, cy, r])
    }

    pub fn with_boundary(mut self, boundary: SurfaceBoundary) -> Self {
        self.boundary = boundary;
        self
    }

    pub fn with_transform(mut self, transform: Affine) -> Self {
        self.transform = Some(transform);
        self
    }

    pub fn with_span(mut self, span: SourceSpan) -> Self {
        self.span = Some(span);
        self
    }
}

/// What fills a [`BuilderCell`].
#[derive(Clone, Debug)]
pub enum BuilderFill {
    Universe {
        universe: i64,
        transform: Option<Affine>,
    },
    Lattice {
        /// `1` for hexahedral (`LAT=1`), `2` for hexagonal (`LAT=2`).
        kind: u8,
        lo: [i32; 3],
        size: [i32; 3],
        /// Element entries in `(k, j, i)` MCNP order (`i` fastest). `None` means the
        /// lattice cell's own universe.
        elements: Vec<Option<(i64, Option<Affine>)>>,
    },
}

/// A cell definition for [`ModelBuilder`].
#[derive(Clone, Debug)]
pub struct BuilderCell {
    pub id: i64,
    pub universe: i64,
    pub material: i64,
    /// Signed density (`< 0` g/cm³, `> 0` atoms/(barn·cm), `0.0` void).
    pub density: f64,
    pub expr: CsExpr,
    pub fill: Option<BuilderFill>,
    pub trcl: Option<Affine>,
    pub imp_zero: bool,
    pub temperature_k: Option<f64>,
    pub span: Option<SourceSpan>,
}

impl BuilderCell {
    pub fn new(id: i64, expr: CsExpr) -> Self {
        Self {
            id,
            universe: 0,
            material: 0,
            density: 0.0,
            expr,
            fill: None,
            trcl: None,
            imp_zero: false,
            temperature_k: None,
            span: None,
        }
    }

    pub fn with_universe(mut self, universe: i64) -> Self {
        self.universe = universe;
        self
    }

    pub fn with_material(mut self, material: i64, density_g_cm3: f64) -> Self {
        self.material = material;
        self.density = if material == 0 {
            0.0
        } else {
            -density_g_cm3.abs()
        };
        self
    }

    pub fn with_fill(mut self, fill: BuilderFill) -> Self {
        self.fill = Some(fill);
        self
    }

    pub fn with_trcl(mut self, trcl: Affine) -> Self {
        self.trcl = Some(trcl);
        self
    }

    pub fn with_imp_zero(mut self, imp_zero: bool) -> Self {
        self.imp_zero = imp_zero;
        self
    }

    pub fn with_temperature_k(mut self, temp_k: f64) -> Self {
        self.temperature_k = Some(temp_k);
        self
    }

    pub fn with_span(mut self, span: SourceSpan) -> Self {
        self.span = Some(span);
        self
    }
}

/// A material definition for [`ModelBuilder`].
#[derive(Clone, Debug)]
pub struct BuilderMaterial {
    pub id: i64,
    pub nuclides: Vec<(String, f64)>,
    pub sab: Vec<String>,
    pub well_formed: bool,
}

impl BuilderMaterial {
    pub fn new(id: i64, nuclides: impl Into<Vec<(String, f64)>>) -> Self {
        Self {
            id,
            nuclides: nuclides.into(),
            sab: Vec::new(),
            well_formed: true,
        }
    }

    pub fn with_sab(mut self, sab: impl Into<Vec<String>>) -> Self {
        self.sab = sab.into();
        self
    }
}

/// Direct code-neutral geometry builder producing a compiled [`Model`].
#[derive(Clone, Debug, Default)]
pub struct ModelBuilder {
    source_format: SourceFormat,
    surfaces: Vec<BuilderSurface>,
    cells: Vec<BuilderCell>,
    materials: Vec<BuilderMaterial>,
    diagnostics: Vec<Diagnostic>,
}

impl ModelBuilder {
    pub fn new() -> Self {
        Self {
            source_format: SourceFormat::Builder,
            ..Self::default()
        }
    }

    pub fn with_source_format(mut self, format: SourceFormat) -> Self {
        self.source_format = format;
        self
    }

    pub fn add_surface(&mut self, surface: BuilderSurface) -> &mut Self {
        self.surfaces.push(surface);
        self
    }

    pub fn add_cell(&mut self, cell: BuilderCell) -> &mut Self {
        self.cells.push(cell);
        self
    }

    pub fn add_material(&mut self, material: BuilderMaterial) -> &mut Self {
        self.materials.push(material);
        self
    }

    pub fn add_diagnostic(&mut self, diagnostic: Diagnostic) -> &mut Self {
        self.diagnostics.push(diagnostic);
        self
    }

    /// Compile all builder entities directly into a [`Model`] with BVHs and octrees.
    pub fn build(self, opts: &Options) -> Result<Model> {
        let mut diagnostics = self.diagnostics;
        let mut shapes: Vec<Shape> = Vec::new();
        let mut surface_ids: Vec<SurfaceId> = Vec::new();
        let mut surf_slots: FxHashMap<i64, std::result::Result<SurfSlot, String>> =
            FxHashMap::default();
        let mut surface_boundaries: FxHashMap<i64, SurfaceBoundary> = FxHashMap::default();

        for s in &self.surfaces {
            if surf_slots.contains_key(&s.id) {
                diagnostics.push(Diagnostic {
                    subject: Subject::Surface(s.id),
                    message: format!("surface {} is defined twice; the first is used", s.id),
                    line: s.span.as_ref().and_then(|sp| sp.line),
                });
                continue;
            }
            if s.boundary != SurfaceBoundary::Transmission {
                surface_boundaries.insert(s.id, s.boundary);
            }
            let is_macro = s.mesh.is_none()
                && crate::surface::macrobody_facets(&s.mnemonic.to_ascii_uppercase()).is_some();
            let slot = if let Some(ref mesh) = s.mesh {
                let first = shapes.len() as u32;
                let shape = Shape::Mesh(Box::new(match s.transform.as_ref() {
                    Some(tr) => mesh.transformed(tr),
                    None => mesh.clone(),
                }));
                shapes.push(shape);
                surface_ids.push(SurfaceId { id: s.id, facet: 0 });
                Ok(SurfSlot::Single(first))
            } else {
                match build_surface(&s.mnemonic, &s.coeffs, s.transform.as_ref()) {
                    Ok(built) => {
                        let first = shapes.len() as u32;
                        let n = built.len();
                        for (k, shape) in built.into_iter().enumerate() {
                            shapes.push(shape);
                            surface_ids.push(SurfaceId {
                                id: s.id,
                                facet: if is_macro { k as u8 + 1 } else { 0 },
                            });
                        }
                        if is_macro {
                            Ok(SurfSlot::Macro {
                                first,
                                count: n as u8,
                            })
                        } else {
                            Ok(SurfSlot::Single(first))
                        }
                    }
                    Err(e) => {
                        let msg = format!("surface {}: {e}", s.id);
                        diagnostics.push(Diagnostic {
                            subject: Subject::Surface(s.id),
                            message: msg.clone(),
                            line: s.span.as_ref().and_then(|sp| sp.line),
                        });
                        Err(msg)
                    }
                }
            };
            surf_slots.insert(s.id, slot);
        }

        let cell_by_id: FxHashMap<i64, &BuilderCell> =
            self.cells.iter().map(|c| (c.id, c)).collect();

        let mut universes: Vec<i64> = self
            .cells
            .iter()
            .map(|c| c.universe.abs())
            .filter(|&u| u != 0)
            .collect();
        universes.sort_unstable();
        universes.dedup();

        let mut units = vec![Unit {
            universe: 0,
            cells: Vec::new(),
            roi: Aabb::INFINITE,
            bvh: Bvh::default(),
            grid: None,
            pending: false,
            always: Vec::new(),
            outside: None,
        }];
        let mut unit_of: FxHashMap<i64, u32> = FxHashMap::default();
        unit_of.insert(0, 0);
        for u in universes {
            unit_of.insert(u, units.len() as u32);
            units.push(Unit {
                universe: u,
                cells: Vec::new(),
                roi: Aabb::INFINITE,
                bvh: Bvh::default(),
                grid: None,
                pending: false,
                always: Vec::new(),
                outside: None,
            });
        }

        let mut code: Vec<u32> = Vec::new();
        let mut cells: Vec<Cell> = Vec::with_capacity(self.cells.len());
        let mut cell_index: FxHashMap<i64, u32> = FxHashMap::default();
        let mut lattices = Vec::new();
        let mut moved: FxHashMap<(u32, [u64; 12]), u32> = FxHashMap::default();

        for (i, bc) in self.cells.iter().enumerate() {
            if cell_index.insert(bc.id, i as u32).is_some() {
                diagnostics.push(Diagnostic {
                    subject: Subject::Cell(bc.id),
                    message: format!("cell {} is defined twice", bc.id),
                    line: bc.span.as_ref().and_then(|sp| sp.line),
                });
            }
            let u_abs = bc.universe.abs();
            let unit = unit_of[&u_abs];
            units[unit as usize].cells.push(i as u32);

            let mut cell_code = Vec::new();
            let mut pending = Vec::new();
            let mut unsupported: Option<String> = lower_cs_expr(
                &bc.expr,
                &surf_slots,
                &cell_by_id,
                bc.trcl,
                &mut cell_code,
                &mut pending,
            )
            .err()
            .map(|e| format!("cell {}: {e}", bc.id));

            for &(pos, t) in &pending {
                let w = cell_code[pos];
                let base = w & expr::MASK;
                let key = (base, transform_key(&t));
                let idx = *moved.entry(key).or_insert_with(|| {
                    shapes.push(shapes[base as usize].to_parent(&t));
                    surface_ids.push(surface_ids[base as usize]);
                    shapes.len() as u32 - 1
                });
                cell_code[pos] = (w & !expr::MASK) | idx;
            }

            let start = code.len();
            code.extend_from_slice(&cell_code);
            let mut fill = None;
            if unsupported.is_none() {
                match &bc.fill {
                    None => {}
                    Some(BuilderFill::Universe {
                        universe,
                        transform,
                    }) => match unit_of.get(&universe.abs()) {
                        Some(&target_unit) => {
                            fill = Some(Fill::Universe(Target {
                                unit: target_unit,
                                transform: (*transform).or(bc.trcl),
                            }));
                        }
                        None => {
                            unsupported = Some(format!(
                                "cell {}: fill universe {universe} is not defined",
                                bc.id
                            ));
                        }
                    },
                    Some(BuilderFill::Lattice {
                        kind,
                        lo,
                        size,
                        elements,
                    }) => {
                        let expected = (size[0].max(0) as usize)
                            * (size[1].max(0) as usize)
                            * (size[2].max(0) as usize);
                        if elements.len() != expected {
                            unsupported = Some(format!(
                                "cell {}: lattice fill has {} elements, expected {expected}",
                                bc.id,
                                elements.len()
                            ));
                        } else {
                            let resolved: std::result::Result<Vec<Option<Target>>, String> =
                                elements
                                    .iter()
                                    .map(|el| match el {
                                        None => Ok(None),
                                        Some((u, tr)) if *u == u_abs => Ok(None),
                                        Some((u, tr)) => {
                                            let &target_unit =
                                                unit_of.get(&u.abs()).ok_or_else(|| {
                                                    format!("fill universe {u} is not defined")
                                                })?;
                                            Ok(Some(Target {
                                                unit: target_unit,
                                                transform: (*tr).or(bc.trcl),
                                            }))
                                        }
                                    })
                                    .collect();
                            match resolved.and_then(|els| {
                                lattice::build(
                                    *kind,
                                    &cell_code,
                                    &shapes,
                                    LatticeFill::Array {
                                        lo: *lo,
                                        size: *size,
                                        elements: els,
                                    },
                                )
                            }) {
                                Ok(l) => {
                                    lattices.push(l);
                                    fill = Some(Fill::Lattice(lattices.len() as u32 - 1));
                                }
                                Err(e) => {
                                    unsupported = Some(format!("cell {}: {e}", bc.id));
                                }
                            }
                        }
                    }
                }
            }

            if let Some(msg) = &unsupported {
                diagnostics.push(Diagnostic {
                    subject: Subject::Cell(bc.id),
                    message: msg.clone(),
                    line: bc.span.as_ref().and_then(|sp| sp.line),
                });
            }

            cells.push(Cell {
                id: bc.id,
                unit,
                material: bc.material,
                density: bc.density,
                code_start: start,
                code_len: cell_code.len() as u32,
                node_start: 0,
                bbox: Aabb::INFINITE,
                fill,
                imp_zero: bc.imp_zero,
                temperature_k: bc.temperature_k,
                unsupported: unsupported.map(String::into_boxed_str),
            });
        }

        if shapes.len() >= MAX_SURFACES {
            return Err(Error::Invalid(format!(
                "more than {MAX_SURFACES} compiled surfaces"
            )));
        }

        let mut materials = FxHashMap::default();
        let mut material_sab = FxHashMap::default();
        for m in self.materials {
            if materials.contains_key(&m.id) {
                diagnostics.push(Diagnostic {
                    subject: Subject::Material(m.id),
                    message: format!("material {} is defined twice; the first is used", m.id),
                    line: None,
                });
                continue;
            }
            if !m.sab.is_empty() {
                material_sab.insert(m.id, m.sab);
            }
            materials.insert(m.id, (m.nuclides, m.well_formed));
        }

        let mut model = Model {
            shapes,
            surface_ids,
            cells,
            code,
            node_boxes: Vec::new(),
            units,
            lattices,
            cell_index,
            materials,
            material_sab,
            surface_boundaries,
            source_format: self.source_format,
            tolerance: opts.tolerance,
            world: Aabb::EMPTY,
            cut: None,
            diagnostics: Vec::new(),
            grid_options: (opts.grid, opts.residuals),
            timings: Vec::new(),
            instances: Default::default(),
        };
        break_fill_cycles(&mut model, &mut diagnostics);
        model.diagnostics = diagnostics;
        compute_boxes_with(&mut model, opts.world_half_size, None);
        build_bvhs(&mut model);
        if opts.grid != GridMode::Off {
            for u in &mut model.units {
                u.pending = true;
            }
            build_grids(&mut model, opts.grid, opts.residuals, &Progress::new())?;
        }
        Ok(model)
    }
}

fn transform_key(t: &Affine) -> [u64; 12] {
    let mut k = [0u64; 12];
    for i in 0..3 {
        for j in 0..3 {
            k[3 * i + j] = t.rot[i][j].to_bits();
        }
        k[9 + i] = t.disp[i].to_bits();
    }
    k
}

fn lower_cs_expr(
    cs: &CsExpr,
    surfs: &FxHashMap<i64, std::result::Result<SurfSlot, String>>,
    cells: &FxHashMap<i64, &BuilderCell>,
    tr: Option<Affine>,
    out: &mut Vec<u32>,
    pending: &mut Vec<(usize, Affine)>,
) -> std::result::Result<(), String> {
    struct Lower<'a> {
        surfs: &'a FxHashMap<i64, std::result::Result<SurfSlot, String>>,
        cells: &'a FxHashMap<i64, &'a BuilderCell>,
        out: &'a mut Vec<u32>,
        stack: Vec<i64>,
        tr: Option<Affine>,
        pending: &'a mut Vec<(usize, Affine)>,
    }

    impl Lower<'_> {
        fn node(
            &mut self,
            cs: &CsExpr,
            neg: bool,
            parent: Option<bool>,
        ) -> std::result::Result<(), String> {
            match cs {
                CsExpr::Surface {
                    id,
                    facet,
                    positive,
                } => self.surf(*id, *facet, *positive, neg, parent),
                CsExpr::Not(inner) => self.node(inner, !neg, parent),
                CsExpr::Complement(cid) => {
                    if self.stack.contains(cid) {
                        return Err(format!("cyclic complement through cell {cid}"));
                    }
                    let c = self
                        .cells
                        .get(cid)
                        .ok_or_else(|| format!("#{cid}: cell {cid} is not defined"))?;
                    let saved = self.tr;
                    self.tr = match (c.trcl, saved) {
                        (Some(n), Some(cur)) => Some(n.compose(&cur)),
                        (n, cur) => n.or(cur),
                    };
                    self.stack.push(*cid);
                    let res = self.node(&c.expr, !neg, parent);
                    self.stack.pop();
                    self.tr = saved;
                    res
                }
                CsExpr::And(kids) => self.group(kids, neg, parent, false),
                CsExpr::Or(kids) => self.group(kids, neg, parent, true),
                CsExpr::All => {
                    // Empty AND node evaluates to `true` everywhere (every child is true).
                    // Or empty OR evaluates to `false` when complemented.
                    let is_or = neg;
                    if parent == Some(is_or) {
                        return Ok(());
                    }
                    let head = self.out.len();
                    self.out
                        .push(expr::NODE | if is_or { expr::OR } else { 0 } | 1);
                    self.out.push(expr::NO_BOX);
                    let _ = head;
                    Ok(())
                }
            }
        }

        fn group(
            &mut self,
            kids: &[CsExpr],
            neg: bool,
            parent: Option<bool>,
            or: bool,
        ) -> std::result::Result<(), String> {
            let is_or = or != neg;
            if kids.len() == 1 {
                return self.node(&kids[0], neg, parent);
            }
            if parent == Some(is_or) {
                for k in kids {
                    self.node(k, neg, parent)?;
                }
                return Ok(());
            }
            let head = self.out.len();
            self.out.push(0);
            self.out.push(expr::NO_BOX);
            for k in kids {
                self.node(k, neg, Some(is_or))?;
            }
            let len = self.out.len() - head - 1;
            if len > expr::MASK as usize {
                return Err("geometry expression too large".into());
            }
            self.out[head] = expr::NODE | if is_or { expr::OR } else { 0 } | len as u32;
            Ok(())
        }

        fn surf(
            &mut self,
            id: i64,
            facet: Option<u8>,
            positive: bool,
            neg: bool,
            parent: Option<bool>,
        ) -> std::result::Result<(), String> {
            let slot = self
                .surfs
                .get(&id)
                .ok_or_else(|| format!("surface {id} is not defined"))?
                .clone()?;
            let want_pos = positive != neg;
            match (slot, facet) {
                (SurfSlot::Single(i), None) => self.leaf(i, want_pos),
                (SurfSlot::Single(_), Some(f)) => {
                    return Err(format!("surface {id} is not a macrobody (facet {f})"))
                }
                (SurfSlot::Macro { first, count }, Some(f)) => {
                    if f == 0 || f > count {
                        return Err(format!("macrobody {id} has no facet {f}"));
                    }
                    self.leaf(first + f as u32 - 1, want_pos);
                }
                (SurfSlot::Macro { first, count }, None) => {
                    let is_or = want_pos;
                    if count == 1 {
                        self.leaf(first, want_pos);
                    } else if parent == Some(is_or) {
                        for i in 0..count as u32 {
                            self.leaf(first + i, want_pos);
                        }
                    } else {
                        let head = self.out.len();
                        self.out.push(0);
                        self.out.push(expr::NO_BOX);
                        for i in 0..count as u32 {
                            self.leaf(first + i, want_pos);
                        }
                        let len = self.out.len() - head - 1;
                        self.out[head] = expr::NODE | if is_or { expr::OR } else { 0 } | len as u32;
                    }
                }
            }
            Ok(())
        }

        fn leaf(&mut self, surface: u32, want_pos: bool) {
            if let Some(t) = self.tr {
                self.pending.push((self.out.len(), t));
            }
            self.out
                .push(surface | if want_pos { expr::POS } else { 0 });
        }
    }

    Lower {
        surfs,
        cells,
        out,
        stack: Vec::new(),
        tr,
        pending,
    }
    .node(cs, false, None)
}

fn default_material_spec(name: &str) -> (Vec<(String, f64)>, f64) {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("void") || lower.contains("vacuum") {
        return (Vec::new(), 0.0);
    }
    if lower.contains("water") || lower.contains("h2o") {
        return (
            vec![("1001.80c".into(), 2.0), ("8016.80c".into(), 1.0)],
            1.0,
        );
    }
    if lower.contains("steel") || lower.contains("ss316") || lower.contains("iron") || lower == "fe"
    {
        return (
            vec![
                ("26000.80c".into(), -0.70),
                ("24000.80c".into(), -0.18),
                ("28000.80c".into(), -0.12),
            ],
            7.85,
        );
    }
    if lower.contains("copper") || lower == "cu" {
        return (vec![("29000.80c".into(), 1.0)], 8.96);
    }
    if lower.contains("tungsten") || lower == "w" {
        return (vec![("74000.80c".into(), 1.0)], 19.3);
    }
    if lower.contains("concrete") {
        return (
            vec![
                ("1001.80c".into(), -0.01),
                ("8016.80c".into(), -0.53),
                ("14000.80c".into(), -0.34),
                ("20000.80c".into(), -0.12),
            ],
            2.3,
        );
    }
    if lower.contains("lead") || lower == "pb" {
        return (vec![("82000.80c".into(), 1.0)], 11.34);
    }
    if lower.contains("graphite") || lower.contains("carbon") || lower == "c" {
        return (vec![("6000.80c".into(), 1.0)], 1.75);
    }
    if lower.contains("beryllium") || lower == "be" {
        return (vec![("4009.80c".into(), 1.0)], 1.85);
    }
    if lower.contains("alumin") || lower == "al" {
        return (vec![("13027.80c".into(), 1.0)], 2.70);
    }
    if lower.contains("uo2") || lower.contains("fuel") {
        return (
            vec![("92235.80c".into(), 0.05), ("92238.80c".into(), 0.95)],
            10.5,
        );
    }
    if lower.contains("air") {
        return (
            vec![("7014.80c".into(), 0.78), ("8016.80c".into(), 0.22)],
            0.0012,
        );
    }
    // Generic solid fallback
    (vec![("26000.80c".into(), 1.0)], 7.8)
}

/// Convert a parsed [`llevant_cad::CadModel`] (DAGMC `.h5m`, STL, or OBJ)
/// into a [`ModelBuilder`] plus non-fatal watertightness/material warnings.
pub fn cad_model_to_builder(
    cad: &llevant_cad::CadModel,
    weld_tol: f64,
) -> Result<(ModelBuilder, Vec<String>)> {
    let format = match cad.format {
        llevant_cad::CadFormat::DagmcH5m => SourceFormat::Dagmc,
        llevant_cad::CadFormat::Stl | llevant_cad::CadFormat::Obj => SourceFormat::Cad,
    };
    let mut builder = ModelBuilder::new().with_source_format(format);
    let mut warnings = cad.warnings.clone();

    let mut next_surf_id: i64 = 1;
    let mut next_mat_id: i64 = 1;
    let mut mat_map: FxHashMap<(String, u64), i64> = FxHashMap::default();
    let mut live_surf_ids: Vec<i64> = Vec::new();
    let mut grave_surf_ids: Vec<i64> = Vec::new();
    let mut live_bbox = Aabb::EMPTY;
    let mut total_bbox = Aabb::EMPTY;
    let mut max_cell_id: i64 = 0;

    for vol in &cad.volumes {
        let (mesh, wt) = crate::mesh::MeshSolid::from_triangles_welded(
            &vol.mesh.vertices,
            &vol.mesh.triangles,
            weld_tol,
        )
        .map_err(|e| Error::Invalid(format!("CAD volume {}: {e}", vol.id)))?;
        if !wt.is_watertight {
            warnings.push(format!(
                "CAD volume {} (`{}`) is not watertight ({} boundary edges, {} non-manifold edges)",
                vol.id, vol.name, wt.boundary_edges, wt.non_manifold_edges
            ));
        }

        let sid = next_surf_id;
        next_surf_id += 1;
        let mbox = mesh.bbox;
        total_bbox = total_bbox.union(&mbox);

        let mut surf = BuilderSurface::mesh(sid, mesh);
        if let Some(ref bnd) = vol.boundary {
            match bnd.as_str() {
                "reflective" => surf = surf.with_boundary(SurfaceBoundary::Reflective),
                "white" => surf = surf.with_boundary(SurfaceBoundary::White),
                "vacuum" => surf = surf.with_boundary(SurfaceBoundary::Vacuum),
                _ => {}
            }
        }
        builder.add_surface(surf);

        let cid = if vol.id > 0 && vol.id > max_cell_id {
            vol.id
        } else {
            max_cell_id + 1
        };
        max_cell_id = max_cell_id.max(cid);

        if vol.is_graveyard {
            grave_surf_ids.push(sid);
            builder.add_cell(BuilderCell::new(cid, CsExpr::neg(sid)).with_imp_zero(true));
        } else {
            live_bbox = live_bbox.union(&mbox);
            live_surf_ids.push(sid);
            let mat_label = vol.material_name.as_deref().unwrap_or("");
            let (comps, def_rho) = default_material_spec(mat_label);
            let rho = vol.density_g_cm3.unwrap_or(def_rho);
            if comps.is_empty() || rho == 0.0 {
                builder.add_cell(BuilderCell::new(cid, CsExpr::neg(sid)));
            } else {
                let key = (mat_label.to_ascii_lowercase(), rho.to_bits());
                let mid = if let Some(&existing) = mat_map.get(&key) {
                    existing
                } else {
                    let chosen = vol.material_id.unwrap_or_else(|| {
                        let id = next_mat_id;
                        next_mat_id += 1;
                        id
                    });
                    next_mat_id = next_mat_id.max(chosen + 1);
                    mat_map.insert(key, chosen);
                    builder.add_material(BuilderMaterial::new(chosen, comps));
                    chosen
                };
                builder.add_cell(BuilderCell::new(cid, CsExpr::neg(sid)).with_material(mid, rho));
            }
        }
    }

    if total_bbox.is_empty() {
        return Err(Error::Invalid(
            "CAD model contains no finite geometry".into(),
        ));
    }

    // Partition exterior void + outer graveyard cleanly around all solid + graveyard surfaces.
    let mut env_box = if !live_bbox.is_empty() {
        live_bbox
    } else {
        total_bbox
    };
    let span = (env_box.hi[0] - env_box.lo[0])
        .max(env_box.hi[1] - env_box.lo[1])
        .max(env_box.hi[2] - env_box.lo[2])
        .max(1.0);
    let pad = (0.05 * span).max(0.1);
    env_box = Aabb {
        lo: [
            env_box.lo[0] - pad,
            env_box.lo[1] - pad,
            env_box.lo[2] - pad,
        ],
        hi: [
            env_box.hi[0] + pad,
            env_box.hi[1] + pad,
            env_box.hi[2] + pad,
        ],
    };

    let outer_sid = next_surf_id;
    builder.add_surface(BuilderSurface::box_aabb(outer_sid, env_box.lo, env_box.hi));

    let mut outside_terms: Vec<CsExpr> = live_surf_ids
        .iter()
        .chain(grave_surf_ids.iter())
        .map(|&s| CsExpr::pos(s))
        .collect();

    if !outside_terms.is_empty() {
        let mut void_terms = Vec::with_capacity(outside_terms.len() + 1);
        void_terms.push(CsExpr::neg(outer_sid));
        void_terms.extend(outside_terms.iter().cloned());
        let void_cid = max_cell_id + 1;
        builder.add_cell(BuilderCell::new(void_cid, CsExpr::And(void_terms)));

        outside_terms.insert(0, CsExpr::pos(outer_sid));
        let ext_cid = void_cid + 1;
        builder.add_cell(BuilderCell::new(ext_cid, CsExpr::And(outside_terms)).with_imp_zero(true));
    }

    Ok((builder, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Line, Scope, Status, VolumeGrid};

    #[test]
    fn builder_compiles_multi_universe_model_with_metadata() {
        let mut b = ModelBuilder::new().with_source_format(SourceFormat::OpenMc);
        b.add_surface(BuilderSurface::sphere(1, [0.0, 0.0, 0.0], 2.0));
        b.add_surface(
            BuilderSurface::box_aabb(2, [-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])
                .with_boundary(SurfaceBoundary::Reflective),
        );
        b.add_material(
            BuilderMaterial::new(1, vec![("1001.80c".into(), 2.0), ("8016.80c".into(), 1.0)])
                .with_sab(vec!["lwtr".into()]),
        );

        // Universe 1: sphere (mat 1 at 1.0 g/cm3, 300 K) inside all-else void
        b.add_cell(
            BuilderCell::new(10, CsExpr::neg(1))
                .with_universe(1)
                .with_material(1, 1.0)
                .with_temperature_k(293.6),
        );
        b.add_cell(BuilderCell::new(11, CsExpr::pos(1)).with_universe(1));

        // Universe 0: box filled with universe 1 placed at (+3, 0, 0) in parent
        // (parent -> local is p - 3), plus graveyard outside
        b.add_cell(
            BuilderCell::new(1, CsExpr::neg(2)).with_fill(BuilderFill::Universe {
                universe: 1,
                transform: Some(Affine::translation([-3.0, 0.0, 0.0])),
            }),
        );
        b.add_cell(BuilderCell::new(9, CsExpr::pos(2)).with_imp_zero(true));

        let m = b.build(&Options::default()).unwrap();
        assert_eq!(m.source_format(), SourceFormat::OpenMc);
        assert_eq!(m.surface_boundary(2), Some(SurfaceBoundary::Reflective));
        assert_eq!(m.material_sab(1), Some(&["lwtr".to_owned()][..]));
        assert!(m.diagnostics().is_empty(), "{:?}", m.diagnostics());

        // Inside translated sphere at (3, 0, 0) -> cell 10 (mat 1, 293.6 K)
        let lbl = m.classify_point([3.0, 0.0, 0.0]);
        assert_eq!(lbl.status, Status::Inside);
        let c_idx = lbl.cell().unwrap();
        assert_eq!(m.cell(c_idx).id, 10);
        assert_eq!(m.cell(c_idx).material, 1);
        assert_eq!(m.cell(c_idx).temperature_k, Some(293.6));

        // Graveyard outside (-12, 0, 0) -> cell 9
        let g = m.classify_point([-12.0, 0.0, 0.0]);
        assert_eq!(g.status, Status::Inside);
        assert_eq!(m.cell(g.cell().unwrap()).id, 9);

        // Trace across x axis
        let segs = m
            .trace_line(&Line::between([-5.0, 0.0, 0.0], [8.0, 0.0, 0.0]))
            .unwrap();
        assert!(segs.len() >= 3);

        // Volume check
        let region = m.extent(Scope::Problem, 64);
        let vols = m.volumes(&VolumeGrid::new(region, 1.0), None).unwrap();
        assert!(vols.problems().is_empty());
    }
}
