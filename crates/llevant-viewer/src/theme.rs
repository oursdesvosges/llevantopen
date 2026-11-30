//! The viewer's look: fonts, curated zero-cost dark and light themes
//! (`Midnight Slate`, `Daylight Studio`, `Nordic Arctic`, `Warm Graphite`,
//! `High Contrast`, plus `System`), overlays, and the house widgets panels
//! and overlays are built from.
//!
//! Fonts (bundled in `assets/`, see the licence files there): IBM Plex Sans
//! for the interface, IBM Plex Mono for numbers and data (coordinates,
//! labels, the status bar), and the Lucide icon font ([`crate::icons`]).

use std::sync::Arc;

use egui::{Color32, FontFamily, FontId, Pos2, Stroke, TextStyle, Theme, ThemePreference};

/// Curated viewer themes. Every preset maps to a compile-time `const Palette`
/// applied only on startup or when switched, with zero per-frame cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ThemePreset {
    #[default]
    Midnight,
    Daylight,
    Nordic,
    WarmGraphite,
    HighContrast,
    System,
}

impl ThemePreset {
    pub const ALL: [ThemePreset; 6] = [
        ThemePreset::Midnight,
        ThemePreset::Daylight,
        ThemePreset::Nordic,
        ThemePreset::WarmGraphite,
        ThemePreset::HighContrast,
        ThemePreset::System,
    ];

    pub fn id(self) -> &'static str {
        match self {
            ThemePreset::Midnight => "dark",
            ThemePreset::Daylight => "light",
            ThemePreset::Nordic => "nordic",
            ThemePreset::WarmGraphite => "graphite",
            ThemePreset::HighContrast => "contrast",
            ThemePreset::System => "system",
        }
    }

    pub fn parse(s: &str) -> ThemePreset {
        match s.trim().to_ascii_lowercase().as_str() {
            "light" | "daylight" => ThemePreset::Daylight,
            "nordic" | "nord" => ThemePreset::Nordic,
            "graphite" | "warm" | "warm-graphite" => ThemePreset::WarmGraphite,
            "contrast" | "high-contrast" | "hc" => ThemePreset::HighContrast,
            "system" => ThemePreset::System,
            _ => ThemePreset::Midnight,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ThemePreset::Midnight => "Midnight Slate",
            ThemePreset::Daylight => "Daylight Studio",
            ThemePreset::Nordic => "Nordic Arctic",
            ThemePreset::WarmGraphite => "Warm Graphite",
            ThemePreset::HighContrast => "High Contrast",
            ThemePreset::System => "System",
        }
    }

    pub fn preference(self) -> ThemePreference {
        match self {
            ThemePreset::Daylight => ThemePreference::Light,
            ThemePreset::System => ThemePreference::System,
            ThemePreset::Midnight
            | ThemePreset::Nordic
            | ThemePreset::WarmGraphite
            | ThemePreset::HighContrast => ThemePreference::Dark,
        }
    }

    pub fn preview_palette(self) -> &'static Palette {
        match self {
            ThemePreset::Midnight | ThemePreset::System => &DARK,
            ThemePreset::Daylight => &LIGHT,
            ThemePreset::Nordic => &NORDIC,
            ThemePreset::WarmGraphite => &WARM_GRAPHITE,
            ThemePreset::HighContrast => &HIGH_CONTRAST,
        }
    }
}

/// The colours of one theme.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    /// Behind everything: text fields, the window's edges.
    pub base: Color32,
    pub panel: Color32,
    /// Buttons and other widgets at rest.
    pub raised: Color32,
    pub hover: Color32,
    pub pressed: Color32,
    pub border: Color32,
    pub text: Color32,
    pub text_weak: Color32,
    /// Accent: what is active or chosen in the interface.
    pub accent: Color32,
    /// Text on the accent.
    pub on_accent: Color32,
    /// Icons of section headers (the accent where it reads well).
    pub icon: Color32,
    /// Links and information.
    pub info: Color32,
    pub warning: Color32,
    pub error: Color32,
    /// Behind the views where nothing is hit (flat colours; realistic ones
    /// have their own sky).
    pub view: [u8; 3],
}

/// Midnight Slate (default dark theme).
pub const DARK: Palette = Palette {
    base: Color32::from_rgb(16, 19, 26),
    panel: Color32::from_rgb(24, 28, 38),
    raised: Color32::from_rgb(34, 40, 54),
    hover: Color32::from_rgb(45, 53, 71),
    pressed: Color32::from_rgb(55, 65, 86),
    border: Color32::from_rgb(52, 62, 82),
    text: Color32::from_rgb(234, 238, 245),
    text_weak: Color32::from_rgb(148, 160, 180),
    accent: Color32::from_rgb(56, 189, 248),
    on_accent: Color32::from_rgb(8, 18, 28),
    icon: Color32::from_rgb(86, 196, 248),
    info: Color32::from_rgb(96, 185, 255),
    warning: Color32::from_rgb(251, 191, 36),
    error: Color32::from_rgb(248, 113, 113),
    view: [28, 32, 42],
};

/// Daylight Studio (default light theme).
pub const LIGHT: Palette = Palette {
    base: Color32::from_rgb(255, 255, 255),
    panel: Color32::from_rgb(245, 247, 250),
    raised: Color32::from_rgb(233, 237, 243),
    hover: Color32::from_rgb(221, 227, 236),
    pressed: Color32::from_rgb(206, 214, 226),
    border: Color32::from_rgb(206, 213, 224),
    text: Color32::from_rgb(20, 24, 32),
    text_weak: Color32::from_rgb(96, 106, 122),
    accent: Color32::from_rgb(2, 132, 199),
    on_accent: Color32::from_rgb(255, 255, 255),
    icon: Color32::from_rgb(2, 132, 199),
    info: Color32::from_rgb(3, 105, 161),
    warning: Color32::from_rgb(180, 83, 9),
    error: Color32::from_rgb(220, 38, 38),
    view: [229, 233, 240],
};

/// Nordic Arctic slate with frost cyan accent.
pub const NORDIC: Palette = Palette {
    base: Color32::from_rgb(36, 41, 51),
    panel: Color32::from_rgb(46, 52, 64),
    raised: Color32::from_rgb(59, 66, 82),
    hover: Color32::from_rgb(67, 76, 94),
    pressed: Color32::from_rgb(76, 86, 106),
    border: Color32::from_rgb(72, 82, 102),
    text: Color32::from_rgb(236, 239, 244),
    text_weak: Color32::from_rgb(165, 177, 196),
    accent: Color32::from_rgb(136, 192, 208),
    on_accent: Color32::from_rgb(30, 36, 46),
    icon: Color32::from_rgb(129, 161, 193),
    info: Color32::from_rgb(136, 192, 208),
    warning: Color32::from_rgb(235, 203, 139),
    error: Color32::from_rgb(191, 97, 106),
    view: [42, 48, 60],
};

/// Warm Graphite with amber accents for low-glare long sessions.
pub const WARM_GRAPHITE: Palette = Palette {
    base: Color32::from_rgb(23, 21, 20),
    panel: Color32::from_rgb(33, 30, 28),
    raised: Color32::from_rgb(46, 42, 39),
    hover: Color32::from_rgb(59, 54, 50),
    pressed: Color32::from_rgb(72, 66, 61),
    border: Color32::from_rgb(66, 60, 55),
    text: Color32::from_rgb(240, 234, 226),
    text_weak: Color32::from_rgb(168, 158, 146),
    accent: Color32::from_rgb(245, 158, 11),
    on_accent: Color32::from_rgb(26, 18, 8),
    icon: Color32::from_rgb(251, 191, 36),
    info: Color32::from_rgb(125, 186, 245),
    warning: Color32::from_rgb(251, 191, 36),
    error: Color32::from_rgb(244, 114, 114),
    view: [35, 32, 30],
};

/// High-contrast accessibility theme.
pub const HIGH_CONTRAST: Palette = Palette {
    base: Color32::from_rgb(6, 8, 12),
    panel: Color32::from_rgb(14, 18, 26),
    raised: Color32::from_rgb(26, 33, 46),
    hover: Color32::from_rgb(38, 48, 66),
    pressed: Color32::from_rgb(52, 65, 88),
    border: Color32::from_rgb(122, 142, 174),
    text: Color32::from_rgb(252, 253, 255),
    text_weak: Color32::from_rgb(196, 206, 224),
    accent: Color32::from_rgb(56, 220, 255),
    on_accent: Color32::from_rgb(4, 8, 14),
    icon: Color32::from_rgb(96, 228, 255),
    info: Color32::from_rgb(115, 210, 255),
    warning: Color32::from_rgb(255, 212, 59),
    error: Color32::from_rgb(255, 112, 112),
    view: [18, 22, 30],
};

fn preset_id() -> egui::Id {
    egui::Id::new("llevant_theme_preset")
}

/// The active preset remembered on this egui context, if explicitly set.
fn stored_preset(ctx: &egui::Context) -> Option<ThemePreset> {
    ctx.data(|d| d.get_temp::<ThemePreset>(preset_id()))
}

/// The active preset remembered on this egui context.
pub fn current_preset(ctx: &egui::Context) -> ThemePreset {
    stored_preset(ctx).unwrap_or_default()
}

/// The palette of the theme shown.
pub fn palette(ctx: &egui::Context) -> &'static Palette {
    match stored_preset(ctx) {
        None | Some(ThemePreset::System) => match ctx.theme() {
            Theme::Dark => &DARK,
            Theme::Light => &LIGHT,
        },
        Some(ThemePreset::Midnight) => &DARK,
        Some(ThemePreset::Daylight) => &LIGHT,
        Some(ThemePreset::Nordic) => &NORDIC,
        Some(ThemePreset::WarmGraphite) => &WARM_GRAPHITE,
        Some(ThemePreset::HighContrast) => &HIGH_CONTRAST,
    }
}

/// Paint a compact 3-tone swatch pill (`base | panel | accent`) for theme pickers.
pub fn swatch(ui: &mut egui::Ui, p: &Palette) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(24.0, 12.0), egui::Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter_at(rect);
    let w = rect.width() / 3.0;
    painter.rect_filled(
        egui::Rect::from_min_max(rect.min, egui::pos2(rect.left() + w, rect.bottom())),
        egui::CornerRadius {
            nw: 3,
            sw: 3,
            ne: 0,
            se: 0,
        },
        p.base,
    );
    painter.rect_filled(
        egui::Rect::from_min_max(
            egui::pos2(rect.left() + w, rect.top()),
            egui::pos2(rect.left() + 2.0 * w, rect.bottom()),
        ),
        0,
        p.panel,
    );
    painter.rect_filled(
        egui::Rect::from_min_max(egui::pos2(rect.left() + 2.0 * w, rect.top()), rect.max),
        egui::CornerRadius {
            nw: 0,
            sw: 0,
            ne: 3,
            se: 3,
        },
        p.accent,
    );
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(3),
        Stroke::new(1.0, p.border),
        egui::StrokeKind::Inside,
    );
}

/// The selection and the picked point, in the views (and where the
/// interface names them).
pub const SELECTION: Color32 = Color32::from_rgb(255, 199, 44);
/// The point Alt+drag orbits about.
pub const PIVOT: Color32 = Color32::from_rgb(90, 165, 255);
/// Pins and their banners.
pub const PIN: Color32 = Color32::from_rgb(32, 201, 170);
/// Surfaces marked on the slice (a cell's, while its geometry is edited):
/// the blue surface numbers have in cards.
pub const MARKED_SURFACE: Color32 = Color32::from_rgb(96, 160, 240);
/// The cell as edited, drawn on the slice before it is applied.
pub const EDITED_CELL: Color32 = Color32::from_rgb(240, 150, 60);
/// FMESH meshes (in Tally), but the one selected.
pub const MESH: Color32 = Color32::from_rgb(236, 96, 210);
/// Gaps named or marked over the views (their pattern in images is black
/// and grey, `llevant_render::colours::marked`).
pub const GAP_MARK: Color32 = Color32::from_rgb(120, 160, 255);
/// Overlaps and other problems named or marked over the views.
pub const PROBLEM_MARK: Color32 = Color32::from_rgb(255, 80, 200);
/// Under overlay lines, so that they show on cells of any colour.
const HALO: Color32 = Color32::from_rgba_premultiplied(5, 12, 24, 200);
/// Overlays behind the slice plane, or otherwise not quite there.
pub const FADED: f32 = 0.35;

/// The family of the semibold interface font (headings, strong text).
pub fn strong_family() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// Text in the data font (coordinates, numbers, labels of cells).
pub fn data(text: impl Into<String>) -> egui::RichText {
    egui::RichText::new(text).monospace()
}

/// Fonts, text sizes, spacing and both palettes, for the whole window.
pub fn apply(ctx: &egui::Context) {
    install_fonts(ctx);
    apply_preset(ctx, ThemePreset::Midnight);
}

/// Apply a curated [`ThemePreset`] to `ctx`. Runs only when changed — zero per-frame cost.
pub fn apply_preset(ctx: &egui::Context, preset: ThemePreset) {
    ctx.data_mut(|d| d.insert_temp(preset_id(), preset));
    match preset {
        ThemePreset::Daylight | ThemePreset::System => {
            ctx.style_mut_of(Theme::Dark, |s| style(s, &DARK, true));
            ctx.style_mut_of(Theme::Light, |s| style(s, &LIGHT, false));
        }
        ThemePreset::Midnight
        | ThemePreset::Nordic
        | ThemePreset::WarmGraphite
        | ThemePreset::HighContrast => {
            let p = preset.preview_palette();
            ctx.style_mut_of(Theme::Dark, |s| style(s, p, true));
            ctx.style_mut_of(Theme::Light, |s| style(s, &LIGHT, false));
        }
    }
    ctx.set_theme(preset.preference());
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let mut add = |name: &str, bytes: &'static [u8], tweak: egui::FontTweak| {
        let mut data = egui::FontData::from_static(bytes);
        data.tweak = tweak;
        fonts.font_data.insert(name.into(), Arc::new(data));
    };
    add(
        "plex-sans",
        include_bytes!("../assets/IBMPlexSans-Regular.ttf"),
        Default::default(),
    );
    add(
        "plex-sans-semibold",
        include_bytes!("../assets/IBMPlexSans-SemiBold.ttf"),
        Default::default(),
    );
    add(
        "plex-mono",
        llevant_render::legend::MONO_FONT,
        Default::default(),
    );
    // Icons a little larger than the text, centred on it.
    add(
        "lucide",
        include_bytes!("../assets/lucide.ttf"),
        egui::FontTweak {
            scale: 1.05,
            y_offset_factor: 0.08,
            ..Default::default()
        },
    );
    // Each family: its font, the icons, then egui's own fonts (symbols,
    // emoji) for anything else.
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    let family = |first: &str| {
        let mut v = vec![first.to_string(), "lucide".to_string()];
        v.extend(fallback.iter().cloned());
        v
    };
    fonts
        .families
        .insert(FontFamily::Proportional, family("plex-sans"));
    fonts
        .families
        .insert(FontFamily::Monospace, family("plex-mono"));
    fonts
        .families
        .insert(strong_family(), family("plex-sans-semibold"));
    ctx.set_fonts(fonts);
}

fn style(s: &mut egui::Style, p: &Palette, dark: bool) {
    s.text_styles = [
        (TextStyle::Small, FontId::proportional(11.0)),
        (TextStyle::Body, FontId::proportional(13.5)),
        (TextStyle::Button, FontId::proportional(13.5)),
        (TextStyle::Heading, FontId::new(17.0, strong_family())),
        (TextStyle::Monospace, FontId::monospace(12.5)),
    ]
    .into();
    s.spacing.item_spacing = egui::vec2(6.0, 5.0);
    s.spacing.button_padding = egui::vec2(7.0, 3.0);
    s.spacing.slider_width = 130.0;
    s.spacing.interact_size.y = 22.0;

    let v = &mut s.visuals;
    *v = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let r = egui::CornerRadius::same(5);
    v.panel_fill = p.panel;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1.0, p.border);
    v.extreme_bg_color = p.base;
    v.faint_bg_color = p.raised;
    v.code_bg_color = p.raised;
    v.hyperlink_color = p.info;
    v.warn_fg_color = p.warning;
    v.error_fg_color = p.error;
    v.selection.bg_fill = p.accent;
    v.selection.stroke = Stroke::new(1.0, p.on_accent);
    v.text_cursor.stroke = Stroke::new(2.0, p.accent);
    v.slider_trailing_fill = true;
    v.window_corner_radius = egui::CornerRadius::same(7);
    v.menu_corner_radius = egui::CornerRadius::same(7);

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.panel;
    w.noninteractive.weak_bg_fill = p.panel;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    for (wv, fill) in [
        (&mut w.inactive, p.raised),
        (&mut w.hovered, p.hover),
        (&mut w.active, p.pressed),
        (&mut w.open, p.raised),
    ] {
        wv.bg_fill = fill;
        wv.weak_bg_fill = fill;
        wv.corner_radius = r;
        wv.fg_stroke = Stroke::new(1.5, p.text);
        wv.bg_stroke = Stroke::new(1.0, p.border);
    }
    w.hovered.bg_stroke = Stroke::new(1.2, p.accent.gamma_multiply(0.75));
    w.active.bg_stroke = Stroke::new(1.2, p.accent);
    w.noninteractive.corner_radius = r;
}

/// A titled group of settings with its icon, open at first; its state is
/// kept by egui.
/// Give a widget (a text field, say) a name for screen readers and tests.
pub fn name(r: &egui::Response, name: &str) {
    let enabled = r.enabled();
    r.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::TextEdit, enabled, name));
}

pub fn section<R>(
    ui: &mut egui::Ui,
    icon: &str,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> Option<R> {
    let accent = palette(ui.ctx()).icon;
    let mut job = egui::text::LayoutJob::default();
    let font = FontId::new(13.5, strong_family());
    job.append(
        &format!("{icon}  "),
        0.0,
        egui::TextFormat::simple(font.clone(), accent),
    );
    job.append(
        title,
        0.0,
        egui::TextFormat::simple(font, ui.visuals().text_color()),
    );
    egui::CollapsingHeader::new(job)
        .id_salt(title)
        .default_open(true)
        .show(ui, add_contents)
        .body_returned
}

/// A button opening a popup of settings, which stays open while they are
/// changed in it (a menu closes on any click) until a click outside it or
/// Esc.
pub fn settings_button(
    ui: &mut egui::Ui,
    text: impl Into<egui::WidgetText>,
    content: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let config = egui::containers::menu::MenuConfig::new()
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
    egui::containers::menu::MenuButton::new(text.into())
        .config(config)
        .ui(ui, content)
        .0
}

/// A row of choices, one of them `current`; true if it changed.
pub fn choice<T: PartialEq + Copy>(
    ui: &mut egui::Ui,
    current: &mut T,
    options: &[(T, &str)],
) -> bool {
    let mut changed = false;
    // Wrapped, so that a narrow panel shows every choice.
    ui.horizontal_wrapped(|ui| {
        for &(v, name) in options {
            changed |= ui.selectable_value(current, v, name).changed();
        }
    });
    changed
}

/// A marker at `pos`: a ring with a dot, or a cross-hair ring, over a dark
/// halo.
pub fn marker(painter: &egui::Painter, pos: Pos2, colour: Color32, cross: bool) {
    let halo = Stroke::new(4.0, HALO.gamma_multiply(colour.a() as f32 / 255.0));
    let stroke = Stroke::new(1.8, colour);
    for s in [halo, stroke] {
        painter.circle_stroke(pos, 6.0, s);
        if cross {
            painter.hline(pos.x - 11.0..=pos.x - 6.0, pos.y, s);
            painter.hline(pos.x + 6.0..=pos.x + 11.0, pos.y, s);
            painter.vline(pos.x, pos.y - 11.0..=pos.y - 6.0, s);
            painter.vline(pos.x, pos.y + 6.0..=pos.y + 11.0, s);
        }
    }
    if !cross {
        painter.circle_filled(pos, 2.5, colour);
    }
}

/// A floating label for the point at `anchor`: a box up and to the right
/// (left near the right edge of `clip`, below near its top), joined to the
/// point by a leader line, with a `title` in the interface font over `lines`
/// in the data font; `colour` marks its border and left edge. The rectangle
/// it covers.
pub fn banner(
    painter: &egui::Painter,
    clip: egui::Rect,
    anchor: Pos2,
    colour: Color32,
    title: &str,
    lines: &[String],
) -> egui::Rect {
    let p = palette(painter.ctx());
    let title = painter.layout_no_wrap(
        title.to_string(),
        FontId::new(12.5, strong_family()),
        p.text,
    );
    let body: Vec<_> = lines
        .iter()
        .map(|l| painter.layout_no_wrap(l.clone(), FontId::monospace(11.5), p.text))
        .collect();
    let pad = egui::vec2(7.0, 4.0);
    let width = body
        .iter()
        .map(|g| g.size().x)
        .fold(title.size().x, f32::max);
    let height = title.size().y + body.iter().map(|g| g.size().y).sum::<f32>();
    // Room for the strip on the left.
    let size = egui::vec2(width + 2.0, height) + 2.0 * pad;
    let mut min = anchor + egui::vec2(16.0, -16.0 - size.y);
    if min.x + size.x > clip.max.x {
        min.x = anchor.x - 16.0 - size.x;
    }
    if min.y < clip.min.y {
        min.y = anchor.y + 16.0;
    }
    let rect = egui::Rect::from_min_size(min, size);
    let corner = Pos2::new(
        if rect.min.x > anchor.x {
            rect.min.x
        } else {
            rect.max.x
        },
        if rect.max.y < anchor.y {
            rect.max.y
        } else {
            rect.min.y
        },
    );
    painter.line_segment([anchor, corner], Stroke::new(3.0, HALO));
    painter.line_segment([anchor, corner], Stroke::new(1.2, colour));
    painter.rect(
        rect,
        egui::CornerRadius::same(4),
        p.panel.gamma_multiply(0.94),
        Stroke::new(1.0, colour),
        egui::StrokeKind::Inside,
    );
    painter.rect_filled(
        egui::Rect::from_min_size(rect.min, egui::vec2(3.0, rect.height())),
        egui::CornerRadius {
            nw: 4,
            sw: 4,
            ne: 0,
            se: 0,
        },
        colour,
    );
    let mut at = rect.min + pad + egui::vec2(2.0, 0.0);
    let th = title.size().y;
    painter.galley(at, title, p.text);
    at.y += th;
    for g in body {
        let h = g.size().y;
        painter.galley(at, g, p.text);
        at.y += h;
    }
    rect
}

/// A progress bar `width` across, `fraction` of it filled with the accent,
/// `text` centred on it. The text is drawn twice, clipped at the end of
/// the fill: on the accent in its own colour, elsewhere in the text's, so
/// that it reads at any fraction (egui's bar draws it in the accent's text
/// colour throughout, unreadable on the empty part).
pub fn progress_bar(ui: &mut egui::Ui, fraction: f32, width: f32, text: &str) -> egui::Response {
    let p = palette(ui.ctx());
    let h = ui.spacing().interact_size.y.max(18.0);
    let (rect, r) = ui.allocate_exact_size(egui::vec2(width, h), egui::Sense::hover());
    let fraction = fraction.clamp(0.0, 1.0);
    r.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::ProgressIndicator, ui.is_enabled(), text)
    });
    if !ui.is_rect_visible(rect) {
        return r;
    }
    let painter = ui.painter_at(rect);
    let radius = h / 2.0;
    painter.rect_filled(rect, radius, p.base);
    let split = rect.left() + rect.width() * fraction;
    if fraction > 0.0 {
        let fill = egui::Rect::from_min_max(
            rect.min,
            egui::pos2(split.max(rect.left() + h), rect.bottom()),
        );
        painter.rect_filled(fill, radius, p.accent);
    }
    let galley = painter.layout_no_wrap(
        text.to_string(),
        TextStyle::Body.resolve(ui.style()),
        Color32::PLACEHOLDER,
    );
    let at = rect.center() - galley.size() / 2.0;
    let (done, rest) = (
        egui::Rect::from_min_max(rect.min, egui::pos2(split, rect.bottom())),
        egui::Rect::from_min_max(egui::pos2(split, rect.top()), rect.max),
    );
    painter
        .with_clip_rect(rest)
        .galley(at, galley.clone(), p.text);
    painter.with_clip_rect(done).galley(at, galley, p.on_accent);
    r
}

/// A small tag of `text` at `pos` (its bottom left): `colour` on a dark
/// plate.
pub fn tag(painter: &egui::Painter, pos: Pos2, colour: Color32, text: &str) {
    let galley = painter.layout_no_wrap(text.to_string(), egui::FontId::monospace(11.0), colour);
    let r = egui::Rect::from_min_size(pos - egui::vec2(0.0, galley.size().y), galley.size())
        .expand2(egui::vec2(3.0, 1.0));
    painter.rect_filled(r, 3.0, Color32::from_black_alpha(170));
    painter.galley(r.min + egui::vec2(3.0, 1.0), galley, colour);
}
