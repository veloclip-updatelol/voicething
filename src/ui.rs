use crate::audio::{self, AudioDeviceList};
use crate::config::{AppConfig, KeybindSpec, VoicePresetSlot};
use crate::diag;
use crate::engine::{EngineCommand, EngineController};
use crate::hotkeys::{self, HotkeyController, KeyCaptureEvent};
use crate::models::{self, RvcModelInfo};
use crate::updater::{self, UpdateStatus, UpdaterController};
use eframe::egui::{
    self, Align, Color32, ColorImage, ComboBox, CornerRadius, FontData, FontDefinitions, FontFamily,
    Frame, Layout, Margin, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// Classic w-okada v1.5.3.18a palette
const COMPANY_BLUE: Color32 = Color32::from_rgb(64, 119, 187); // --company-color1
const COMPANY_NAVY: Color32 = Color32::from_rgb(29, 47, 78);   // --company-color2
const TEXT_DARK: Color32 = Color32::from_rgb(51, 51, 51);      // #333333
const TEXT_MUTED: Color32 = Color32::from_rgb(95, 102, 114);
const SECTION_HEADER: Color32 = Color32::from_rgb(71, 69, 69);
const ITEM_TITLE: Color32 = Color32::from_rgb(51, 99, 49);
const TILE_SELECTED: Color32 = Color32::from_rgb(67, 3, 12);   // #43030c
const TILE_LABEL_GOLD: Color32 = Color32::from_rgb(255, 222, 173); // navajowhite
const VCTYPE_BADGE: Color32 = Color32::from_rgba_premultiplied(10, 160, 80, 200);
const HIGHLIGHT_YELLOW: Color32 = Color32::from_rgb(255, 242, 0);

const BTN_STANDBY: Color32 = Color32::from_rgb(170, 187, 170);     // #aba
const BTN_ACTIVE_GREEN: Color32 = Color32::from_rgb(170, 221, 170); // #ada
const BTN_DISABLED_GREY: Color32 = Color32::from_rgb(211, 215, 211); // #d3d7d3
const PASSTHRU_ACTIVE: Color32 = Color32::from_rgb(255, 221, 221); // #fdd
const PASSTHRU_BORDER: Color32 = Color32::from_rgb(153, 85, 85);   // #955

const SLOT_BTN_BG: Color32 = Color32::from_rgb(51, 51, 51);        // #333
const CFG_BTN_BG: Color32 = Color32::from_rgb(102, 102, 102);      // #666
const CFG_BTN_ACTIVE: Color32 = Color32::from_rgb(136, 68, 68);    // #844
const BTN_BORDER_LIGHT: Color32 = Color32::from_rgb(153, 153, 153); // #999
const HUD_BG: Color32 = Color32::from_rgba_premultiplied(70, 70, 70, 185);
const VCTYPE_HUD: Color32 = Color32::from_rgb(228, 154, 154);

// Clean surface & card tokens matching design-preview
const CARD_BG: Color32 = Color32::from_rgb(248, 250, 253);
const CARD_BORDER: Color32 = Color32::from_rgb(212, 220, 232);
const PILL_BLUE_BG: Color32 = Color32::from_rgb(237, 243, 251);
const PILL_BLUE_BORDER: Color32 = Color32::from_rgb(205, 220, 240);
const CHIP_BORDER: Color32 = Color32::from_rgb(203, 213, 225);
const DIVIDER_SOFT: Color32 = Color32::from_rgba_premultiplied(3, 5, 9, 30);

const HUMAN_PNG: &[u8] = include_bytes!("../assets/human.png");
const NOIMAGE_PNG: &[u8] = include_bytes!("../assets/noimage.png");

pub fn load_app_icon() -> Option<egui::IconData> {
    const ICON_BYTES: &[u8] = include_bytes!("../assets/vc_128.ico");
    let icon_dir = ico::IconDir::read(Cursor::new(ICON_BYTES)).ok()?;
    let best = icon_dir
        .entries()
        .iter()
        .max_by_key(|e| (e.width(), e.bits_per_pixel()))?;
    let image = best.decode().ok()?;
    Some(egui::IconData {
        rgba: image.rgba_data().to_vec(),
        width: image.width(),
        height: image.height(),
    })
}

pub fn configure_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    for path in [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("win_ui".to_owned(), FontData::from_owned(bytes).into());
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                fam.insert(0, "win_ui".to_owned());
            }
            break;
        }
    }

    for path in [r"C:\Windows\Fonts\consola.ttf", r"C:\Windows\Fonts\lucon.ttf"] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("win_mono".to_owned(), FontData::from_owned(bytes).into());
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                fam.insert(0, "win_mono".to_owned());
            }
            break;
        }
    }

    for path in [
        r"C:\Windows\Fonts\YuGothR.ttc",
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("win_cjk".to_owned(), FontData::from_owned(bytes).into());
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Proportional) {
                let idx = fam.len().min(1);
                fam.insert(idx, "win_cjk".to_owned());
            }
            if let Some(fam) = fonts.families.get_mut(&FontFamily::Monospace) {
                let idx = fam.len().min(1);
                fam.insert(idx, "win_cjk".to_owned());
            }
            break;
        }
    }

    ctx.set_fonts(fonts);
}

fn apply_classic_light_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Light);
    let mut visuals = egui::Visuals::light();
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = Color32::WHITE;
    visuals.faint_bg_color = Color32::from_rgb(245, 247, 251);
    visuals.extreme_bg_color = Color32::from_rgb(232, 236, 243);
    visuals.override_text_color = Some(TEXT_DARK);
    visuals.selection.bg_fill = COMPANY_BLUE;
    visuals.selection.stroke = Stroke::new(1.0_f32, COMPANY_NAVY);

    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(245, 247, 250);
    visuals.widgets.noninteractive.weak_bg_fill = Color32::from_rgb(245, 247, 250);
    visuals.widgets.noninteractive.bg_stroke =
        Stroke::new(1.0_f32, Color32::from_rgb(205, 212, 224));
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(225, 232, 242);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(225, 232, 242);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(175, 185, 200));
    visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(206, 220, 238);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(206, 220, 238);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, COMPANY_BLUE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

    visuals.widgets.active.bg_fill = COMPANY_BLUE;
    visuals.widgets.active.weak_bg_fill = COMPANY_BLUE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, COMPANY_NAVY);
    visuals.widgets.active.corner_radius = CornerRadius::same(4);

    visuals.widgets.open.bg_fill = Color32::from_rgb(206, 220, 238);
    visuals.widgets.open.weak_bg_fill = Color32::from_rgb(206, 220, 238);
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, COMPANY_BLUE);
    visuals.widgets.open.corner_radius = CornerRadius::same(4);

    ctx.set_visuals_of(egui::Theme::Light, visuals.clone());
    ctx.set_visuals(visuals);
}

fn paint_corner_ribbons(rect: Rect, painter: &egui::Painter) {
    // Classic 45deg corporate diagonal corner ribbons from v1 CSS:
    // bottom-left (company-color1 0..1%, company-color2 1..5%) and top-right (company-color1 90..95%, company-color2 95..100%)
    let span = rect.width() + rect.height();
    let bl_navy = span * 0.055;
    let bl_blue = span * 0.015;

    let p_bl = Pos2::new(rect.left(), rect.bottom());
    painter.add(egui::Shape::convex_polygon(
        vec![
            p_bl,
            Pos2::new(rect.left() + bl_navy, rect.bottom()),
            Pos2::new(rect.left(), rect.bottom() - bl_navy),
        ],
        COMPANY_NAVY,
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![
            p_bl,
            Pos2::new(rect.left() + bl_blue, rect.bottom()),
            Pos2::new(rect.left(), rect.bottom() - bl_blue),
        ],
        COMPANY_BLUE,
        Stroke::NONE,
    ));

    let tr_blue = span * 0.10;
    let tr_navy = span * 0.05;
    let p_tr = Pos2::new(rect.right(), rect.top());
    painter.add(egui::Shape::convex_polygon(
        vec![
            p_tr,
            Pos2::new(rect.right() - tr_blue, rect.top()),
            Pos2::new(rect.right(), rect.top() + tr_blue),
        ],
        COMPANY_BLUE,
        Stroke::NONE,
    ));
    painter.add(egui::Shape::convex_polygon(
        vec![
            p_tr,
            Pos2::new(rect.right() - tr_navy, rect.top()),
            Pos2::new(rect.right(), rect.top() + tr_navy),
        ],
        COMPANY_NAVY,
        Stroke::NONE,
    ));
}

fn decode_color_image(bytes: &[u8]) -> Option<ColorImage> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.into_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

fn draw_contained_texture(
    ui: &mut egui::Ui,
    tex: &TextureHandle,
    box_rect: Rect,
    rounding: u8,
) {
    let tex_size = tex.size_vec2();
    let scale = if tex_size.x > 0.0 && tex_size.y > 0.0 {
        (box_rect.width() / tex_size.x).min(box_rect.height() / tex_size.y)
    } else {
        1.0_f32
    };
    let drawn_size = Vec2::new(
        (tex_size.x * scale).max(1.0_f32),
        (tex_size.y * scale).max(1.0_f32),
    );
    let inner_rect = Rect::from_center_size(box_rect.center(), drawn_size);
    egui::Image::from_texture((tex.id(), tex_size))
        .fit_to_exact_size(drawn_size)
        .corner_radius(CornerRadius::same(rounding))
        .paint_at(ui, inner_rect);
}

fn hz_to_note(hz: f32) -> String {
    if !hz.is_finite() || hz < 20.0 {
        return "--".to_string();
    }
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let midi = (12.0 * (hz / 440.0).log2() + 69.0).round() as i32;
    let note_idx = midi.rem_euclid(12) as usize;
    let octave = midi.div_euclid(12) - 1;
    format!("{}{}", NAMES[note_idx], octave)
}

fn classic_small_button(ui: &mut egui::Ui, label: &str, active: bool) -> egui::Response {
    let fill = if active { CFG_BTN_ACTIVE } else { CFG_BTN_BG };
    let btn = egui::Button::new(RichText::new(label).color(Color32::WHITE).size(12.0).strong())
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(0, 0, 0, 64)))
        .corner_radius(CornerRadius::same(4))
        .min_size(Vec2::new(42.0_f32, 24.0_f32));
    ui.add(btn)
}

fn paint_vector_triangle(ui: &mut egui::Ui, expanded: bool, col: Color32) -> egui::Response {
    let (tri_rect, tri_resp) = ui.allocate_exact_size(Vec2::new(14.0_f32, 16.0_f32), Sense::click());
    let cx = tri_rect.center().x;
    let cy = tri_rect.center().y;
    let pts = if expanded {
        vec![
            Pos2::new(cx - 5.0_f32, cy - 3.0_f32),
            Pos2::new(cx + 5.0_f32, cy - 3.0_f32),
            Pos2::new(cx, cy + 4.0_f32),
        ]
    } else {
        vec![
            Pos2::new(cx - 3.0_f32, cy - 5.0_f32),
            Pos2::new(cx + 4.0_f32, cy),
            Pos2::new(cx - 3.0_f32, cy + 5.0_f32),
        ]
    };
    ui.painter()
        .add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
    tri_resp
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureTarget {
    Cycle,
    Slot(usize),
}

pub struct VoiceThingApp {
    engine: EngineController,
    config: AppConfig,
    models: Vec<RvcModelInfo>,
    devices: AudioDeviceList,
    textures: HashMap<String, TextureHandle>,
    hotkeys: HotkeyController,
    last_hotkey_rev: u64,
    updater: UpdaterController,
    update_banner_dismissed: bool,
    manual_update_check: bool,
    diag_feedback: Arc<Mutex<Option<(bool, String)>>>,
    diag_busy: Arc<AtomicBool>,
    show_slot_editor: bool,
    only_user_models: bool,
    advanced_expanded: bool,
    keybinds_expanded: bool,
    config_expanded: bool,
    fine_dsp_expanded: bool,
    capture_target: Option<CaptureTarget>,
    capture_prev_down: [bool; 256],
    import_sr: u32,
    editor_feedback: Option<(bool, String)>,
    dirty_config_at: Option<Instant>,
}

impl VoiceThingApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        engine: EngineController,
        mut config: AppConfig,
        models: Vec<RvcModelInfo>,
    ) -> Self {
        configure_fonts(&cc.egui_ctx);
        apply_classic_light_theme(&cc.egui_ctx);
        let devices = audio::enumerate_devices().unwrap_or_default();
        if config.voice_slots.is_empty() {
            config.voice_slots.push(VoicePresetSlot {
                label: "Normal Mic".to_string(),
                is_normal_mic: true,
                in_cycle: true,
                ..Default::default()
            });
            config.voice_slots.push(VoicePresetSlot {
                label: String::new(),
                is_normal_mic: false,
                model_id: config.selected_model.clone(),
                override_pitch: false,
                pitch_shift: config.pitch_shift,
                direct_key: KeybindSpec::default(),
                in_cycle: true,
            });
            config.sanitize();
            if let Ok(mut guard) = engine.config.write() {
                *guard = config.clone();
            }
        }
        let hotkeys = HotkeyController::spawn(
            Arc::clone(&engine.config),
            engine.clone_sender(),
            Arc::clone(&engine.telemetry),
            models.clone(),
        );
        let updater = UpdaterController::new();
        if config.auto_check_updates {
            updater.check_async(config.update_repo.clone());
        }
        Self {
            engine,
            config,
            models,
            devices,
            textures: HashMap::new(),
            hotkeys,
            last_hotkey_rev: 0,
            updater,
            update_banner_dismissed: false,
            manual_update_check: false,
            diag_feedback: Arc::new(Mutex::new(None)),
            diag_busy: Arc::new(AtomicBool::new(false)),
            show_slot_editor: false,
            only_user_models: false,
            advanced_expanded: false,
            keybinds_expanded: true,
            config_expanded: true,
            fine_dsp_expanded: false,
            capture_target: None,
            capture_prev_down: [false; 256],
            import_sr: 48000,
            editor_feedback: None,
            dirty_config_at: None,
        }
    }

    fn sync_config(&mut self) {
        self.config.sanitize();
        if let Ok(mut guard) = self.engine.config.write() {
            *guard = self.config.clone();
        }
        self.dirty_config_at = Some(Instant::now());
    }

    fn texture_for_model(&mut self, ctx: &egui::Context, model: &RvcModelInfo) -> TextureHandle {
        let model_key = format!("model::{}", model.id);
        if let Some(tex) = self.textures.get(&model_key) {
            return tex.clone();
        }

        if let Some(icon_path) = &model.icon_path {
            if let Ok(bytes) = std::fs::read(icon_path) {
                if let Some(img) = decode_color_image(&bytes) {
                    let tex = ctx.load_texture(&model_key, img, TextureOptions::LINEAR);
                    self.textures.insert(model_key, tex.clone());
                    return tex;
                }
            }
        }

        let (fb_key, fb_bytes) = if model.is_user_model {
            ("__human__", HUMAN_PNG)
        } else {
            ("__noimage__", NOIMAGE_PNG)
        };
        if let Some(tex) = self.textures.get(fb_key) {
            return tex.clone();
        }
        let img = decode_color_image(fb_bytes)
            .unwrap_or_else(|| ColorImage::new([2, 2], Color32::from_gray(200)));
        let tex = ctx.load_texture(fb_key, img, TextureOptions::LINEAR);
        self.textures.insert(fb_key.to_string(), tex.clone());
        tex
    }

    fn draw_top_header(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let ep_name = self
            .engine
            .telemetry
            .active_ep
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let cv_prec = self
            .engine
            .telemetry
            .cv_precision
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "FP16".to_string());
        let status_text = self
            .engine
            .telemetry
            .status_text
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let is_running = self.engine.telemetry.is_running.load(Ordering::Relaxed);
        let is_ready = self.engine.telemetry.is_ready.load(Ordering::Relaxed);
        let update_status = self.updater.status();

        ui.horizontal(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Voice Changer")
                        .size(30.0_f32)
                        .strong()
                        .color(TEXT_DARK),
                );
                ui.add_space(10.0_f32);

                // Classic yellow-underlined title pill ("linear-gradient(transparent 60%, yellow 60%)")
                let label_str = format!("VoiceThing v{} · Studio", env!("CARGO_PKG_VERSION"));
                let galley = ui.painter().layout_no_wrap(
                    label_str.clone(),
                    egui::FontId::proportional(16.0_f32),
                    TEXT_DARK,
                );
                let desired = Vec2::new(galley.size().x + 10.0_f32, 26.0_f32);
                let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
                let y_split = rect.top() + rect.height() * 0.60_f32;
                let hl_rect =
                    Rect::from_min_max(Pos2::new(rect.left(), y_split), rect.right_bottom());
                ui.painter().rect_filled(hl_rect, 1.0_f32, HIGHLIGHT_YELLOW);
                ui.painter().text(
                    Pos2::new(rect.left() + 5.0_f32, rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    label_str,
                    egui::FontId::proportional(16.0_f32),
                    TEXT_DARK,
                );

                ui.label(
                    RichText::new(format!("v{} · {ep_name} · {cv_prec}", env!("CARGO_PKG_VERSION")))
                        .size(11.5_f32)
                        .color(TEXT_MUTED),
                );
                ui.add_space(6.0_f32);
                let header_status = if !is_ready {
                    status_text.clone()
                } else if is_running {
                    format!("Running · {ep_name}")
                } else {
                    format!("Ready · {ep_name}")
                };
                let status_col = if is_running {
                    Color32::from_rgb(20, 128, 60)
                } else {
                    COMPANY_BLUE
                };
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(245, 247, 252, 235))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(210, 218, 232)))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(&header_status)
                                .size(11.5_f32)
                                .strong()
                                .color(status_col),
                        );
                    });
            });

            // Top-right Update Icon Button
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let is_busy = matches!(
                    update_status,
                    UpdateStatus::Checking
                        | UpdateStatus::Downloading(_)
                        | UpdateStatus::ReadyToRestart(_)
                );
                let has_update = matches!(update_status, UpdateStatus::Available(_));
                let has_err = matches!(update_status, UpdateStatus::Error(_));

                let (icon_rect, icon_resp) =
                    ui.allocate_exact_size(Vec2::new(30.0_f32, 30.0_f32), Sense::click());
                let hovered = icon_resp.hovered();
                let bg = if has_update {
                    if hovered {
                        Color32::from_rgb(26, 158, 76)
                    } else {
                        Color32::from_rgb(32, 138, 70)
                    }
                } else if hovered {
                    Color32::from_rgb(214, 226, 244)
                } else {
                    Color32::from_rgb(238, 242, 249)
                };
                let stroke_col = if has_update {
                    Color32::from_rgb(20, 110, 52)
                } else if has_err {
                    PASSTHRU_BORDER
                } else {
                    Color32::from_rgb(175, 188, 210)
                };
                let icon_col = if has_update {
                    Color32::WHITE
                } else if is_busy {
                    COMPANY_BLUE
                } else {
                    COMPANY_NAVY
                };

                let painter = ui.painter();
                painter.rect_filled(icon_rect, 7.0_f32, bg);
                painter.rect_stroke(
                    icon_rect,
                    7.0_f32,
                    Stroke::new(1.2_f32, stroke_col),
                    egui::StrokeKind::Inside,
                );

                // Vector circular refresh/update icon (rotates smoothly while busy)
                let center = icon_rect.center();
                let radius = 7.5_f32;
                let spin = if is_busy {
                    (ctx.input(|i| i.time) as f32) * 5.0_f32
                } else {
                    0.0_f32
                };
                for arc_base in [0.35_f32, std::f32::consts::PI + 0.35_f32] {
                    let a0 = spin + arc_base;
                    let a1 = a0 + 2.15_f32;
                    let steps = 10usize;
                    let pts: Vec<Pos2> = (0..=steps)
                        .map(|k| {
                            let t = k as f32 / steps as f32;
                            let ang = a0 + (a1 - a0) * t;
                            Pos2::new(center.x + radius * ang.cos(), center.y + radius * ang.sin())
                        })
                        .collect();
                    painter.add(egui::Shape::line(pts, Stroke::new(2.0_f32, icon_col)));

                    let tip = Pos2::new(center.x + radius * a1.cos(), center.y + radius * a1.sin());
                    let tang = a1 + std::f32::consts::FRAC_PI_2;
                    let back1 = Pos2::new(
                        tip.x - 4.2_f32 * (tang - 0.55_f32).cos(),
                        tip.y - 4.2_f32 * (tang - 0.55_f32).sin(),
                    );
                    let back2 = Pos2::new(
                        tip.x - 4.2_f32 * (tang + 0.55_f32).cos(),
                        tip.y - 4.2_f32 * (tang + 0.55_f32).sin(),
                    );
                    painter.add(egui::Shape::convex_polygon(
                        vec![tip, back1, back2],
                        icon_col,
                        Stroke::NONE,
                    ));
                }

                if has_update {
                    painter.circle_filled(
                        Pos2::new(icon_rect.right() - 4.5_f32, icon_rect.top() + 4.5_f32),
                        3.5_f32,
                        Color32::from_rgb(255, 224, 66),
                    );
                }

                let tip_text = match &update_status {
                    UpdateStatus::Available(rel) => {
                        format!("Update available: {} — click to open", rel.tag)
                    }
                    UpdateStatus::Checking => "Checking GitHub for updates...".to_string(),
                    UpdateStatus::Downloading(_) | UpdateStatus::ReadyToRestart(_) => {
                        "Downloading update from GitHub...".to_string()
                    }
                    _ => format!("Check for updates ({})", self.config.update_repo),
                };

                if icon_resp.on_hover_text(tip_text).clicked() && !is_busy {
                    if has_update {
                        self.update_banner_dismissed = false;
                    } else {
                        self.manual_update_check = true;
                        self.update_banner_dismissed = false;
                        self.updater.check_async(self.config.update_repo.clone());
                    }
                }

                if let UpdateStatus::Available(rel) = &update_status {
                    let pill = egui::Button::new(
                        RichText::new(format!("{}!", rel.tag))
                            .color(Color32::WHITE)
                            .strong()
                            .size(11.0_f32),
                    )
                    .fill(Color32::from_rgb(28, 138, 68))
                    .corner_radius(CornerRadius::same(6))
                    .min_size(Vec2::new(48.0_f32, 24.0_f32));
                    if ui.add(pill).clicked() {
                        self.update_banner_dismissed = false;
                    }
                }

                ui.add_space(6.0_f32);

                // Top-right Export Diagnostic Logs Icon Button (right next to Update icon)
                let diag_running = self.diag_busy.load(Ordering::Acquire);
                let (diag_rect, diag_resp) =
                    ui.allocate_exact_size(Vec2::new(30.0_f32, 30.0_f32), Sense::click());
                let diag_hov = diag_resp.hovered();
                let diag_bg = if diag_running {
                    Color32::from_rgb(228, 234, 244)
                } else if diag_hov {
                    Color32::from_rgb(255, 240, 206)
                } else {
                    Color32::from_rgb(245, 242, 234)
                };
                let diag_stroke = if diag_hov {
                    Color32::from_rgb(185, 130, 35)
                } else {
                    Color32::from_rgb(198, 182, 152)
                };
                let doc_col = if diag_running {
                    TEXT_MUTED
                } else {
                    Color32::from_rgb(122, 78, 14)
                };

                let dp = ui.painter();
                dp.rect_filled(diag_rect, 7.0_f32, diag_bg);
                dp.rect_stroke(
                    diag_rect,
                    7.0_f32,
                    Stroke::new(1.2_f32, diag_stroke),
                    egui::StrokeKind::Inside,
                );
                // Vector log-document icon
                let doc_rect = Rect::from_center_size(diag_rect.center(), Vec2::new(13.0_f32, 16.0_f32));
                dp.rect_stroke(
                    doc_rect,
                    2.0_f32,
                    Stroke::new(1.6_f32, doc_col),
                    egui::StrokeKind::Inside,
                );
                for dy in [-3.5_f32, 0.0_f32, 3.5_f32] {
                    let y = doc_rect.center().y + dy;
                    dp.line_segment(
                        [
                            Pos2::new(doc_rect.left() + 3.0_f32, y),
                            Pos2::new(doc_rect.right() - 3.0_f32, y),
                        ],
                        Stroke::new(1.5_f32, doc_col),
                    );
                }

                if diag_resp
                    .on_hover_text("Export diagnostic logs to Desktop (send VoiceThing_Diagnostics.txt)")
                    .clicked()
                    && !diag_running
                {
                    if !self.diag_busy.swap(true, Ordering::AcqRel) {
                        let cfg = self.config.clone();
                        let mods = self.models.clone();
                        let devs = self.devices.clone();
                        let tel = Arc::clone(&self.engine.telemetry);
                        let fb_arc = Arc::clone(&self.diag_feedback);
                        let busy_arc = Arc::clone(&self.diag_busy);
                        std::thread::spawn(move || {
                            let res = diag::export_diagnostics_to_desktop(
                                &cfg,
                                &mods,
                                &devs,
                                Some(&tel),
                                true,
                            );
                            if let Ok(mut g) = fb_arc.lock() {
                                *g = Some(match res {
                                    Ok(path) => (
                                        true,
                                        format!(
                                            "Saved {} — send this file to diagnose issues.",
                                            path.display()
                                        ),
                                    ),
                                    Err(e) => (false, format!("Failed to save logs: {e}")),
                                });
                            }
                            busy_arc.store(false, Ordering::Release);
                        });
                    }
                }
            });
        });

        ui.add_space(5.0_f32);
        let div_rect = ui.allocate_space(Vec2::new(ui.available_width(), 1.0_f32)).1;
        ui.painter().rect_filled(div_rect, 0.0_f32, DIVIDER_SOFT);
        ui.add_space(2.0_f32);
    }

    fn draw_update_banner(&mut self, ui: &mut egui::Ui) {
        let status = self.updater.status();
        match status {
            UpdateStatus::Idle | UpdateStatus::Checking => {}
            UpdateStatus::Downloading(msg) | UpdateStatus::ReadyToRestart(msg) => {
                ui.add_space(4.0_f32);
                Frame::NONE
                    .fill(Color32::from_rgb(235, 245, 255))
                    .stroke(Stroke::new(1.0_f32, COMPANY_BLUE))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.label(RichText::new(msg).strong().color(COMPANY_NAVY).size(12.0_f32));
                    });
            }
            UpdateStatus::Available(rel) if !self.update_banner_dismissed => {
                ui.add_space(4.0_f32);
                Frame::NONE
                    .fill(Color32::from_rgb(236, 250, 240))
                    .stroke(Stroke::new(1.5_f32, Color32::from_rgb(35, 145, 72)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            let size_mb = rel.asset_size as f32 / (1024.0 * 1024.0);
                            let size_txt = if rel.asset_size > 0 {
                                format!(" ({size_mb:.1} MB)")
                            } else {
                                String::new()
                            };
                            ui.label(
                                RichText::new(format!("Update available: {}{size_txt}", rel.tag))
                                    .strong()
                                    .color(Color32::from_rgb(22, 110, 52))
                                    .size(12.5_f32),
                            );
                            let notes_clean = rel.notes.trim().replace(['\r', '\n'], " ");
                            if !notes_clean.is_empty() {
                                ui.label(
                                    RichText::new(format!("— {}", truncate_chars(&notes_clean, 140)))
                                        .size(11.5_f32)
                                        .color(TEXT_DARK),
                                );
                            }
                            let upd_btn = egui::Button::new(
                                RichText::new("Update & Restart")
                                    .color(Color32::WHITE)
                                    .strong()
                                    .size(12.0_f32),
                            )
                            .fill(Color32::from_rgb(28, 138, 68))
                            .corner_radius(CornerRadius::same(5));
                            if ui.add(upd_btn).clicked() {
                                self.updater.install_async(rel.clone());
                            }
                            if classic_small_button(ui, "GitHub", false).clicked() {
                                updater::open_url_in_browser(&rel.html_url);
                            }
                            if classic_small_button(ui, "Later", false).clicked() {
                                self.update_banner_dismissed = true;
                            }
                        });
                    });
            }
            UpdateStatus::UpToDate { latest_tag: tag, .. }
                if self.manual_update_check && !self.update_banner_dismissed =>
            {
                ui.add_space(4.0_f32);
                Frame::NONE
                    .fill(Color32::from_rgb(244, 247, 252))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(195, 206, 224)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "You are up to date (v{}, latest release: {tag}).",
                                    env!("CARGO_PKG_VERSION")
                                ))
                                .size(11.5_f32)
                                .color(ITEM_TITLE),
                            );
                            if classic_small_button(ui, "×", false).clicked() {
                                self.update_banner_dismissed = true;
                            }
                        });
                    });
            }
            UpdateStatus::NoReleases { .. }
                if self.manual_update_check && !self.update_banner_dismissed =>
            {
                ui.add_space(4.0_f32);
                Frame::NONE
                    .fill(Color32::from_rgb(244, 247, 252))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(195, 206, 224)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "Connected to GitHub ({}) — no releases published yet.",
                                    self.config.update_repo
                                ))
                                .size(11.5_f32)
                                .color(TEXT_MUTED),
                            );
                            if classic_small_button(ui, "×", false).clicked() {
                                self.update_banner_dismissed = true;
                            }
                        });
                    });
            }
            UpdateStatus::Error(err)
                if self.manual_update_check && !self.update_banner_dismissed =>
            {
                ui.add_space(4.0_f32);
                Frame::NONE
                    .fill(PASSTHRU_ACTIVE)
                    .stroke(Stroke::new(1.0_f32, PASSTHRU_BORDER))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!("Update check failed: {err}"))
                                    .size(11.5_f32)
                                    .color(PASSTHRU_BORDER),
                            );
                            if classic_small_button(ui, "×", false).clicked() {
                                self.update_banner_dismissed = true;
                            }
                        });
                    });
            }
            _ => {}
        }

        let diag_msg = self.diag_feedback.lock().ok().and_then(|g| g.clone());
        if let Some((ok, msg)) = diag_msg {
            ui.add_space(4.0_f32);
            let (fill, stroke, txt_col) = if ok {
                (
                    Color32::from_rgb(255, 249, 232),
                    Color32::from_rgb(196, 148, 48),
                    Color32::from_rgb(112, 74, 12),
                )
            } else {
                (PASSTHRU_ACTIVE, PASSTHRU_BORDER, PASSTHRU_BORDER)
            };
            Frame::NONE
                .fill(fill)
                .stroke(Stroke::new(1.0_f32, stroke))
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&msg).size(11.5_f32).color(txt_col));
                        if classic_small_button(ui, "×", false).clicked() {
                            if let Ok(mut g) = self.diag_feedback.lock() {
                                *g = None;
                            }
                        }
                    });
                });
        }
    }

    fn draw_model_slot_area(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.add_space(5.0_f32);
        let avail_outer = ui.available_width();
        Frame::NONE
            .fill(COMPANY_NAVY)
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                let inner_w = (avail_outer - 24.0_f32).max(320.0_f32);
                ui.set_max_width(inner_w);
                ui.horizontal_top(|ui| {
                    let btn_col_w = 72.0_f32;
                    let tiles_w = (inner_w - btn_col_w - 14.0_f32).max(200.0_f32);
                    let tile_w = 84.0_f32;
                    let tile_h = 88.0_f32;
                    let gap = 6.0_f32;
                    let cols = (((tiles_w - 16.0_f32 + gap) / (tile_w + gap)).floor() as usize).max(1);

                    let visible_models: Vec<RvcModelInfo> = self
                        .models
                        .iter()
                        .filter(|m| !self.only_user_models || m.is_user_model)
                        .cloned()
                        .collect();

                    ui.allocate_ui_with_layout(
                        Vec2::new(tiles_w, 98.0_f32),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            ui.set_max_width(tiles_w);
                            ScrollArea::vertical()
                                .id_salt("model_slots_scroll")
                                .max_height(98.0_f32)
                                .max_width(tiles_w)
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    let mut clicked_model: Option<RvcModelInfo> = None;
                                    for row in visible_models.chunks(cols) {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = gap;
                                            for m in row {
                                                let selected = m.id == self.config.selected_model;
                                                let (rect, resp) = ui.allocate_exact_size(
                                                    Vec2::new(tile_w, tile_h),
                                                    Sense::click(),
                                                );

                                                let tile_bg = if selected || resp.hovered() {
                                                    TILE_SELECTED
                                                } else {
                                                    Color32::from_rgba_unmultiplied(
                                                        255, 255, 255, 14,
                                                    )
                                                };
                                                let painter = ui.painter();
                                                painter.rect_filled(rect, 4.0_f32, tile_bg);
                                                if selected {
                                                    painter.rect_stroke(
                                                        rect,
                                                        4.0_f32,
                                                        Stroke::new(
                                                            1.5_f32,
                                                            Color32::from_rgb(255, 170, 170),
                                                        ),
                                                        egui::StrokeKind::Inside,
                                                    );
                                                }

                                                let tex = self.texture_for_model(ctx, m);
                                                let img_box = Rect::from_min_size(
                                                    Pos2::new(
                                                        rect.left() + 9.0_f32,
                                                        rect.top() + 4.0_f32,
                                                    ),
                                                    Vec2::new(66.0_f32, 60.0_f32),
                                                );
                                                ui.painter().rect_filled(
                                                    img_box,
                                                    8.0_f32,
                                                    Color32::from_rgba_unmultiplied(
                                                        255, 255, 255, 18,
                                                    ),
                                                );
                                                draw_contained_texture(ui, &tex, img_box, 8);

                                                let badge_rect = Rect::from_min_size(
                                                    Pos2::new(
                                                        rect.left() + 4.0_f32,
                                                        rect.top() + 4.0_f32,
                                                    ),
                                                    Vec2::new(28.0_f32, 13.0_f32),
                                                );
                                                ui.painter().rect_filled(
                                                    badge_rect,
                                                    4.0_f32,
                                                    VCTYPE_BADGE,
                                                );
                                                ui.painter().text(
                                                    badge_rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    if m.is_user_model { "MY" } else { "RVC" },
                                                    egui::FontId::proportional(9.0_f32),
                                                    Color32::WHITE,
                                                );

                                                let short_name: String =
                                                    if m.name.chars().count() > 10 {
                                                        let s: String =
                                                            m.name.chars().take(9).collect();
                                                        format!("{s}…")
                                                    } else {
                                                        m.name.clone()
                                                    };
                                                ui.painter().text(
                                                    Pos2::new(
                                                        rect.center().x,
                                                        rect.bottom() - 10.0_f32,
                                                    ),
                                                    egui::Align2::CENTER_CENTER,
                                                    short_name,
                                                    egui::FontId::proportional(10.5_f32),
                                                    TILE_LABEL_GOLD,
                                                );

                                                if resp.clicked() && !selected {
                                                    clicked_model = Some(m.clone());
                                                }
                                                resp.on_hover_text(format!(
                                                    "{} ({} kHz)",
                                                    m.name,
                                                    m.sample_rate / 1000
                                                ));
                                            }
                                        });
                                        ui.add_space(4.0_f32);
                                    }

                                    if let Some(model) = clicked_model {
                                        self.config.selected_model = model.id.clone();
                                        self.sync_config();
                                        self.engine.send(EngineCommand::SwitchModel(model));
                                    }
                                });
                        },
                    );

                    ui.add_space(6.0_f32);

                    ui.vertical(|ui| {
                        ui.set_width(btn_col_w);
                        let edit_btn = egui::Button::new(
                            RichText::new("edit")
                                .color(Color32::WHITE)
                                .size(12.5_f32)
                                .strong(),
                        )
                        .fill(if self.show_slot_editor {
                            CFG_BTN_ACTIVE
                        } else {
                            SLOT_BTN_BG
                        })
                        .stroke(Stroke::new(1.5_f32, BTN_BORDER_LIGHT))
                        .corner_radius(CornerRadius::same(3))
                        .min_size(Vec2::new(64.0_f32, 28.0_f32));
                        if ui.add(edit_btn).clicked() {
                            self.show_slot_editor = !self.show_slot_editor;
                        }

                        ui.add_space(6.0_f32);

                        let filter_lbl = if self.only_user_models { "mine" } else { "all" };
                        let filter_btn = egui::Button::new(
                            RichText::new(filter_lbl)
                                .color(Color32::WHITE)
                                .size(12.0_f32),
                        )
                        .fill(if self.only_user_models {
                            CFG_BTN_ACTIVE
                        } else {
                            SLOT_BTN_BG
                        })
                        .stroke(Stroke::new(1.5_f32, Color32::from_rgb(80, 80, 80)))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(Vec2::new(64.0_f32, 24.0_f32));
                        if ui.add(filter_btn).clicked() {
                            self.only_user_models = !self.only_user_models;
                        }

                        ui.add_space(6.0_f32);
                        let active_sr = self
                            .models
                            .iter()
                            .find(|m| m.id == self.config.selected_model)
                            .map(|m| m.sample_rate / 1000)
                            .unwrap_or(48);
                        ui.label(
                            RichText::new(format!("{} models · {active_sr}k", visible_models.len()))
                                .color(TILE_LABEL_GOLD)
                                .size(10.5_f32),
                        );
                    });
                });
            });

        if self.show_slot_editor {
            ui.add_space(6.0_f32);
            Frame::NONE
                .fill(Color32::from_rgb(245, 247, 251))
                .stroke(Stroke::new(1.5_f32, COMPANY_BLUE))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Model Importer:")
                                .strong()
                                .color(COMPANY_NAVY),
                        );
                        ui.label(RichText::new("Rate (.onnx only; .pth auto):").color(TEXT_DARK));
                        for sr in [32000u32, 40000, 48000] {
                            let active = self.import_sr == sr;
                            if classic_small_button(ui, &format!("{}k", sr / 1000), active)
                                .clicked()
                            {
                                self.import_sr = sr;
                            }
                        }

                        if classic_small_button(ui, "Import .pth / .onnx...", false).clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("RVC Model (.pth, .onnx)", &["pth", "onnx"])
                                .pick_file()
                            {
                                match models::import_model_file(&path, self.import_sr) {
                                    Ok(new_model) => {
                                        if let Ok(list) = models::discover_rvc_models() {
                                            self.models = list.clone();
                                            self.hotkeys.update_models(list);
                                        }
                                        self.config.selected_model = new_model.id.clone();
                                        self.sync_config();
                                        self.editor_feedback = Some((
                                            true,
                                            format!(
                                                "Added model {} ({} kHz)",
                                                new_model.name,
                                                new_model.sample_rate / 1000
                                            ),
                                        ));
                                        self.engine.send(EngineCommand::SwitchModel(new_model));
                                    }
                                    Err(e) => {
                                        self.editor_feedback = Some((false, e));
                                    }
                                }
                            }
                        }

                        if classic_small_button(ui, "Set Icon...", false).clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter("Image", &["png", "jpg", "jpeg"])
                                .pick_file()
                            {
                                let active_id = self.config.selected_model.clone();
                                match models::set_model_icon(&active_id, &path) {
                                    Ok(_) => {
                                        self.textures.remove(&format!("model::{active_id}"));
                                        if let Ok(list) = models::discover_rvc_models() {
                                            self.models = list.clone();
                                            self.hotkeys.update_models(list);
                                        }
                                        self.editor_feedback =
                                            Some((true, format!("Updated icon for {active_id}")));
                                    }
                                    Err(e) => {
                                        self.editor_feedback = Some((false, e));
                                    }
                                }
                            }
                        }

                        if classic_small_button(ui, "Close", false).clicked() {
                            self.show_slot_editor = false;
                        }
                    });
                    if let Some((ok, msg)) = &self.editor_feedback {
                        ui.label(
                            RichText::new(msg)
                                .size(11.5_f32)
                                .color(if *ok { ITEM_TITLE } else { PASSTHRU_BORDER }),
                        );
                    }
                });
        }
    }

    fn draw_character_area(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let is_running = self.engine.telemetry.is_running.load(Ordering::Relaxed);
        let is_ready = self.engine.telemetry.is_ready.load(Ordering::Relaxed);
        let gate_open = self.engine.telemetry.gate_open.load(Ordering::Relaxed);
        let in_db = self.engine.telemetry.in_db();
        let out_db = self.engine.telemetry.out_db();
        let f0_hz = self.engine.telemetry.f0_hz();
        let (_, _, rvc_ms, total_ms) = self.engine.telemetry.timings();
        let wave_in = self
            .engine
            .telemetry
            .waveform_in
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let wave_out = self
            .engine
            .telemetry
            .waveform_out
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();

        let current_model = self
            .models
            .iter()
            .find(|m| m.id == self.config.selected_model)
            .cloned()
            .or_else(|| self.models.first().cloned());

        ui.add_space(6.0_f32);
        ui.horizontal_top(|ui| {
            // Left: Classic 196x196 Portrait + HUD overlay + compact live oscilloscope strip
            ui.vertical(|ui| {
                let portrait_size = Vec2::new(196.0_f32, 196.0_f32);
                let (portrait_rect, _) = ui.allocate_exact_size(portrait_size, Sense::hover());
                let painter = ui.painter();
                painter.rect_filled(
                    portrait_rect,
                    10.0_f32,
                    Color32::from_rgb(240, 243, 248),
                );
                painter.rect_stroke(
                    portrait_rect,
                    10.0_f32,
                    Stroke::new(1.0_f32, Color32::from_rgb(205, 212, 224)),
                    egui::StrokeKind::Inside,
                );

                if let Some(m) = &current_model {
                    let tex = self.texture_for_model(ctx, m);
                    draw_contained_texture(ui, &tex, portrait_rect.shrink(4.0_f32), 10);
                }

                // Classic top-left portrait HUD status card
                let hud_rect = Rect::from_min_size(
                    Pos2::new(portrait_rect.left() + 6.0_f32, portrait_rect.top() + 6.0_f32),
                    Vec2::new(98.0_f32, 82.0_f32),
                );
                ui.painter().rect_filled(hud_rect, 4.0_f32, HUD_BG);
                let sr_khz = current_model
                    .as_ref()
                    .map(|m| m.sample_rate / 1000)
                    .unwrap_or(48);
                ui.painter().text(
                    Pos2::new(hud_rect.left() + 5.0_f32, hud_rect.top() + 10.0_f32),
                    egui::Align2::LEFT_CENTER,
                    format!("RVC ({sr_khz}kHz)"),
                    egui::FontId::proportional(11.5_f32),
                    VCTYPE_HUD,
                );
                ui.painter().text(
                    Pos2::new(hud_rect.left() + 5.0_f32, hud_rect.top() + 26.0_f32),
                    egui::Align2::LEFT_CENTER,
                    format!("vol: {out_db:.1} dB"),
                    egui::FontId::monospace(10.5_f32),
                    Color32::WHITE,
                );
                ui.painter().text(
                    Pos2::new(hud_rect.left() + 5.0_f32, hud_rect.top() + 41.0_f32),
                    egui::Align2::LEFT_CENTER,
                    format!("buf: {} ms", self.config.chunk_ms),
                    egui::FontId::monospace(10.5_f32),
                    Color32::WHITE,
                );
                ui.painter().text(
                    Pos2::new(hud_rect.left() + 5.0_f32, hud_rect.top() + 56.0_f32),
                    egui::Align2::LEFT_CENTER,
                    format!("res: {total_ms:.1} ms"),
                    egui::FontId::monospace(10.5_f32),
                    Color32::WHITE,
                );
                ui.painter().text(
                    Pos2::new(hud_rect.left() + 5.0_f32, hud_rect.top() + 71.0_f32),
                    egui::Align2::LEFT_CENTER,
                    format!("F0: {f0_hz:.0} {}", hz_to_note(f0_hz)),
                    egui::FontId::monospace(10.5_f32),
                    Color32::WHITE,
                );

                // Bottom-right HUD pill
                let br_rect = Rect::from_min_size(
                    Pos2::new(
                        portrait_rect.right() - 102.0_f32,
                        portrait_rect.bottom() - 22.0_f32,
                    ),
                    Vec2::new(96.0_f32, 16.0_f32),
                );
                ui.painter().rect_filled(br_rect, 3.0_f32, HUD_BG);
                ui.painter().text(
                    br_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    format!("CUDA {rvc_ms:.1} ms"),
                    egui::FontId::monospace(10.0_f32),
                    Color32::WHITE,
                );

                ui.add_space(4.0_f32);
                draw_compact_scope(ui, 196.0_f32, &wave_in, &wave_out, in_db, out_db, gate_open);
            });

            ui.add_space(20.0_f32);

            // Right: Redesigned Hero Bar + MODE/TUNE Cards + Collapsible Advanced Drawer
            let mut changed = false;
            ui.vertical(|ui| {
                ui.set_width(ui.available_width());

                // Hero Bar: Voice Name + Transport Controls
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("NAME")
                                .size(10.0_f32)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        ui.horizontal_wrapped(|ui| {
                            let m_name = current_model
                                .as_ref()
                                .map(|m| m.name.as_str())
                                .unwrap_or("--");
                            let m_sr = current_model
                                .as_ref()
                                .map(|m| m.sample_rate)
                                .unwrap_or(48000);
                            ui.label(
                                RichText::new(m_name)
                                    .strong()
                                    .size(19.0_f32)
                                    .color(COMPANY_NAVY),
                            );
                            Frame::NONE
                                .fill(Color32::from_rgb(237, 243, 251))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(205, 220, 240)))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(8, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(format!("{m_sr} Hz"))
                                            .monospace()
                                            .strong()
                                            .size(11.0_f32)
                                            .color(COMPANY_BLUE),
                                    );
                                });
                            if self.config.pass_through {
                                Frame::NONE
                                    .fill(PASSTHRU_ACTIVE)
                                    .stroke(Stroke::new(1.0_f32, PASSTHRU_BORDER))
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::symmetric(6, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new("NORMAL MIC (Pass-Thru)")
                                                .strong()
                                                .size(11.0_f32)
                                                .color(PASSTHRU_BORDER),
                                        );
                                    });
                            }
                        });
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let pass_fill = if self.config.pass_through {
                            PASSTHRU_ACTIVE
                        } else {
                            BTN_STANDBY
                        };
                        let pass_stroke = if self.config.pass_through {
                            Stroke::new(1.0_f32, PASSTHRU_BORDER)
                        } else {
                            Stroke::new(1.0_f32, BTN_BORDER_LIGHT)
                        };
                        let pass_btn = egui::Button::new(
                            RichText::new("pass thru")
                                .color(TEXT_DARK)
                                .strong()
                                .size(12.0_f32),
                        )
                        .fill(pass_fill)
                        .stroke(pass_stroke)
                        .corner_radius(CornerRadius::same(15))
                        .min_size(Vec2::new(90.0_f32, 28.0_f32));
                        if ui.add(pass_btn).clicked() {
                            self.config.pass_through = !self.config.pass_through;
                            changed = true;
                        }

                        let stop_fill = if is_running {
                            BTN_STANDBY
                        } else {
                            BTN_DISABLED_GREY
                        };
                        let stop_btn = egui::Button::new(
                            RichText::new("stop")
                                .color(if is_running { TEXT_DARK } else { Color32::GRAY })
                                .strong()
                                .size(13.0_f32),
                        )
                        .fill(stop_fill)
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(51, 51, 51, 140)))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(Vec2::new(84.0_f32, 28.0_f32));
                        if ui.add_enabled(is_running, stop_btn).clicked() {
                            self.engine.send(EngineCommand::Stop);
                        }

                        let start_fill = if !is_ready {
                            BTN_DISABLED_GREY
                        } else if is_running {
                            BTN_ACTIVE_GREEN
                        } else {
                            BTN_STANDBY
                        };
                        let start_txt_col = if is_ready { TEXT_DARK } else { Color32::GRAY };
                        let start_btn = egui::Button::new(
                            RichText::new(if is_ready { "start" } else { "loading..." })
                                .color(start_txt_col)
                                .strong()
                                .size(13.0_f32),
                        )
                        .fill(start_fill)
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(51, 51, 51, 140)))
                        .corner_radius(CornerRadius::same(4))
                        .min_size(Vec2::new(84.0_f32, 28.0_f32));
                        if ui.add_enabled(is_ready && !is_running, start_btn).clicked() {
                            self.engine.send(EngineCommand::Start);
                        }
                    });
                });

                ui.add_space(4.0_f32);
                let hero_div = ui.allocate_space(Vec2::new(ui.available_width(), 1.0_f32)).1;
                ui.painter()
                    .rect_filled(hero_div, 0.0_f32, Color32::from_rgba_unmultiplied(29, 47, 78, 22));
                ui.add_space(6.0_f32);

                // Card 1: MODE
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(248, 250, 253, 230))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 232)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("MODE")
                                    .size(12.0_f32)
                                    .strong()
                                    .color(TEXT_DARK),
                            );
                            ui.add_space(6.0_f32);
                            for (label, val) in [
                                ("Speed", 0.0_f32),
                                ("Balanced", 0.50_f32),
                                ("Quality", 1.0_f32),
                            ] {
                                let active = (self.config.quality_balance - val).abs() < 0.08;
                                if classic_small_button(ui, label, active).clicked() {
                                    self.config.apply_quality_balance(val);
                                    changed = true;
                                }
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                Frame::NONE
                                    .fill(Color32::from_rgb(238, 243, 250))
                                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(211, 223, 239)))
                                    .corner_radius(CornerRadius::same(10))
                                    .inner_margin(Margin::symmetric(9, 2))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {} · ~{} ms",
                                                self.config.quality_tier_label(),
                                                self.config.f0_method.to_ascii_uppercase(),
                                                self.config.estimated_latency_ms()
                                            ))
                                            .size(11.0_f32)
                                            .strong()
                                            .color(COMPANY_NAVY),
                                        );
                                    });
                            });
                        });

                        ui.add_space(6.0_f32);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Speed").size(11.0_f32).color(TEXT_MUTED));
                            let mut q_pct = (self.config.quality_balance * 100.0).round() as i32;
                            let slider_w = (ui.available_width() - 108.0_f32).max(120.0_f32);
                            ui.spacing_mut().slider_width = slider_w;
                            if ui
                                .add(egui::Slider::new(&mut q_pct, 0..=100).show_value(false))
                                .changed()
                            {
                                self.config.apply_quality_balance(q_pct as f32 / 100.0);
                                changed = true;
                            }
                            ui.label(RichText::new("Quality").size(11.0_f32).color(TEXT_MUTED));
                            Frame::NONE
                                .fill(Color32::WHITE)
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(203, 213, 225)))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(7, 2))
                                .show(ui, |ui| {
                                    ui.label(
                                        RichText::new(format!("{q_pct}%"))
                                            .monospace()
                                            .strong()
                                            .size(12.0_f32)
                                            .color(COMPANY_NAVY),
                                    );
                                });
                        });
                    });

                ui.add_space(6.0_f32);

                // Card 2: TUNE
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(248, 250, 253, 230))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 232)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 9))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("TUNE")
                                    .size(12.0_f32)
                                    .strong()
                                    .color(TEXT_DARK),
                            );
                            ui.add_space(4.0_f32);
                            ui.label(RichText::new("Pitch shift").size(11.5_f32).color(TEXT_MUTED));

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                for preset in [12.0_f32, 0.0, -12.0] {
                                    let lbl = if preset > 0.0 {
                                        format!("+{}", preset as i32)
                                    } else {
                                        format!("{}", preset as i32)
                                    };
                                    let active = (self.config.pitch_shift - preset).abs() < 0.05;
                                    if classic_small_button(ui, &lbl, active).clicked() {
                                        self.config.pitch_shift = preset;
                                        changed = true;
                                    }
                                }
                            });
                        });

                        ui.add_space(6.0_f32);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("-24").monospace().size(10.5_f32).color(TEXT_MUTED));
                            let slider_w = (ui.available_width() - 108.0_f32).max(120.0_f32);
                            ui.spacing_mut().slider_width = slider_w;
                            if ui
                                .add(
                                    egui::Slider::new(&mut self.config.pitch_shift, -24.0..=24.0)
                                        .step_by(0.5)
                                        .show_value(false),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            ui.label(RichText::new("+24").monospace().size(10.5_f32).color(TEXT_MUTED));
                            Frame::NONE
                                .fill(Color32::WHITE)
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(203, 213, 225)))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(7, 2))
                                .show(ui, |ui| {
                                    let sign = if self.config.pitch_shift > 0.05 { "+" } else { "" };
                                    ui.label(
                                        RichText::new(format!("{sign}{:.1} st", self.config.pitch_shift))
                                            .monospace()
                                            .strong()
                                            .size(12.0_f32)
                                            .color(COMPANY_NAVY),
                                    );
                                });
                        });
                    });

                ui.add_space(4.0_f32);

                // Collapsible Advanced Controls (Gain, Gate, A/B Test, Save/Reset)
                ui.horizontal(|ui| {
                    let tri_adv = paint_vector_triangle(ui, self.advanced_expanded, SECTION_HEADER);
                    let txt_adv = ui.add(
                        egui::Button::new(
                            RichText::new("Advanced")
                                .size(13.0_f32)
                                .strong()
                                .color(SECTION_HEADER),
                        )
                        .frame(false),
                    );
                    if tri_adv.clicked() || txt_adv.clicked() {
                        self.advanced_expanded = !self.advanced_expanded;
                    }
                    ui.add_space(4.0_f32);
                    ui.label(
                        RichText::new("Gain · Gate · A/B · Reset")
                            .size(11.0_f32)
                            .color(TEXT_MUTED),
                    );
                });

                if self.advanced_expanded {
                    ui.add_space(4.0_f32);
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(248, 250, 253, 230))
                        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 232)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            char_row(ui, "GAIN", |ui| {
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        ui.allocate_ui(Vec2::new(34.0_f32, 18.0_f32), |ui| {
                                            ui.label(RichText::new("in:").color(TEXT_DARK).size(12.5_f32));
                                        });
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut self.config.input_gain, 0.0..=4.0)
                                                    .step_by(0.05),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        ui.allocate_ui(Vec2::new(34.0_f32, 18.0_f32), |ui| {
                                            ui.label(RichText::new("out:").color(TEXT_DARK).size(12.5_f32));
                                        });
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut self.config.output_gain, 0.0..=4.0)
                                                    .step_by(0.05),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        ui.allocate_ui(Vec2::new(34.0_f32, 18.0_f32), |ui| {
                                            ui.label(RichText::new("mon:").color(TEXT_DARK).size(12.5_f32));
                                        });
                                        if ui
                                            .add(
                                                egui::Slider::new(&mut self.config.monitor_gain, 0.0..=4.0)
                                                    .step_by(0.05),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                    });
                                });
                            });

                            ui.add_space(4.0_f32);
                            char_row(ui, "S.THRESH", |ui| {
                                if ui
                                    .add(
                                        egui::Slider::new(&mut self.config.noise_gate_db, -100.0..=0.0)
                                            .step_by(1.0)
                                            .suffix(" dB"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                                let gate_col = if gate_open { ITEM_TITLE } else { TEXT_MUTED };
                                ui.label(
                                    RichText::new(if gate_open { "OPEN" } else { "CLOSED" })
                                        .size(11.0_f32)
                                        .strong()
                                        .color(gate_col),
                                );
                            });

                            ui.add_space(4.0_f32);
                            let ab_rec = self.engine.telemetry.ab_recording.load(Ordering::Relaxed);
                            let ab_loop = self.engine.telemetry.ab_looping.load(Ordering::Relaxed);
                            let ab_dry = self.engine.telemetry.ab_dry.load(Ordering::Relaxed);
                            let ab_ms = self.engine.telemetry.ab_clip_ms.load(Ordering::Relaxed);

                            char_row(ui, "A/B TEST", |ui| {
                                let rec_label = if ab_rec { "Stop Rec" } else { "Rec" };
                                if classic_small_button(ui, rec_label, ab_rec).clicked() {
                                    if ab_rec {
                                        self.engine.send(EngineCommand::StopAbRecord);
                                    } else {
                                        self.engine.send(EngineCommand::StartAbRecord);
                                    }
                                }

                                let loop_btn = classic_small_button(ui, "Loop", ab_loop);
                                if ab_ms > 0 && loop_btn.clicked() {
                                    self.engine.send(EngineCommand::SetAbLoop(!ab_loop));
                                }

                                let ab_lbl = if ab_dry { "A: Dry" } else { "B: Voice" };
                                if classic_small_button(ui, ab_lbl, ab_loop && !ab_dry).clicked() {
                                    self.engine.send(EngineCommand::SetAbDry(!ab_dry));
                                }

                                ui.label(
                                    RichText::new(format!("{:.1}s", ab_ms as f32 / 1000.0))
                                        .monospace()
                                        .size(11.0_f32)
                                        .color(TEXT_MUTED),
                                );

                                let save_btn = classic_small_button(ui, "Save Analysis", false)
                                    .on_hover_text("Saves analysis_raw.wav, analysis_converted.wav, and analysis_report.json to analysis/");
                                if ab_ms > 0 && save_btn.clicked() {
                                    self.engine.send(EngineCommand::SaveAbAnalysis);
                                }
                            });

                            ui.add_space(5.0_f32);
                            ui.horizontal(|ui| {
                                ui.add_space(86.0_f32);
                                let save_btn = egui::Button::new(
                                    RichText::new("save default")
                                        .color(Color32::WHITE)
                                        .size(12.0_f32),
                                )
                                .fill(CFG_BTN_BG)
                                .stroke(Stroke::new(1.5_f32, BTN_BORDER_LIGHT))
                                .corner_radius(CornerRadius::same(4))
                                .min_size(Vec2::new(98.0_f32, 24.0_f32));
                                if ui.add(save_btn).clicked() {
                                    let _ = self.config.save();
                                    self.dirty_config_at = None;
                                }

                                let reset_btn = egui::Button::new(
                                    RichText::new("reset").color(Color32::WHITE).size(12.0_f32),
                                )
                                .fill(CFG_BTN_BG)
                                .stroke(Stroke::new(1.5_f32, BTN_BORDER_LIGHT))
                                .corner_radius(CornerRadius::same(4))
                                .min_size(Vec2::new(66.0_f32, 24.0_f32));
                                if ui.add(reset_btn).clicked() {
                                    let sel_model = self.config.selected_model.clone();
                                    let in_dev = self.config.input_device.clone();
                                    let out_dev = self.config.output_device.clone();
                                    let mon_dev = self.config.monitor_device.clone();
                                    self.config = AppConfig::default();
                                    self.config.selected_model = sel_model;
                                    self.config.input_device = in_dev;
                                    self.config.output_device = out_dev;
                                    self.config.monitor_device = mon_dev;
                                    changed = true;
                                }
                            });
                        });
                }
            });

            if changed {
                self.sync_config();
            }
        });
    }

    fn start_key_capture(&mut self, target: CaptureTarget) {
        hotkeys::snapshot_supported_keys(&mut self.capture_prev_down);
        self.capture_target = Some(target);
        self.hotkeys.set_recording(true);
    }

    fn draw_keybind_switcher_area(&mut self, ui: &mut egui::Ui) {
        ui.add_space(8.0_f32);
        let div_rect = ui.allocate_space(Vec2::new(ui.available_width(), 4.0_f32)).1;
        ui.painter()
            .rect_filled(div_rect, 2.0_f32, Color32::from_rgba_unmultiplied(31, 42, 36, 26));
        ui.add_space(4.0_f32);

        let hk_state = if self.config.hotkeys_enabled { "ON" } else { "OFF" };
        let cycle_txt = hotkeys::format_keybind(&self.config.cycle_keybind);
        let last_evt = self.hotkeys.last_event();

        ui.horizontal(|ui| {
            let tri_resp = paint_vector_triangle(ui, self.keybinds_expanded, SECTION_HEADER);
            let txt_resp = ui.add(
                egui::Button::new(
                    RichText::new("Voice Switcher & Keybinds")
                        .size(16.0_f32)
                        .strong()
                        .color(SECTION_HEADER),
                )
                .frame(false),
            );
            if tri_resp.clicked() || txt_resp.clicked() {
                self.keybinds_expanded = !self.keybinds_expanded;
            }
            ui.add_space(8.0_f32);
            let mut summary = format!(
                "[{hk_state}] Cycle: {cycle_txt} · {} voices",
                self.config.voice_slots.len()
            );
            if !last_evt.is_empty() {
                summary.push_str(&format!(" · {last_evt}"));
            }
            ui.label(RichText::new(summary).size(11.5_f32).color(TEXT_MUTED));
        });

        if !self.keybinds_expanded {
            return;
        }

        ui.add_space(4.0_f32);
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(248, 250, 253, 230))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 232)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                let mut changed = false;
                let mut next_capture: Option<CaptureTarget> = None;
                let mut apply_slot_now: Option<VoicePresetSlot> = None;
                let mut delete_idx: Option<usize> = None;

                ui.horizontal_wrapped(|ui| {
                    let toggle_lbl = if self.config.hotkeys_enabled {
                        "Hotkeys: ON"
                    } else {
                        "Hotkeys: OFF"
                    };
                    if classic_small_button(ui, toggle_lbl, self.config.hotkeys_enabled).clicked() {
                        self.config.hotkeys_enabled = !self.config.hotkeys_enabled;
                        changed = true;
                    }

                    ui.add_space(6.0_f32);
                    ui.label(RichText::new("Cycle Key:").strong().color(TEXT_DARK));
                    let is_cap_cycle = self.capture_target == Some(CaptureTarget::Cycle);
                    let cap_lbl = if is_cap_cycle {
                        "Press key / Mouse4-5 (Esc=cancel)...".to_string()
                    } else {
                        hotkeys::format_keybind(&self.config.cycle_keybind)
                    };
                    if classic_small_button(ui, &cap_lbl, is_cap_cycle).clicked() {
                        next_capture = Some(CaptureTarget::Cycle);
                    }
                    if self.config.cycle_keybind.is_bound()
                        && classic_small_button(ui, "×", false).clicked()
                    {
                        self.config.cycle_keybind = KeybindSpec::default();
                        changed = true;
                    }

                    ui.add_space(6.0_f32);
                    if ui
                        .checkbox(&mut self.config.hotkey_beep, "Audio beep")
                        .changed()
                    {
                        changed = true;
                    }

                    ui.add_space(6.0_f32);
                    if classic_small_button(ui, "+ Add Voice", false).clicked() {
                        let fallback_id = self
                            .models
                            .first()
                            .map(|m| m.id.clone())
                            .unwrap_or_else(|| self.config.selected_model.clone());
                        self.config.voice_slots.push(VoicePresetSlot {
                            label: String::new(),
                            is_normal_mic: false,
                            model_id: fallback_id,
                            override_pitch: false,
                            pitch_shift: self.config.pitch_shift,
                            direct_key: KeybindSpec::default(),
                            in_cycle: true,
                        });
                        changed = true;
                    }
                });

                ui.add_space(6.0_f32);
                let slot_count = self.config.voice_slots.len();
                let current_pass_through = self.config.pass_through;
                let current_model_id = self.config.selected_model.clone();

                for idx in 0..slot_count {
                    let is_active_slot = {
                        let s = &self.config.voice_slots[idx];
                        if current_pass_through {
                            s.is_normal_mic
                        } else {
                            !s.is_normal_mic && s.model_id == current_model_id
                        }
                    };

                    ui.horizontal(|ui| {
                        let slot = &mut self.config.voice_slots[idx];
                        if ui
                            .checkbox(&mut slot.in_cycle, "")
                            .on_hover_text("Include this voice in Cycle Key rotation")
                            .changed()
                        {
                            changed = true;
                        }

                        let (dot_rect, _) =
                            ui.allocate_exact_size(Vec2::new(10.0_f32, 16.0_f32), Sense::hover());
                        ui.painter().circle_filled(
                            dot_rect.center(),
                            4.0_f32,
                            if is_active_slot {
                                Color32::from_rgb(38, 175, 85)
                            } else {
                                Color32::from_rgb(190, 196, 206)
                            },
                        );

                        let selected_label = if slot.is_normal_mic {
                            "Normal Mic (Pass-Thru)".to_string()
                        } else {
                            self.models
                                .iter()
                                .find(|m| m.id == slot.model_id)
                                .map(|m| format!("{} ({}k)", m.name, m.sample_rate / 1000))
                                .unwrap_or_else(|| slot.model_id.clone())
                        };

                        ComboBox::from_id_salt(format!("hk_slot_combo_{idx}"))
                            .width(175.0_f32)
                            .selected_text(truncate_chars(&selected_label, 24))
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(slot.is_normal_mic, "Normal Mic (Pass-Thru)")
                                    .clicked()
                                {
                                    slot.is_normal_mic = true;
                                    slot.label = "Normal Mic".to_string();
                                    changed = true;
                                }
                                for m in &self.models {
                                    let is_sel = !slot.is_normal_mic && slot.model_id == m.id;
                                    let lbl = format!("{} ({}k)", m.name, m.sample_rate / 1000);
                                    if ui.selectable_label(is_sel, lbl).clicked() {
                                        slot.is_normal_mic = false;
                                        slot.model_id = m.id.clone();
                                        slot.label = m.name.clone();
                                        changed = true;
                                    }
                                }
                            });

                        if !slot.is_normal_mic {
                            if ui
                                .checkbox(&mut slot.override_pitch, "Tune")
                                .on_hover_text("Apply custom pitch shift when switching to this voice")
                                .changed()
                            {
                                changed = true;
                            }
                            ui.add_enabled_ui(slot.override_pitch, |ui| {
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut slot.pitch_shift)
                                            .range(-24.0..=24.0)
                                            .speed(0.5)
                                            .suffix(" st"),
                                    )
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                        } else {
                            ui.label(RichText::new("Dry mic").size(11.0_f32).color(TEXT_MUTED));
                        }

                        let is_cap_slot = self.capture_target == Some(CaptureTarget::Slot(idx));
                        let key_lbl = if is_cap_slot {
                            "Press key...".to_string()
                        } else {
                            hotkeys::format_keybind(&slot.direct_key)
                        };
                        if classic_small_button(ui, &key_lbl, is_cap_slot).clicked() {
                            next_capture = Some(CaptureTarget::Slot(idx));
                        }
                        if slot.direct_key.is_bound()
                            && classic_small_button(ui, "×", false).clicked()
                        {
                            slot.direct_key = KeybindSpec::default();
                            changed = true;
                        }

                        if classic_small_button(ui, "Use", is_active_slot).clicked() {
                            apply_slot_now = Some(slot.clone());
                        }
                        if slot_count > 1 && classic_small_button(ui, "Del", false).clicked() {
                            delete_idx = Some(idx);
                        }
                    });
                }

                if let Some(idx) = delete_idx {
                    self.config.voice_slots.remove(idx);
                    if self.capture_target == Some(CaptureTarget::Slot(idx)) {
                        self.capture_target = None;
                        self.hotkeys.set_recording(false);
                    }
                    changed = true;
                }
                if let Some(slot) = apply_slot_now {
                    let tx = self.engine.clone_sender();
                    let _ = hotkeys::apply_voice_slot(
                        &slot,
                        &mut self.config,
                        &self.models,
                        &tx,
                        &self.engine.telemetry,
                    );
                    changed = true;
                }
                if let Some(target) = next_capture {
                    self.start_key_capture(target);
                }
                if changed {
                    self.sync_config();
                }
            });
    }

    fn draw_config_area(&mut self, ui: &mut egui::Ui) {
        let is_running = self.engine.telemetry.is_running.load(Ordering::Relaxed);
        let (_cv_ms, _rmvpe_ms, rvc_ms, total_ms) = self.engine.telemetry.timings();
        let front_ms = self.engine.telemetry.front_ms();
        let underruns = self.engine.telemetry.underruns.load(Ordering::Relaxed);

        ui.add_space(8.0_f32);
        let div_rect = ui.allocate_space(Vec2::new(ui.available_width(), 4.0_f32)).1;
        ui.painter()
            .rect_filled(div_rect, 2.0_f32, Color32::from_rgba_unmultiplied(31, 42, 36, 26));
        ui.add_space(4.0_f32);

        ui.horizontal(|ui| {
            let tri_resp = paint_vector_triangle(ui, self.config_expanded, SECTION_HEADER);
            let txt_resp = ui.add(
                egui::Button::new(
                    RichText::new("Device & Quality Config")
                        .size(16.0_f32)
                        .strong()
                        .color(SECTION_HEADER),
                )
                .frame(false),
            );
            if tri_resp.clicked() || txt_resp.clicked() {
                self.config_expanded = !self.config_expanded;
            }
        });

        if !self.config_expanded {
            return;
        }

        ui.add_space(4.0_f32);
        let avail_cfg_w = ui.available_width();
        Frame::NONE
            .fill(Color32::from_rgba_unmultiplied(248, 250, 253, 230))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(212, 220, 232)))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(10))
            .show(ui, |ui| {
                let mut changed = false;
                let mut audio_restart_needed = false;

                let inner_w = (avail_cfg_w - 22.0_f32).max(520.0_f32);
                let col_w = ((inner_w - 16.0_f32) * 0.5_f32).max(240.0_f32);
                let combo_w = (col_w - 88.0_f32).max(140.0_f32);

                ui.horizontal_top(|ui| {
                    // Left Config Column: Monitor, Telemetry, and collapsed-by-default Fine DSP/Engine Drawer
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0_f32),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            ui.set_max_width(col_w);
                            cfg_row(ui, "MONITOR", |ui| {
                                if ui
                                    .checkbox(&mut self.config.monitor_enabled, "Enable Monitor")
                                    .changed()
                                {
                                    changed = true;
                                    if is_running {
                                        audio_restart_needed = true;
                                    }
                                }
                            });

                            ui.add_space(4.0_f32);
                            cfg_row(ui, "PERF", |ui| {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!(
                                            "Front {front_ms:.1} | RVC {rvc_ms:.1} | Tot {total_ms:.1} ms | Drop {underruns}"
                                        ))
                                        .monospace()
                                        .size(10.5_f32)
                                        .color(TEXT_DARK),
                                    )
                                    .wrap(),
                                );
                            });

                            ui.add_space(6.0_f32);
                            ui.horizontal(|ui| {
                                let tri_fine =
                                    paint_vector_triangle(ui, self.fine_dsp_expanded, COMPANY_NAVY);
                                let fine_btn = ui.add(
                                    egui::Button::new(
                                        RichText::new("Advanced DSP & Engine Settings")
                                            .size(12.5_f32)
                                            .strong()
                                            .color(COMPANY_NAVY),
                                    )
                                    .frame(false),
                                );
                                if tri_fine.clicked() || fine_btn.clicked() {
                                    self.fine_dsp_expanded = !self.fine_dsp_expanded;
                                }
                            });

                            if self.fine_dsp_expanded {
                                ui.add_space(4.0_f32);
                                cfg_row(ui, "NOISE", |ui| {
                                    if ui
                                        .checkbox(&mut self.config.f0_median_filter, "F0 Median")
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui
                                        .checkbox(&mut self.config.denoiser_enabled, "RNNoise")
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui.checkbox(&mut self.config.input_agc, "AGC").changed() {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "PROTOCOL", |ui| {
                                    if ui
                                        .checkbox(&mut self.config.vtsp_enabled, "VTSP v5")
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui.checkbox(&mut self.config.vocal_comp, "Comp").changed() {
                                        changed = true;
                                    }
                                    if ui
                                        .checkbox(&mut self.config.deesser_enabled, "De-Ess")
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    if ui.checkbox(&mut self.config.fp16_enabled, "FP16").changed() {
                                        changed = true;
                                    }
                                });

                                ui.add_space(4.0_f32);
                                cfg_row(ui, "F0 DET", |ui| {
                                    let is_swift =
                                        !self.config.f0_method.eq_ignore_ascii_case("rmvpe");
                                    if classic_small_button(ui, "swiftf0", is_swift).clicked() {
                                        self.config.f0_method = "swiftf0".to_string();
                                        changed = true;
                                    }
                                    if classic_small_button(ui, "rmvpe", !is_swift).clicked() {
                                        self.config.f0_method = "rmvpe".to_string();
                                        changed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.rmvpe_threshold,
                                                0.005..=0.25,
                                            )
                                            .step_by(0.005),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(4.0_f32);
                                cfg_row(ui, "CHUNK", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.config.chunk_ms, 40..=600)
                                                .suffix(" ms"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "EXTRA", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.config.extra_ms, 80..=3000)
                                                .suffix(" ms"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "FADE", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.crossfade_ms,
                                                10..=80,
                                            )
                                            .suffix(" ms"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "LOOKAHEAD", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.lookahead_ms,
                                                0..=160,
                                            )
                                            .step_by(10.0)
                                            .suffix(" ms"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "RMS", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.rms_mix_rate,
                                                0.0..=1.0,
                                            )
                                            .step_by(0.05),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "HPF", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(&mut self.config.hpf_hz, 0.0..=250.0)
                                                .step_by(5.0)
                                                .suffix(" Hz"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "FORMANT", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.formant_shift,
                                                -4.0..=4.0,
                                            )
                                            .step_by(0.1)
                                            .suffix(" st"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                    let zero_active = self.config.formant_shift.abs() < 0.05;
                                    if classic_small_button(ui, "0", zero_active).clicked() {
                                        self.config.formant_shift = 0.0;
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "CLARITY", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.clarity_db,
                                                0.0..=6.0,
                                            )
                                            .step_by(0.5)
                                            .suffix(" dB"),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });

                                ui.add_space(2.0_f32);
                                cfg_row(ui, "PROTECT", |ui| {
                                    if ui
                                        .add(
                                            egui::Slider::new(
                                                &mut self.config.consonant_protect,
                                                0.0..=0.5,
                                            )
                                            .step_by(0.05),
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                });
                            }
                        },
                    );

                    ui.add_space(14.0_f32);

                    // Right Config Column: WASAPI Device Selection
                    ui.allocate_ui_with_layout(
                        Vec2::new(col_w, 0.0_f32),
                        Layout::top_down(Align::LEFT),
                        |ui| {
                            ui.set_max_width(col_w);
                            cfg_row(ui, "AUDIO", |ui| {
                                let _ = classic_small_button(ui, "WASAPI", true);
                                if classic_small_button(ui, "reload", false).clicked() {
                                    if let Ok(list) = audio::enumerate_devices() {
                                        self.devices = list;
                                    }
                                }
                            });

                            ui.add_space(6.0_f32);
                            cfg_row(ui, "input", |ui| {
                                draw_device_combo(
                                    ui,
                                    "classic_cb_input",
                                    combo_w,
                                    &mut self.config.input_device,
                                    &self.devices.inputs,
                                    self.devices.default_input.as_deref(),
                                    &mut changed,
                                    &mut audio_restart_needed,
                                    is_running,
                                );
                            });

                            ui.add_space(6.0_f32);
                            cfg_row(ui, "output", |ui| {
                                draw_device_combo(
                                    ui,
                                    "classic_cb_output",
                                    combo_w,
                                    &mut self.config.output_device,
                                    &self.devices.outputs,
                                    self.devices.default_output.as_deref(),
                                    &mut changed,
                                    &mut audio_restart_needed,
                                    is_running,
                                );
                            });

                            ui.add_space(6.0_f32);
                            cfg_row(ui, "monitor", |ui| {
                                draw_device_combo(
                                    ui,
                                    "classic_cb_monitor",
                                    combo_w,
                                    &mut self.config.monitor_device,
                                    &self.devices.outputs,
                                    self.devices.default_output.as_deref(),
                                    &mut changed,
                                    &mut audio_restart_needed,
                                    is_running,
                                );
                            });
                        },
                    );
                });

                if changed {
                    self.sync_config();
                }
                if audio_restart_needed {
                    self.engine.send(EngineCommand::RestartAudio);
                }
            });
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{prefix}…")
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_device_combo(
    ui: &mut egui::Ui,
    id_salt: &str,
    combo_w: f32,
    selected: &mut Option<String>,
    devices: &[String],
    default_name: Option<&str>,
    changed: &mut bool,
    audio_restart_needed: &mut bool,
    is_running: bool,
) {
    let label = selected
        .clone()
        .unwrap_or_else(|| format!("Default ({})", default_name.unwrap_or("Auto")));
    ComboBox::from_id_salt(id_salt)
        .width(combo_w)
        .selected_text(truncate_chars(&label, 34))
        .show_ui(ui, |ui| {
            if ui
                .selectable_value(selected, None, "Default (System)")
                .clicked()
            {
                *changed = true;
                *audio_restart_needed = is_running;
            }
            for name in devices {
                if ui.selectable_value(selected, Some(name.clone()), name).clicked() {
                    *changed = true;
                    *audio_restart_needed = is_running;
                }
            }
        });
}

fn char_row(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        ui.allocate_ui(Vec2::new(80.0_f32, 22.0_f32), |ui| {
            ui.label(
                RichText::new(title)
                    .strong()
                    .size(13.0_f32)
                    .color(TEXT_DARK),
            );
        });
        add_contents(ui);
    });
}

fn cfg_row(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        ui.allocate_ui(Vec2::new(74.0_f32, 22.0_f32), |ui| {
            ui.label(
                RichText::new(title)
                    .strong()
                    .size(12.5_f32)
                    .color(ITEM_TITLE),
            );
        });
        add_contents(ui);
    });
}

fn draw_compact_scope(
    ui: &mut egui::Ui,
    width: f32,
    wave_in: &[f32],
    wave_out: &[f32],
    in_db: f32,
    out_db: f32,
    gate_open: bool,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 38.0_f32), Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, 6.0_f32, COMPANY_NAVY);
    painter.rect_stroke(
        rect,
        6.0_f32,
        Stroke::new(1.0_f32, COMPANY_BLUE),
        egui::StrokeKind::Inside,
    );

    let mid_y = rect.center().y - 3.0_f32;
    painter.line_segment(
        [Pos2::new(rect.left(), mid_y), Pos2::new(rect.right(), mid_y)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 30)),
    );

    let plot = |samples: &[f32], col: Color32| {
        if samples.len() < 2 {
            return;
        }
        let n = (samples.len() - 1) as f32;
        let half_h = 15.0_f32;
        let pts: Vec<Pos2> = samples
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let x = rect.left() + 4.0_f32 + (i as f32 / n) * (rect.width() - 8.0_f32);
                let y = mid_y - s.clamp(-1.0_f32, 1.0_f32) * half_h;
                Pos2::new(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.3_f32, col)));
    };

    plot(wave_in, Color32::from_rgb(100, 210, 255));
    plot(wave_out, Color32::from_rgb(120, 240, 160));

    let norm_out = ((out_db + 72.0_f32) / 72.0_f32).clamp(0.0_f32, 1.0_f32);
    let meter_rect = Rect::from_min_size(
        Pos2::new(rect.left() + 6.0_f32, rect.bottom() - 8.0_f32),
        Vec2::new((rect.width() - 12.0_f32) * norm_out, 3.5_f32),
    );
    painter.rect_filled(meter_rect, 2.0_f32, Color32::from_rgb(120, 240, 160));

    painter.text(
        Pos2::new(rect.left() + 6.0_f32, rect.top() + 8.0_f32),
        egui::Align2::LEFT_CENTER,
        format!("in {in_db:.0}dB | out {out_db:.0}dB"),
        egui::FontId::monospace(9.5_f32),
        Color32::from_rgb(225, 232, 245),
    );
    painter.circle_filled(
        Pos2::new(rect.right() - 10.0_f32, rect.top() + 8.0_f32),
        3.5_f32,
        if gate_open {
            Color32::from_rgb(80, 230, 130)
        } else {
            Color32::from_rgb(120, 130, 150)
        },
    );
}

impl eframe::App for VoiceThingApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.updater.restart_requested() {
            let _ = self.config.save();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }

        let hk_rev = self.hotkeys.revision();
        if hk_rev != self.last_hotkey_rev {
            self.last_hotkey_rev = hk_rev;
            if let Ok(guard) = self.engine.config.read() {
                self.config.pass_through = guard.pass_through;
                self.config.selected_model = guard.selected_model.clone();
                self.config.pitch_shift = guard.pitch_shift;
            }
        }

        if let Some(target) = self.capture_target {
            if let Some(evt) = hotkeys::poll_capture_keybind(&mut self.capture_prev_down) {
                self.capture_target = None;
                self.hotkeys.set_recording(false);
                if let KeyCaptureEvent::Captured(spec) = evt {
                    match target {
                        CaptureTarget::Cycle => self.config.cycle_keybind = spec,
                        CaptureTarget::Slot(idx) => {
                            if let Some(slot) = self.config.voice_slots.get_mut(idx) {
                                slot.direct_key = spec;
                            }
                        }
                    }
                    self.sync_config();
                }
            }
        }

        if let Some(dirty_at) = self.dirty_config_at {
            if dirty_at.elapsed() >= Duration::from_millis(400) {
                let _ = self.config.save();
                self.dirty_config_at = None;
            }
        }

        egui::CentralPanel::default()
            .frame(
                Frame::NONE
                    .fill(Color32::WHITE)
                    .inner_margin(Margin::symmetric(22, 12)),
            )
            .show(ctx, |ui| {
                let bg_painter = ui.painter().with_clip_rect(ctx.screen_rect());
                paint_corner_ribbons(ctx.screen_rect(), &bg_painter);
                let content_w = (ctx.screen_rect().width() - 60.0_f32).max(580.0_f32);
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.set_max_width(content_w);
                        self.draw_top_header(ctx, ui);
                        self.draw_update_banner(ui);
                        self.draw_model_slot_area(ctx, ui);
                        self.draw_character_area(ctx, ui);
                        self.draw_keybind_switcher_area(ui);
                        self.draw_config_area(ui);
                    });
            });

        let is_running = self.engine.telemetry.is_running.load(Ordering::Relaxed);
        let is_ready = self.engine.telemetry.is_ready.load(Ordering::Relaxed);
        let updater_busy = matches!(
            self.updater.status(),
            UpdateStatus::Checking
                | UpdateStatus::Downloading(_)
                | UpdateStatus::ReadyToRestart(_)
        );
        let interval = if is_running || !is_ready || self.capture_target.is_some() || updater_busy {
            Duration::from_millis(16)
        } else {
            Duration::from_millis(100)
        };
        ctx.request_repaint_after(interval);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.hotkeys.shutdown();
        let _ = self.config.save();
        self.engine.shutdown();
    }
}
