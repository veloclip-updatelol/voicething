use crate::config::{AppConfig, KeybindSpec, VoicePresetSlot};
use crate::engine::{EngineCommand, Telemetry};
use crate::models::RvcModelInfo;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(target_os = "windows")]
use windows::Win32::System::Diagnostics::Debug::Beep;
#[cfg(target_os = "windows")]
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

pub const SUPPORTED_VKS: &[u16] = &[
    0x04, // Mouse3
    0x05, // Mouse4
    0x06, // Mouse5
    0x09, // Tab
    0x14, // CapsLock
    0x20, // Space
    0x21, 0x22, 0x23, 0x24, // PgUp, PgDn, End, Home
    0x2D, 0x2E, // Ins, Del
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, // 0..9
    0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, // A..M
    0x4E, 0x4F, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, // N..Z
    0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, // Numpad 0..9
    0x6A, 0x6B, 0x6D, 0x6E, 0x6F, // Numpad * + - . /
    0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B, // F1..F12
    0xBA, 0xBB, 0xBC, 0xBD, 0xBE, 0xBF, 0xC0, // ; = , - . / `
    0xDB, 0xDC, 0xDD, 0xDE, // [ \ ] '
];

pub fn vk_name(vk: u16) -> String {
    match vk {
        0 => "Unbound".to_string(),
        0x04 => "Mouse3".to_string(),
        0x05 => "Mouse4".to_string(),
        0x06 => "Mouse5".to_string(),
        0x09 => "Tab".to_string(),
        0x14 => "CapsLock".to_string(),
        0x20 => "Space".to_string(),
        0x21 => "PgUp".to_string(),
        0x22 => "PgDn".to_string(),
        0x23 => "End".to_string(),
        0x24 => "Home".to_string(),
        0x2D => "Ins".to_string(),
        0x2E => "Del".to_string(),
        0x30..=0x39 => ((vk as u8) as char).to_string(),
        0x41..=0x5A => ((vk as u8) as char).to_string(),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x6A => "Num*".to_string(),
        0x6B => "Num+".to_string(),
        0x6D => "Num-".to_string(),
        0x6E => "Num.".to_string(),
        0x6F => "Num/".to_string(),
        0x70..=0x7B => format!("F{}", vk - 0x70 + 1),
        0xBA => ";".to_string(),
        0xBB => "=".to_string(),
        0xBC => ",".to_string(),
        0xBD => "-".to_string(),
        0xBE => ".".to_string(),
        0xBF => "/".to_string(),
        0xC0 => "`".to_string(),
        0xDB => "[".to_string(),
        0xDC => "\\".to_string(),
        0xDD => "]".to_string(),
        0xDE => "'".to_string(),
        _ => format!("VK_{vk:02X}"),
    }
}

pub fn format_keybind(bind: &KeybindSpec) -> String {
    if !bind.is_bound() {
        return "Unbound".to_string();
    }
    let mut parts = Vec::with_capacity(4);
    if bind.ctrl {
        parts.push("Ctrl".to_string());
    }
    if bind.alt {
        parts.push("Alt".to_string());
    }
    if bind.shift {
        parts.push("Shift".to_string());
    }
    parts.push(vk_name(bind.vk));
    parts.join("+")
}

#[cfg(target_os = "windows")]
fn is_vk_down(vk: u16) -> bool {
    unsafe { (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 }
}

#[cfg(not(target_os = "windows"))]
fn is_vk_down(_vk: u16) -> bool {
    false
}

fn current_modifiers() -> (bool, bool, bool) {
    let ctrl = is_vk_down(0x11) || is_vk_down(0xA2) || is_vk_down(0xA3);
    let alt = is_vk_down(0x12) || is_vk_down(0xA4) || is_vk_down(0xA5);
    let shift = is_vk_down(0x10) || is_vk_down(0xA0) || is_vk_down(0xA1);
    (ctrl, alt, shift)
}

pub fn snapshot_supported_keys(dst: &mut [bool; 256]) {
    *dst = [false; 256];
    dst[0x1B] = is_vk_down(0x1B);
    for &vk in SUPPORTED_VKS {
        dst[vk as usize] = is_vk_down(vk);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyCaptureEvent {
    Captured(KeybindSpec),
    Cancelled,
}

pub fn poll_capture_keybind(prev_down: &mut [bool; 256]) -> Option<KeyCaptureEvent> {
    let esc_down = is_vk_down(0x1B);
    let esc_pressed = esc_down && !prev_down[0x1B];
    prev_down[0x1B] = esc_down;
    if esc_pressed {
        return Some(KeyCaptureEvent::Cancelled);
    }

    let (ctrl, alt, shift) = current_modifiers();
    for &vk in SUPPORTED_VKS {
        let down = is_vk_down(vk);
        let rising = down && !prev_down[vk as usize];
        prev_down[vk as usize] = down;
        if rising {
            return Some(KeyCaptureEvent::Captured(KeybindSpec {
                vk,
                ctrl,
                alt,
                shift,
            }));
        }
    }
    None
}

pub fn next_cycle_slot_index(
    slots: &[VoicePresetSlot],
    pass_through: bool,
    selected_model: &str,
) -> Option<usize> {
    let cycle_indices: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.in_cycle)
        .map(|(i, _)| i)
        .collect();
    if cycle_indices.is_empty() {
        return None;
    }

    let current_pos = cycle_indices.iter().position(|&idx| {
        let s = &slots[idx];
        if pass_through {
            s.is_normal_mic
        } else {
            !s.is_normal_mic && s.model_id == selected_model
        }
    });

    match current_pos {
        Some(pos) => Some(cycle_indices[(pos + 1) % cycle_indices.len()]),
        None => Some(cycle_indices[0]),
    }
}

fn play_switch_beep(is_normal_mic: bool) {
    #[cfg(target_os = "windows")]
    {
        let freq = if is_normal_mic { 520 } else { 880 };
        thread::spawn(move || unsafe {
            let _ = Beep(freq, 45);
        });
    }
    #[cfg(not(target_os = "windows"))]
    let _ = is_normal_mic;
}

pub fn apply_voice_slot(
    slot: &VoicePresetSlot,
    cfg: &mut AppConfig,
    models: &[RvcModelInfo],
    cmd_tx: &mpsc::Sender<EngineCommand>,
    telemetry: &Telemetry,
) -> String {
    let label = if slot.is_normal_mic {
        cfg.pass_through = true;
        telemetry.set_status("Normal Mic (Pass-Thru)");
        if cfg.hotkey_beep {
            play_switch_beep(true);
        }
        if slot.label.trim().is_empty() {
            "Normal Mic".to_string()
        } else {
            slot.label.clone()
        }
    } else {
        cfg.pass_through = false;
        let switched_model = cfg.selected_model != slot.model_id;
        cfg.selected_model = slot.model_id.clone();
        if slot.override_pitch {
            cfg.pitch_shift = slot.pitch_shift.clamp(-24.0, 24.0);
        }
        let target_model = models.iter().find(|m| m.id == slot.model_id);
        if let Some(m) = target_model {
            if switched_model {
                let _ = cmd_tx.send(EngineCommand::SwitchModel(m.clone()));
            } else {
                telemetry.set_status(format!("Voice: {}", m.name));
            }
            if cfg.hotkey_beep {
                play_switch_beep(false);
            }
            m.name.clone()
        } else {
            telemetry.set_status(format!("Voice model '{}' not found", slot.model_id));
            slot.model_id.clone()
        }
    };
    cfg.sanitize();
    label
}

pub struct HotkeyController {
    models: Arc<RwLock<Vec<RvcModelInfo>>>,
    recording: Arc<AtomicBool>,
    revision: Arc<AtomicU64>,
    last_event: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl HotkeyController {
    pub fn spawn(
        config: Arc<RwLock<AppConfig>>,
        cmd_tx: mpsc::Sender<EngineCommand>,
        telemetry: Arc<Telemetry>,
        initial_models: Vec<RvcModelInfo>,
    ) -> Self {
        let models = Arc::new(RwLock::new(initial_models));
        let recording = Arc::new(AtomicBool::new(false));
        let revision = Arc::new(AtomicU64::new(0));
        let last_event = Arc::new(Mutex::new(String::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let m_arc = Arc::clone(&models);
        let rec_arc = Arc::clone(&recording);
        let rev_arc = Arc::clone(&revision);
        let evt_arc = Arc::clone(&last_event);
        let stop_arc = Arc::clone(&stop);

        let worker = thread::spawn(move || {
            let mut prev_down = [false; 256];
            let mut last_trigger = Instant::now() - Duration::from_secs(1);

            while !stop_arc.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(15));
                if rec_arc.load(Ordering::Relaxed) {
                    snapshot_supported_keys(&mut prev_down);
                    continue;
                }

                let (enabled, cycle_key, slots, pass_through, selected_model) = {
                    let guard = config.read().unwrap();
                    (
                        guard.hotkeys_enabled,
                        guard.cycle_keybind,
                        guard.voice_slots.clone(),
                        guard.pass_through,
                        guard.selected_model.clone(),
                    )
                };

                if !enabled || slots.is_empty() {
                    snapshot_supported_keys(&mut prev_down);
                    continue;
                }

                let (ctrl, alt, shift) = current_modifiers();
                let mut rising_vks = [false; 256];
                for &vk in SUPPORTED_VKS {
                    let down = is_vk_down(vk);
                    if down && !prev_down[vk as usize] {
                        rising_vks[vk as usize] = true;
                    }
                    prev_down[vk as usize] = down;
                }

                if last_trigger.elapsed() < Duration::from_millis(150) {
                    continue;
                }

                let matches_bind = |bind: &KeybindSpec| -> bool {
                    bind.is_bound()
                        && rising_vks[bind.vk as usize]
                        && bind.ctrl == ctrl
                        && bind.alt == alt
                        && bind.shift == shift
                };

                let chosen_idx = slots
                    .iter()
                    .position(|s| matches_bind(&s.direct_key))
                    .or_else(|| {
                        if matches_bind(&cycle_key) {
                            next_cycle_slot_index(&slots, pass_through, &selected_model)
                        } else {
                            None
                        }
                    });

                if let Some(idx) = chosen_idx {
                    last_trigger = Instant::now();
                    let slot = &slots[idx];
                    let model_list = m_arc.read().unwrap().clone();
                    let (label, cfg_snapshot) = {
                        let mut guard = config.write().unwrap();
                        let lbl = apply_voice_slot(slot, &mut guard, &model_list, &cmd_tx, &telemetry);
                        (lbl, guard.clone())
                    };
                    rev_arc.fetch_add(1, Ordering::Release);
                    if let Ok(mut g) = evt_arc.lock() {
                        *g = format!("Switched -> {label}");
                    }
                    let _ = cfg_snapshot.save();
                }
            }
        });

        Self {
            models,
            recording,
            revision,
            last_event,
            stop,
            worker: Some(worker),
        }
    }

    pub fn set_recording(&self, active: bool) {
        self.recording.store(active, Ordering::Release);
    }

    pub fn update_models(&self, new_models: Vec<RvcModelInfo>) {
        if let Ok(mut guard) = self.models.write() {
            *guard = new_models;
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn last_event(&self) -> String {
        self.last_event
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HotkeyController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_keybinds_cleanly() {
        assert_eq!(format_keybind(&KeybindSpec::default()), "Unbound");
        assert_eq!(
            format_keybind(&KeybindSpec {
                vk: 0x05,
                ctrl: false,
                alt: false,
                shift: false
            }),
            "Mouse4"
        );
        assert_eq!(
            format_keybind(&KeybindSpec {
                vk: 0x77,
                ctrl: true,
                alt: false,
                shift: true
            }),
            "Ctrl+Shift+F8"
        );
    }

    #[test]
    fn cycles_slots_skipping_disabled_and_wrapping() {
        let slots = vec![
            VoicePresetSlot {
                label: "Normal Mic".into(),
                is_normal_mic: true,
                in_cycle: true,
                ..Default::default()
            },
            VoicePresetSlot {
                model_id: "skipped_model".into(),
                in_cycle: false,
                ..Default::default()
            },
            VoicePresetSlot {
                model_id: "main_egirl_vc".into(),
                in_cycle: true,
                ..Default::default()
            },
            VoicePresetSlot {
                model_id: "GOTHMOMMY".into(),
                in_cycle: true,
                ..Default::default()
            },
        ];

        assert_eq!(next_cycle_slot_index(&slots, true, "main_egirl_vc"), Some(2));
        assert_eq!(next_cycle_slot_index(&slots, false, "main_egirl_vc"), Some(3));
        assert_eq!(next_cycle_slot_index(&slots, false, "GOTHMOMMY"), Some(0));
        assert_eq!(next_cycle_slot_index(&slots, false, "other"), Some(0));
    }
}
