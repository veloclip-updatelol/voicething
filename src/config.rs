use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybindSpec {
    pub vk: u16,
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
}

impl KeybindSpec {
    pub fn is_bound(&self) -> bool {
        self.vk != 0
    }
}

pub const DEFAULT_UPDATE_REPO: &str = velo_update_engine::VOICETHING_GITHUB_REPO;

fn default_true() -> bool {
    true
}

fn default_update_repo() -> String {
    DEFAULT_UPDATE_REPO.to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoicePresetSlot {
    pub label: String,
    pub is_normal_mic: bool,
    pub model_id: String,
    pub override_pitch: bool,
    pub pitch_shift: f32,
    pub direct_key: KeybindSpec,
    #[serde(default = "default_true")]
    pub in_cycle: bool,
}

impl Default for VoicePresetSlot {
    fn default() -> Self {
        Self {
            label: String::new(),
            is_normal_mic: false,
            model_id: String::new(),
            override_pitch: false,
            pitch_shift: 0.0,
            direct_key: KeybindSpec::default(),
            in_cycle: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub selected_model: String,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub monitor_device: Option<String>,
    pub pitch_shift: f32,
    pub formant_shift: f32,
    pub clarity_db: f32,
    pub consonant_protect: f32,
    pub vocal_comp: bool,
    pub vtsp_enabled: bool,
    pub input_gain: f32,
    pub output_gain: f32,
    pub monitor_gain: f32,
    pub monitor_enabled: bool,
    pub pass_through: bool,
    pub noise_gate_db: f32,
    pub hpf_hz: f32,
    pub chunk_ms: u32,
    pub extra_ms: u32,
    pub crossfade_ms: u32,
    pub rms_mix_rate: f32,
    pub f0_median_filter: bool,
    pub rmvpe_threshold: f32,
    pub f0_method: String,
    pub fp16_enabled: bool,
    pub denoiser_enabled: bool,
    pub deesser_enabled: bool,
    pub input_agc: bool,
    pub lookahead_ms: u32,
    pub quality_balance: f32,
    #[serde(default = "default_legacy_config_version")]
    pub config_version: u32,
    #[serde(default = "default_true")]
    pub hotkeys_enabled: bool,
    #[serde(default)]
    pub cycle_keybind: KeybindSpec,
    #[serde(default)]
    pub voice_slots: Vec<VoicePresetSlot>,
    #[serde(default = "default_true")]
    pub hotkey_beep: bool,
    #[serde(default = "default_update_repo")]
    pub update_repo: String,
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
}

fn default_legacy_config_version() -> u32 {
    0
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            selected_model: "egirl".to_string(),
            input_device: None,
            output_device: None,
            monitor_device: None,
            pitch_shift: 0.0,
            formant_shift: 0.0,
            clarity_db: 0.0,
            consonant_protect: 0.0,
            vocal_comp: false,
            vtsp_enabled: false,
            input_gain: 1.0,
            output_gain: 1.0,
            monitor_gain: 0.7,
            monitor_enabled: false,
            pass_through: false,
            noise_gate_db: -58.0,
            hpf_hz: 50.0,
            chunk_ms: 160,
            extra_ms: 1800,
            crossfade_ms: 16,
            rms_mix_rate: 0.25,
            f0_median_filter: false,
            rmvpe_threshold: 0.03,
            f0_method: "rmvpe".to_string(),
            fp16_enabled: true,
            denoiser_enabled: false,
            deesser_enabled: false,
            input_agc: false,
            lookahead_ms: 80,
            quality_balance: 0.75,
            config_version: 5,
            hotkeys_enabled: true,
            cycle_keybind: KeybindSpec::default(),
            voice_slots: Vec::new(),
            hotkey_beep: true,
            update_repo: default_update_repo(),
            auto_check_updates: true,
        }
    }
}

impl AppConfig {
    pub fn sanitize(&mut self) {
        if self.selected_model.trim().is_empty() {
            self.selected_model = "egirl".to_string();
        }
        self.pitch_shift = clamp_finite(self.pitch_shift, -24.0, 24.0, 0.0);
        self.formant_shift = clamp_finite(self.formant_shift, -4.0, 4.0, 0.0);
        self.clarity_db = clamp_finite(self.clarity_db, 0.0, 6.0, 0.0);
        self.consonant_protect = clamp_finite(self.consonant_protect, 0.0, 0.5, 0.0);
        self.input_gain = clamp_finite(self.input_gain, 0.0, 4.0, 1.0);
        self.output_gain = clamp_finite(self.output_gain, 0.0, 4.0, 1.0);
        self.monitor_gain = clamp_finite(self.monitor_gain, 0.0, 4.0, 0.7);
        self.noise_gate_db = clamp_finite(self.noise_gate_db, -100.0, 0.0, -58.0);
        self.hpf_hz = clamp_finite(self.hpf_hz, 0.0, 250.0, 50.0);
        self.chunk_ms = self.chunk_ms.clamp(40, 600);
        self.extra_ms = self.extra_ms.clamp(80, 3000);
        self.crossfade_ms = self.crossfade_ms.clamp(10, 80);
        if self.crossfade_ms >= self.chunk_ms {
            self.crossfade_ms = (self.chunk_ms / 2).max(10);
        }
        self.lookahead_ms = self.lookahead_ms.clamp(0, 160);
        self.quality_balance = clamp_finite(self.quality_balance, 0.0, 1.0, 0.75);
        self.rms_mix_rate = clamp_finite(self.rms_mix_rate, 0.0, 1.0, 0.25);
        self.rmvpe_threshold = clamp_finite(self.rmvpe_threshold, 0.005, 0.25, 0.03);
        let f0_lower = self.f0_method.trim().to_ascii_lowercase();
        self.f0_method = if f0_lower == "rmvpe" {
            "rmvpe".to_string()
        } else {
            "swiftf0".to_string()
        };
        for slot in &mut self.voice_slots {
            slot.pitch_shift = clamp_finite(slot.pitch_shift, -24.0, 24.0, 0.0);
        }
        if self.update_repo.trim().is_empty() {
            self.update_repo = default_update_repo();
        }
    }

    pub fn rvc_left_ctx_frames(&self) -> usize {
        (12.0 + 52.0 * self.quality_balance.clamp(0.0, 1.0)).round() as usize
    }

    pub fn quality_tier_label(&self) -> &'static str {
        let q = self.quality_balance;
        if q < 0.15 {
            "Max Speed"
        } else if q < 0.40 {
            "Fast"
        } else if q < 0.65 {
            "Balanced"
        } else if q < 0.88 {
            "Studio"
        } else {
            "Max Quality"
        }
    }

    pub fn estimated_latency_ms(&self) -> u32 {
        self.chunk_ms + self.lookahead_ms + self.crossfade_ms + 25
    }

    pub fn apply_quality_balance(&mut self, balance: f32) {
        let q = clamp_finite(balance, 0.0, 1.0, 0.75);
        self.quality_balance = q;
        self.fp16_enabled = true;
        self.input_agc = false;
        self.denoiser_enabled = false;
        self.vocal_comp = false;
        self.config_version = 5;
        if q < 0.15 {
            self.f0_method = "swiftf0".to_string();
            self.vtsp_enabled = true;
            self.chunk_ms = 60;
            self.extra_ms = 320;
            self.lookahead_ms = 10;
            self.crossfade_ms = 12;
            self.f0_median_filter = true;
            self.rms_mix_rate = 0.35;
            self.consonant_protect = 0.20;
            self.deesser_enabled = true;
            self.clarity_db = 0.5;
            self.hpf_hz = 60.0;
        } else if q < 0.40 {
            self.f0_method = "swiftf0".to_string();
            self.vtsp_enabled = true;
            self.chunk_ms = 80;
            self.extra_ms = 480;
            self.lookahead_ms = 20;
            self.crossfade_ms = 14;
            self.f0_median_filter = true;
            self.rms_mix_rate = 0.35;
            self.consonant_protect = 0.20;
            self.deesser_enabled = true;
            self.clarity_db = 0.5;
            self.hpf_hz = 55.0;
        } else if q < 0.65 {
            self.f0_method = "rmvpe".to_string();
            self.vtsp_enabled = true;
            self.chunk_ms = 120;
            self.extra_ms = 800;
            self.lookahead_ms = 50;
            self.crossfade_ms = 16;
            self.f0_median_filter = false;
            self.rms_mix_rate = 0.25;
            self.consonant_protect = 0.10;
            self.deesser_enabled = false;
            self.clarity_db = 0.0;
            self.hpf_hz = 50.0;
        } else if q < 0.88 {
            self.f0_method = "rmvpe".to_string();
            self.vtsp_enabled = false;
            self.chunk_ms = 160;
            self.extra_ms = 1800;
            self.lookahead_ms = 80;
            self.crossfade_ms = 16;
            self.f0_median_filter = false;
            self.rms_mix_rate = 0.25;
            self.consonant_protect = 0.0;
            self.deesser_enabled = false;
            self.clarity_db = 0.0;
            self.hpf_hz = 50.0;
        } else {
            self.f0_method = "rmvpe".to_string();
            self.vtsp_enabled = false;
            self.chunk_ms = 240;
            self.extra_ms = 2560;
            self.lookahead_ms = 100;
            self.crossfade_ms = 16;
            self.f0_median_filter = false;
            self.rms_mix_rate = 0.20;
            self.consonant_protect = 0.0;
            self.deesser_enabled = false;
            self.clarity_db = 0.0;
            self.hpf_hz = 50.0;
        }
    }

    pub fn load_from(path: &Path) -> Self {
        let mut cfg = fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<AppConfig>(&s).ok())
            .unwrap_or_default();
        if cfg.config_version < 5 {
            cfg.apply_quality_balance(cfg.quality_balance);
            cfg.noise_gate_db = cfg.noise_gate_db.min(-56.0);
            cfg.config_version = 5;
        }
        cfg.sanitize();
        cfg
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create config directory: {e}"))?;
        }
        let mut copy = self.clone();
        copy.sanitize();
        let json = serde_json::to_string_pretty(&copy)
            .map_err(|e| format!("Failed to serialize config: {e}"))?;
        fs::write(path, json).map_err(|e| format!("Failed to write config: {e}"))
    }

    pub fn load() -> Self {
        Self::load_from(&config_file_path())
    }

    pub fn save(&self) -> Result<(), String> {
        self.save_to(&config_file_path())
    }
}

fn clamp_finite(val: f32, min: f32, max: f32, default: f32) -> f32 {
    if val.is_finite() {
        val.clamp(min, max)
    } else {
        default
    }
}

pub fn app_data_dir() -> PathBuf {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("VoiceThingStudio");
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("VoiceThingStudioData");
        }
    }
    PathBuf::from("VoiceThingStudioData")
}

pub fn config_file_path() -> PathBuf {
    app_data_dir().join("config.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_clamps_ranges() {
        let mut cfg = AppConfig {
            selected_model: "  ".into(),
            pitch_shift: 99.0,
            formant_shift: -20.0,
            clarity_db: 15.0,
            consonant_protect: 5.0,
            input_gain: f32::NAN,
            chunk_ms: 20,
            crossfade_ms: 999,
            rms_mix_rate: -1.0,
            f0_method: "invalid".into(),
            ..Default::default()
        };
        cfg.sanitize();
        assert_eq!(cfg.selected_model, "egirl");
        assert_eq!(cfg.pitch_shift, 24.0);
        assert_eq!(cfg.formant_shift, -4.0);
        assert_eq!(cfg.clarity_db, 6.0);
        assert_eq!(cfg.consonant_protect, 0.5);
        assert_eq!(cfg.input_gain, 1.0);
        assert_eq!(cfg.chunk_ms, 40);
        assert_eq!(cfg.crossfade_ms, 20);
        assert_eq!(cfg.rms_mix_rate, 0.0);
        assert_eq!(cfg.f0_method, "swiftf0");
    }

    #[test]
    fn round_trip_file_io() {
        let temp_dir = std::env::temp_dir().join("voicething_studio_cfg_test");
        let path = temp_dir.join("config.json");
        let _ = fs::remove_file(&path);

        let cfg = AppConfig {
            selected_model: "GOTHMOMMY".into(),
            input_device: Some("Mic".into()),
            output_device: Some("CABLE Input".into()),
            pitch_shift: 4.5,
            monitor_enabled: true,
            ..Default::default()
        };
        cfg.save_to(&path).unwrap();
        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded, cfg);

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn legacy_config_migrates_to_v5_cleanly() {
        let temp_dir = std::env::temp_dir().join("voicething_studio_v5_mig_test");
        let path = temp_dir.join("config.json");
        let _ = fs::create_dir_all(&temp_dir);
        let legacy_json = r#"{
            "selected_model": "KasumiVA",
            "pitch_shift": 12.0,
            "quality_balance": 1.0,
            "f0_method": "swiftf0",
            "vtsp_enabled": true,
            "denoiser_enabled": true,
            "noise_gate_db": -45.0
        }"#;
        fs::write(&path, legacy_json).unwrap();
        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded.config_version, 5);
        assert_eq!(loaded.selected_model, "KasumiVA");
        assert_eq!(loaded.pitch_shift, 12.0);
        assert_eq!(loaded.f0_method, "rmvpe");
        assert!(!loaded.vtsp_enabled);
        assert!(!loaded.denoiser_enabled);
        assert_eq!(loaded.extra_ms, 2560);
        assert!(loaded.noise_gate_db <= -56.0);
        assert!(loaded.hotkeys_enabled);
        assert!(loaded.hotkey_beep);
        assert!(!loaded.cycle_keybind.is_bound());
        assert!(loaded.voice_slots.is_empty());
        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn keybind_and_voice_slots_round_trip() {
        let temp_dir = std::env::temp_dir().join("voicething_studio_hotkey_cfg_test");
        let path = temp_dir.join("config.json");
        let _ = fs::remove_file(&path);

        let cfg = AppConfig {
            hotkeys_enabled: true,
            hotkey_beep: false,
            cycle_keybind: KeybindSpec {
                vk: 0x77,
                ctrl: true,
                alt: false,
                shift: false,
            },
            voice_slots: vec![
                VoicePresetSlot {
                    label: "Normal Mic".into(),
                    is_normal_mic: true,
                    direct_key: KeybindSpec {
                        vk: 0x05,
                        ctrl: false,
                        alt: false,
                        shift: false,
                    },
                    in_cycle: true,
                    ..Default::default()
                },
                VoicePresetSlot {
                    label: String::new(),
                    is_normal_mic: false,
                    model_id: "main_egirl_vc".into(),
                    override_pitch: true,
                    pitch_shift: 12.0,
                    direct_key: KeybindSpec::default(),
                    in_cycle: true,
                },
            ],
            ..Default::default()
        };
        cfg.save_to(&path).unwrap();
        let loaded = AppConfig::load_from(&path);
        assert_eq!(loaded, cfg);

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
