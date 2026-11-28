use crate::audio::AudioDeviceList;
use crate::config::{self, AppConfig};
use crate::engine::Telemetry;
use crate::models::{self, RvcModelInfo};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub fn crash_log_path() -> PathBuf {
    config::app_data_dir().join("crash.log")
}

pub fn install_panic_hook() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown location".to_string());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "non-string panic payload".to_string()
        };
        let entry = format!(
            "=== VoiceThing Studio v{} PANIC ===\nLocation: {location}\nMessage: {payload}\n",
            env!("CARGO_PKG_VERSION")
        );
        let path = crash_log_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&path, &entry);
        default_hook(info);
    }));
}

fn run_nvidia_smi(args: &[&str]) -> String {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(args);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            if out.status.success() {
                if stdout.is_empty() {
                    "(empty)".to_string()
                } else {
                    stdout
                }
            } else {
                format!("(exit {}) {stderr} {stdout}", out.status)
            }
        }
        Err(e) => format!("(unavailable: {e})"),
    }
}

fn list_dir_files(dir: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return vec![format!("(cannot read {})", dir.display())];
    };
    let mut items: Vec<(String, u64)> = entries
        .flatten()
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            if meta.is_file() {
                Some((e.file_name().to_string_lossy().to_string(), meta.len()))
            } else {
                None
            }
        })
        .collect();
    items.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    if items.is_empty() {
        vec!["(empty)".to_string()]
    } else {
        items
            .into_iter()
            .map(|(n, sz)| format!("{n} ({sz} bytes)"))
            .collect()
    }
}

pub fn build_diagnostics_report(
    cfg: &AppConfig,
    models: &[RvcModelInfo],
    devices: &AudioDeviceList,
    telemetry: Option<&Telemetry>,
) -> String {
    let mut out = String::with_capacity(8192);
    let exe_path = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "(unknown)".to_string());
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let cwd = std::env::current_dir()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "(unknown)".to_string());
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);

    out.push_str("=== VoiceThing Studio Diagnostics Report ===\n");
    out.push_str(&format!("Version: {}\n", env!("CARGO_PKG_VERSION")));
    out.push_str(&format!("Executable: {exe_path}\n"));
    out.push_str(&format!("CWD: {cwd}\n"));
    out.push_str(&format!("CPU Threads: {threads}\n"));
    out.push_str(&format!(
        "Config File: {}\n\n",
        config::config_file_path().display()
    ));

    out.push_str("=== GPU (nvidia-smi) ===\n");
    out.push_str(&run_nvidia_smi(&[
        "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,pstate,clocks.gr",
        "--format=csv",
    ]));
    out.push('\n');
    out.push_str("--- Compute Apps ---\n");
    out.push_str(&run_nvidia_smi(&[
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv",
    ]));
    out.push_str("\n\n");

    out.push_str("=== Neural Engine & Telemetry ===\n");
    if let Some(t) = telemetry {
        let ep = t.active_ep.lock().map(|g| g.clone()).unwrap_or_default();
        let prec = t.cv_precision.lock().map(|g| g.clone()).unwrap_or_default();
        let act_m = t.active_model.lock().map(|g| g.clone()).unwrap_or_default();
        let status = t.status_text.lock().map(|g| g.clone()).unwrap_or_default();
        let cuda_err = t
            .cuda_init_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| "None".to_string());
        let stream_info = t
            .audio_stream_info
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        let (cv_ms, f0_ms, rvc_ms, total_ms) = t.timings();
        let front_ms = t.front_ms();
        out.push_str(&format!("active_ep: {ep}\n"));
        out.push_str(&format!("cv_precision: {prec}\n"));
        out.push_str(&format!("active_model: {act_m}\n"));
        out.push_str(&format!("cuda_init_error: {cuda_err}\n"));
        out.push_str(&format!(
            "is_ready: {} | is_running: {} | gate_open: {}\n",
            t.is_ready.load(Ordering::Relaxed),
            t.is_running.load(Ordering::Relaxed),
            t.gate_open.load(Ordering::Relaxed)
        ));
        out.push_str(&format!("status_text: {status}\n"));
        out.push_str(&format!("audio_stream_info: {stream_info}\n"));
        out.push_str(&format!(
            "in_db: {:.1} | out_db: {:.1} | f0_hz: {:.1} | underruns: {}\n",
            t.in_db(),
            t.out_db(),
            t.f0_hz(),
            t.underruns.load(Ordering::Relaxed)
        ));
        out.push_str(&format!(
            "last_timings_ms: cv={cv_ms:.2} f0={f0_ms:.2} front={front_ms:.2} rvc={rvc_ms:.2} total={total_ms:.2}\n\n",
        ));
    } else {
        out.push_str("(offline CLI diagnostics export — no live GUI engine running)\n\n");
    }

    out.push_str("=== Runtime DLLs (<exe_dir>\\runtime) ===\n");
    if let Some(dir) = &exe_dir {
        for line in list_dir_files(&dir.join("runtime")) {
            out.push_str(&format!("  {line}\n"));
        }
    }
    out.push('\n');

    out.push_str("=== ORT Cache (%LOCALAPPDATA%\\VoiceThingStudio\\ort_cache) ===\n");
    for line in list_dir_files(&config::app_data_dir().join("ort_cache")) {
        out.push_str(&format!("  {line}\n"));
    }
    out.push('\n');

    out.push_str("=== Audio Devices (WASAPI) ===\n");
    out.push_str(&format!(
        "Default Input: {}\n",
        devices.default_input.as_deref().unwrap_or("(none)")
    ));
    for d in &devices.inputs {
        out.push_str(&format!("  [IN]  {d}\n"));
    }
    out.push_str(&format!(
        "Default Output: {}\n",
        devices.default_output.as_deref().unwrap_or("(none)")
    ));
    for d in &devices.outputs {
        out.push_str(&format!("  [OUT] {d}\n"));
    }
    out.push('\n');

    out.push_str("=== Installed Models ===\n");
    match models::locate_models_root() {
        Ok(root) => {
            out.push_str(&format!("models_root: {}\n", root.display()));
            out.push_str("Core models:\n");
            for line in list_dir_files(&root.join("core")) {
                out.push_str(&format!("  {line}\n"));
            }
        }
        Err(e) => out.push_str(&format!("models_root error: {e}\n")),
    }
    out.push_str(&format!("RVC models ({}):\n", models.len()));
    for m in models {
        let sz = fs::metadata(&m.onnx_path).map(|x| x.len()).unwrap_or(0);
        out.push_str(&format!(
            "  id={} | name={} | sr={} | user={} | bytes={sz} | path={}\n",
            m.id,
            m.name,
            m.sample_rate,
            m.is_user_model,
            m.onnx_path.display()
        ));
    }
    out.push('\n');

    out.push_str("=== AppConfig ===\n");
    match serde_json::to_string_pretty(cfg) {
        Ok(json) => out.push_str(&json),
        Err(e) => out.push_str(&format!("(serialize error: {e})")),
    }
    out.push_str("\n\n");

    if let Some(t) = telemetry {
        out.push_str("=== Recent Event Log ===\n");
        if let Ok(logs) = t.event_log.lock() {
            if logs.is_empty() {
                out.push_str("  (empty)\n");
            } else {
                for line in logs.iter() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
        }
        out.push('\n');

        out.push_str("=== Recent Live Chunk Telemetry ===\n");
        if let Ok(chunks) = t.chunk_history.lock() {
            if chunks.is_empty() {
                out.push_str("  (no chunks processed yet — click 'start' and speak for a few seconds before exporting)\n");
            } else {
                for line in chunks.iter() {
                    out.push_str(&format!("  {line}\n"));
                }
            }
        }
        out.push('\n');
    }

    let crash_path = crash_log_path();
    out.push_str("=== Previous Crash Log ===\n");
    if crash_path.is_file() {
        match fs::read_to_string(&crash_path) {
            Ok(c) => out.push_str(&c),
            Err(e) => out.push_str(&format!("(read error: {e})\n")),
        }
    } else {
        out.push_str("(no crash.log found)\n");
    }

    out
}

pub fn diagnostics_output_path() -> PathBuf {
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let desktop = PathBuf::from(profile).join("Desktop");
        if desktop.is_dir() {
            return desktop.join("VoiceThing_Diagnostics.txt");
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("VoiceThing_Diagnostics.txt");
        }
    }
    PathBuf::from("VoiceThing_Diagnostics.txt")
}

pub fn export_diagnostics_to_desktop(
    cfg: &AppConfig,
    models: &[RvcModelInfo],
    devices: &AudioDeviceList,
    telemetry: Option<&Telemetry>,
    reveal_in_explorer: bool,
) -> Result<PathBuf, String> {
    let report = build_diagnostics_report(cfg, models, devices, telemetry);
    let out_path = diagnostics_output_path();
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create folder {}: {e}", parent.display()))?;
    }
    fs::write(&out_path, report)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))?;

    if reveal_in_explorer {
        let mut cmd = Command::new("explorer.exe");
        cmd.arg(format!("/select,{}", out_path.display()));
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let _ = cmd.spawn();
    }

    Ok(out_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_non_empty_diagnostics_report() {
        let cfg = AppConfig::default();
        let devices = AudioDeviceList::default();
        let report = build_diagnostics_report(&cfg, &[], &devices, None);
        assert!(report.contains("VoiceThing Studio Diagnostics Report"));
        assert!(report.contains(env!("CARGO_PKG_VERSION")));
        assert!(report.contains("=== Runtime DLLs"));
        assert!(report.contains("=== Audio Devices (WASAPI) ==="));
        assert!(report.contains("=== AppConfig ==="));
    }
}
