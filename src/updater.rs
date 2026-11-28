use flate2::read::GzDecoder;
use serde::Deserialize;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Deserialize)]
pub struct GhAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: String,
    pub title: String,
    pub notes: String,
    pub html_url: String,
    pub asset_name: String,
    pub download_url: String,
    pub asset_size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateStatus {
    Idle,
    Checking,
    UpToDate(String),
    NoReleases,
    Available(ReleaseInfo),
    Downloading(String),
    ReadyToRestart(String),
    Error(String),
}

pub fn parse_semver(s: &str) -> Option<(u32, u32, u32)> {
    let trimmed = s.trim().trim_start_matches(['v', 'V']);
    let core = trimmed
        .split(['-', '+'])
        .next()
        .map(str::trim)
        .filter(|x| !x.is_empty())?;
    let mut parts = core.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").parse().ok()?;
    let patch: u32 = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(remote_tag: &str, current: &str) -> bool {
    match (parse_semver(remote_tag), parse_semver(current)) {
        (Some(r), Some(c)) => r > c,
        _ => false,
    }
}

pub fn select_release_asset(assets: &[GhAsset]) -> Option<GhAsset> {
    if let Some(a) = assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("VoiceThingStudio.exe"))
    {
        return Some(a.clone());
    }
    if let Some(a) = assets.iter().find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower.ends_with(".exe") && lower.contains("voicething")
    }) {
        return Some(a.clone());
    }
    assets
        .iter()
        .find(|a| {
            let lower = a.name.to_ascii_lowercase();
            lower.ends_with(".exe.gz") && lower.contains("voicething")
        })
        .cloned()
}

fn new_curl_cmd() -> Command {
    let mut cmd = Command::new("curl.exe");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

pub fn open_url_in_browser(url: &str) {
    let mut cmd = Command::new("cmd");
    cmd.args(["/c", "start", "", url]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let _ = cmd.spawn();
}

pub fn check_latest_release(repo: &str) -> UpdateStatus {
    let clean_repo = repo.trim().trim_matches('/');
    if clean_repo.is_empty() || !clean_repo.contains('/') {
        return UpdateStatus::Error("Invalid update repository (expected owner/repo)".to_string());
    }

    let url = format!("https://api.github.com/repos/{clean_repo}/releases/latest");
    let ua = format!("VoiceThingStudio/{}", env!("CARGO_PKG_VERSION"));
    let output = match new_curl_cmd()
        .args([
            "-sSL",
            "--max-time",
            "15",
            "-w",
            "\n%{http_code}",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            &format!("User-Agent: {ua}"),
            &url,
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => return UpdateStatus::Error(format!("Failed to launch curl.exe: {e}")),
    };

    if !output.status.success() {
        let err_msg = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return UpdateStatus::Error(if err_msg.is_empty() {
            "Network error checking GitHub updates".to_string()
        } else {
            format!("Network error: {err_msg}")
        });
    }

    let full = String::from_utf8_lossy(&output.stdout);
    let (body, code_str) = match full.rsplit_once('\n') {
        Some((b, c)) => (b.trim(), c.trim()),
        None => ("", full.trim()),
    };

    match code_str {
        "404" => UpdateStatus::NoReleases,
        "403" | "429" => {
            UpdateStatus::Error("GitHub API rate limit reached; try again later".to_string())
        }
        "200" => {
            let rel: GhRelease = match serde_json::from_str(body) {
                Ok(r) => r,
                Err(e) => {
                    return UpdateStatus::Error(format!("Failed to parse GitHub response: {e}"))
                }
            };
            let current_ver = env!("CARGO_PKG_VERSION");
            if !is_newer_version(&rel.tag_name, current_ver) {
                return UpdateStatus::UpToDate(rel.tag_name);
            }
            let Some(asset) = select_release_asset(&rel.assets) else {
                return UpdateStatus::Error(format!(
                    "Release {} has no VoiceThingStudio.exe asset",
                    rel.tag_name
                ));
            };
            let version = rel
                .tag_name
                .trim()
                .trim_start_matches(['v', 'V'])
                .to_string();
            let title = if rel.name.trim().is_empty() {
                rel.tag_name.clone()
            } else {
                rel.name.clone()
            };
            let html_url = if rel.html_url.trim().is_empty() {
                format!("https://github.com/{clean_repo}/releases/latest")
            } else {
                rel.html_url.clone()
            };
            UpdateStatus::Available(ReleaseInfo {
                tag: rel.tag_name,
                version,
                title,
                notes: rel.body,
                html_url,
                asset_name: asset.name,
                download_url: asset.browser_download_url,
                asset_size: asset.size,
            })
        }
        other => UpdateStatus::Error(format!("GitHub returned HTTP {other}")),
    }
}

pub fn download_and_stage_update(release: &ReleaseInfo) -> Result<PathBuf, String> {
    let exe_path =
        std::env::current_exe().map_err(|e| format!("Failed to locate current exe: {e}"))?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| "Current exe has no parent folder".to_string())?;

    let tmp_dl = exe_dir.join("VoiceThingStudio.exe.download");
    let staged = exe_dir.join("VoiceThingStudio.exe.update");
    let _ = fs::remove_file(&tmp_dl);
    let _ = fs::remove_file(&staged);

    let ua = format!("VoiceThingStudio/{}", env!("CARGO_PKG_VERSION"));
    let out = new_curl_cmd()
        .args([
            "-fSL",
            "--retry",
            "2",
            "--max-time",
            "180",
            "-H",
            &format!("User-Agent: {ua}"),
            "-o",
            &tmp_dl.to_string_lossy(),
            &release.download_url,
        ])
        .output()
        .map_err(|e| format!("Failed to launch curl.exe: {e}"))?;

    if !out.status.success() {
        let _ = fs::remove_file(&tmp_dl);
        let msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if msg.is_empty() {
            "Download failed".to_string()
        } else {
            format!("Download failed: {msg}")
        });
    }

    if release.asset_size > 0 {
        let got_len = fs::metadata(&tmp_dl).map(|m| m.len()).unwrap_or(0);
        if got_len != release.asset_size {
            let _ = fs::remove_file(&tmp_dl);
            return Err(format!(
                "Incomplete download ({got_len} of {} bytes)",
                release.asset_size
            ));
        }
    }

    if release.asset_name.to_ascii_lowercase().ends_with(".gz") {
        let gz_bytes = fs::read(&tmp_dl).map_err(|e| format!("Read error: {e}"))?;
        let _ = fs::remove_file(&tmp_dl);
        let mut dec = GzDecoder::new(gz_bytes.as_slice());
        let mut exe_bytes = Vec::with_capacity(8 * 1024 * 1024);
        dec.read_to_end(&mut exe_bytes)
            .map_err(|e| format!("Decompress error: {e}"))?;
        fs::write(&staged, &exe_bytes).map_err(|e| format!("Write staged exe error: {e}"))?;
    } else {
        fs::rename(&tmp_dl, &staged).map_err(|e| format!("Stage rename error: {e}"))?;
    }

    let head = fs::read(&staged).map_err(|e| format!("Failed to read staged exe: {e}"))?;
    if head.len() < 1_000_000 || &head[..2] != b"MZ" {
        let _ = fs::remove_file(&staged);
        return Err("Downloaded update is not a valid Windows executable".to_string());
    }

    Ok(staged)
}

pub fn cleanup_old_exe() {
    let Ok(exe_path) = std::env::current_exe() else {
        return;
    };
    let Some(exe_dir) = exe_path.parent() else {
        return;
    };
    for name in [
        "VoiceThingStudio.exe.old",
        "VoiceThingStudio.exe.update",
        "VoiceThingStudio.exe.download",
        "_apply_update.bat",
    ] {
        let p = exe_dir.join(name);
        if p.is_file() {
            let _ = fs::remove_file(p);
        }
    }
}

pub fn apply_self_replace_and_relaunch(staged_exe: &Path) -> Result<(), String> {
    let exe_path =
        std::env::current_exe().map_err(|e| format!("Failed to locate current exe: {e}"))?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| "Current exe has no parent folder".to_string())?;
    let old_exe = exe_dir.join("VoiceThingStudio.exe.old");
    let _ = fs::remove_file(&old_exe);

    // Windows NTFS allows renaming a running executable without any .bat helper.
    fs::rename(&exe_path, &old_exe)
        .map_err(|e| format!("Failed to move running exe aside: {e}"))?;

    if let Err(e) = fs::rename(staged_exe, &exe_path) {
        let _ = fs::rename(&old_exe, &exe_path);
        return Err(format!("Failed to install staged update: {e}"));
    }

    if let Err(e) = Command::new(&exe_path).current_dir(exe_dir).spawn() {
        return Err(format!("Update applied, but relaunch failed: {e}"));
    }

    Ok(())
}

pub struct UpdaterController {
    status: Arc<Mutex<UpdateStatus>>,
    busy: Arc<AtomicBool>,
    restart_requested: Arc<AtomicBool>,
}

impl UpdaterController {
    pub fn new() -> Self {
        Self {
            status: Arc::new(Mutex::new(UpdateStatus::Idle)),
            busy: Arc::new(AtomicBool::new(false)),
            restart_requested: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn status(&self) -> UpdateStatus {
        self.status
            .lock()
            .map(|g| g.clone())
            .unwrap_or(UpdateStatus::Idle)
    }

    pub fn restart_requested(&self) -> bool {
        self.restart_requested.load(Ordering::Acquire)
    }

    pub fn check_async(&self, repo: String) {
        if self.busy.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Ok(mut g) = self.status.lock() {
            *g = UpdateStatus::Checking;
        }
        let status_arc = Arc::clone(&self.status);
        let busy_arc = Arc::clone(&self.busy);
        thread::spawn(move || {
            let res = check_latest_release(&repo);
            if let Ok(mut g) = status_arc.lock() {
                *g = res;
            }
            busy_arc.store(false, Ordering::Release);
        });
    }

    pub fn install_async(&self, release: ReleaseInfo) {
        if self.busy.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Ok(mut g) = self.status.lock() {
            *g = UpdateStatus::Downloading(format!("Downloading {}...", release.tag));
        }
        let status_arc = Arc::clone(&self.status);
        let busy_arc = Arc::clone(&self.busy);
        let restart_arc = Arc::clone(&self.restart_requested);
        thread::spawn(move || {
            let outcome = (|| -> Result<String, String> {
                let staged = download_and_stage_update(&release)?;
                apply_self_replace_and_relaunch(&staged)?;
                Ok(format!("Restarting into {}...", release.tag))
            })();
            match outcome {
                Ok(msg) => {
                    if let Ok(mut g) = status_arc.lock() {
                        *g = UpdateStatus::ReadyToRestart(msg);
                    }
                    restart_arc.store(true, Ordering::Release);
                }
                Err(e) => {
                    if let Ok(mut g) = status_arc.lock() {
                        *g = UpdateStatus::Error(e);
                    }
                    busy_arc.store(false, Ordering::Release);
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_compares_semver_tags() {
        assert_eq!(parse_semver("v5.1.0"), Some((5, 1, 0)));
        assert_eq!(parse_semver("5.2"), Some((5, 2, 0)));
        assert_eq!(parse_semver("v6.0.1-beta"), Some((6, 0, 1)));
        assert!(is_newer_version("v5.2.0", "5.1.0"));
        assert!(is_newer_version("5.1.1", "5.1.0"));
        assert!(!is_newer_version("v5.1.0", "5.1.0"));
        assert!(!is_newer_version("v5.0.9", "5.1.0"));
    }

    #[test]
    fn selects_preferred_release_asset() {
        let assets = vec![
            GhAsset {
                name: "VoiceThingStudio.exe.gz".into(),
                browser_download_url: "https://example.com/gz".into(),
                size: 100,
            },
            GhAsset {
                name: "VoiceThingStudio.exe".into(),
                browser_download_url: "https://example.com/exe".into(),
                size: 200,
            },
        ];
        assert_eq!(
            select_release_asset(&assets).map(|a| a.name),
            Some("VoiceThingStudio.exe".to_string())
        );

        let gz_only = vec![GhAsset {
            name: "VoiceThingStudio-v5.2.0.exe.gz".into(),
            browser_download_url: "https://example.com/gz".into(),
            size: 100,
        }];
        assert_eq!(
            select_release_asset(&gz_only).map(|a| a.name),
            Some("VoiceThingStudio-v5.2.0.exe.gz".to_string())
        );
    }

    #[test]
    fn cleanup_old_exe_does_not_panic() {
        cleanup_old_exe();
    }
}
