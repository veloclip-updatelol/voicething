use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub use velo_update_engine::{
    is_newer_version, open_url_in_browser, parse_semver_strict as parse_semver, GhAsset,
    ReleaseInfo, UpdateProfile, UpdateStatus,
};

pub fn voicething_profile() -> UpdateProfile {
    UpdateProfile::voicething(env!("CARGO_PKG_VERSION"))
}

#[allow(dead_code)]
pub fn select_release_asset(assets: &[GhAsset]) -> Option<GhAsset> {
    velo_update_engine::pick_release_asset(assets, &voicething_profile())
}

pub fn check_latest_release(repo: &str) -> UpdateStatus {
    velo_update_engine::check_updates(&voicething_profile(), repo).status
}

#[allow(dead_code)]
pub fn download_and_stage_update(release: &ReleaseInfo) -> Result<PathBuf, String> {
    let profile = voicething_profile();
    let expected_size = (release.asset_size > 0).then_some(release.asset_size);
    velo_update_engine::download_and_stage(
        &profile,
        &release.download_url,
        Some(&release.asset_name),
        expected_size,
        release.expected_sha256.as_deref(),
        None,
    )
}

pub fn cleanup_old_exe() {
    velo_update_engine::cleanup_old_artifacts(&voicething_profile());
}

#[allow(dead_code)]
pub fn apply_self_replace_and_relaunch(staged_exe: &Path) -> Result<(), String> {
    let exe_path =
        std::env::current_exe().map_err(|e| format!("Failed to locate current exe: {e}"))?;
    velo_update_engine::apply_update_and_relaunch(
        &voicething_profile(),
        staged_exe,
        &exe_path,
        std::process::id(),
        true,
    )
    .map(|_| ())
}

pub struct UpdaterController(velo_update_engine::UpdaterController);

impl UpdaterController {
    pub fn new() -> Self {
        Self(velo_update_engine::UpdaterController::new(
            voicething_profile(),
        ))
    }

    pub fn status(&self) -> UpdateStatus {
        self.0.status()
    }

    pub fn restart_requested(&self) -> bool {
        self.0.restart_requested()
    }

    pub fn check_async(&self, repo: String) {
        self.0.check_async(repo);
    }

    pub fn install_async(&self, release: ReleaseInfo) {
        self.0.install_async(release);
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
                digest: None,
            },
            GhAsset {
                name: "VoiceThingStudio.exe".into(),
                browser_download_url: "https://example.com/exe".into(),
                size: 200,
                digest: None,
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
            digest: None,
        }];
        assert_eq!(
            select_release_asset(&gz_only).map(|a| a.name),
            Some("VoiceThingStudio-v5.2.0.exe.gz".to_string())
        );
    }

    #[test]
    fn default_repo_matches_voicething_feed() {
        assert_eq!(voicething_profile().default_repo, "veloclip-updatelol/voicething");
    }

    #[test]
    fn cleanup_old_exe_does_not_panic() {
        cleanup_old_exe();
    }
}
