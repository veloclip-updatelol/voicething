use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct RvcModelInfo {
    pub id: String,
    pub name: String,
    pub onnx_path: PathBuf,
    pub icon_path: Option<PathBuf>,
    pub sample_rate: u32,
    #[allow(dead_code)]
    pub embedder: String,
    pub is_user_model: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParamsJson {
    #[serde(default)]
    name: String,
    #[serde(default)]
    terms_of_use_url: String,
    #[serde(default)]
    model_file: String,
    #[serde(default)]
    is_onnx: bool,
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
    #[serde(default = "default_embedder")]
    embedder: String,
    #[serde(default)]
    user_imported: bool,
}

fn default_sample_rate() -> u32 {
    48000
}

fn default_embedder() -> String {
    "hubert_base_l12".to_string()
}

pub fn locate_models_root() -> Result<PathBuf, String> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("models"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models"));
            if let Some(p1) = dir.parent() {
                candidates.push(p1.join("models"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("models"));
                }
            }
        }
    }
    candidates.push(PathBuf::from(
        r"c:\Users\maria\Desktop\Voicething\voicething-rs\models",
    ));

    candidates
        .into_iter()
        .find(|p| p.join("core").is_dir() && p.join("rvc").is_dir())
        .ok_or_else(|| "Could not find models/core and models/rvc directory".to_string())
}

#[derive(Debug, Clone)]
pub struct CoreModelPaths {
    pub cv_fp16: Option<PathBuf>,
    pub cv_fp32: PathBuf,
    pub swift_f0: Option<PathBuf>,
    pub rmvpe: PathBuf,
}

pub fn resolve_core_models() -> Result<CoreModelPaths, String> {
    let root = locate_models_root()?;
    let core = root.join("core");
    let cv_fp32 = core.join("contentvec-f.onnx");
    let rmvpe = core.join("rmvpe_20231006.onnx");
    if !cv_fp32.is_file() {
        return Err(format!("Missing ContentVec model: {}", cv_fp32.display()));
    }
    if !rmvpe.is_file() {
        return Err(format!("Missing RMVPE model: {}", rmvpe.display()));
    }
    let cv_fp16_path = core.join("contentvec-h.onnx");
    let cv_fp16 = cv_fp16_path.is_file().then_some(cv_fp16_path);
    let swift_path = core.join("swift_f0.onnx");
    let swift_f0 = swift_path.is_file().then_some(swift_path);

    Ok(CoreModelPaths {
        cv_fp16,
        cv_fp32,
        swift_f0,
        rmvpe,
    })
}

#[allow(dead_code)]
pub fn core_model_paths() -> Result<(PathBuf, PathBuf), String> {
    let c = resolve_core_models()?;
    Ok((c.cv_fp32, c.rmvpe))
}

pub fn discover_rvc_models() -> Result<Vec<RvcModelInfo>, String> {
    let rvc_dir = locate_models_root()?.join("rvc");
    discover_rvc_models_in(&rvc_dir)
}

pub fn discover_rvc_models_in(rvc_dir: &Path) -> Result<Vec<RvcModelInfo>, String> {
    let entries = fs::read_dir(rvc_dir)
        .map_err(|e| format!("Failed to read RVC models directory {}: {e}", rvc_dir.display()))?;

    let mut models = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let id = entry.file_name().to_string_lossy().to_string();
        let params_path = dir.join("params.json");
        if !params_path.is_file() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&params_path) else {
            continue;
        };
        let Ok(params) = serde_json::from_str::<ParamsJson>(&raw) else {
            continue;
        };
        if !params.is_onnx || params.model_file.trim().is_empty() {
            continue;
        }
        let onnx_path = dir.join(&params.model_file);
        if !onnx_path.is_file() {
            continue;
        }

        let clean_name = params
            .name
            .trim()
            .strip_suffix(" onnx")
            .unwrap_or(params.name.trim())
            .to_string();
        let display_name = if clean_name.is_empty() {
            id.clone()
        } else {
            clean_name
        };

        let is_user_model = params.user_imported || params.terms_of_use_url.trim().is_empty();
        let icon_path = find_icon_in_dir(&dir);
        models.push(RvcModelInfo {
            id,
            name: display_name,
            onnx_path,
            icon_path,
            sample_rate: if params.sample_rate > 0 {
                params.sample_rate
            } else {
                48000
            },
            embedder: params.embedder,
            is_user_model,
        });
    }

    models.sort_by(|a, b| {
        b.is_user_model
            .cmp(&a.is_user_model)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });

    Ok(models)
}

pub fn import_onnx_model(src_path: &Path, sample_rate: u32) -> Result<RvcModelInfo, String> {
    if !src_path.is_file() {
        return Err(format!("Selected ONNX file does not exist: {}", src_path.display()));
    }
    let stem = src_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Invalid ONNX filename".to_string())?;

    let sanitized_id: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();

    let rvc_dir = locate_models_root()?.join("rvc");
    let mut target_dir = rvc_dir.join(&sanitized_id);
    let mut suffix = 2usize;
    while target_dir.exists() {
        target_dir = rvc_dir.join(format!("{sanitized_id}_{suffix}"));
        suffix += 1;
    }

    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Failed to create model folder: {e}"))?;

    let file_name = src_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "Invalid ONNX filename".to_string())?
        .to_string();
    let dst_onnx = target_dir.join(&file_name);
    fs::copy(src_path, &dst_onnx).map_err(|e| format!("Failed to copy ONNX model: {e}"))?;

    let id = target_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&sanitized_id)
        .to_string();

    let params = ParamsJson {
        name: stem.to_string(),
        terms_of_use_url: String::new(),
        model_file: file_name,
        is_onnx: true,
        sample_rate,
        embedder: "hubert_base_l12".to_string(),
        user_imported: true,
    };
    let json = serde_json::to_string_pretty(&params)
        .map_err(|e| format!("Failed to serialize params.json: {e}"))?;
    fs::write(target_dir.join("params.json"), json)
        .map_err(|e| format!("Failed to write params.json: {e}"))?;

    Ok(RvcModelInfo {
        id,
        name: stem.to_string(),
        onnx_path: dst_onnx,
        icon_path: None,
        sample_rate,
        embedder: params.embedder,
        is_user_model: true,
    })
}

pub fn import_model_file(src_path: &Path, fallback_onnx_sr: u32) -> Result<RvcModelInfo, String> {
    if !src_path.is_file() {
        return Err(format!("Selected model file does not exist: {}", src_path.display()));
    }
    let ext = src_path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "onnx" {
        return import_onnx_model(src_path, fallback_onnx_sr);
    }
    if ext != "pth" {
        return Err("Unsupported model format (please select a .pth or .onnx RVC model)".to_string());
    }

    let stem = src_path
        .file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Invalid .pth filename".to_string())?;

    let sanitized_id: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();

    let rvc_dir = locate_models_root()?.join("rvc");
    let mut target_dir = rvc_dir.join(&sanitized_id);
    let mut suffix = 2usize;
    while target_dir.exists() {
        target_dir = rvc_dir.join(format!("{sanitized_id}_{suffix}"));
        suffix += 1;
    }

    fs::create_dir_all(&target_dir)
        .map_err(|e| format!("Failed to create model folder: {e}"))?;

    let onnx_filename = format!("{sanitized_id}.onnx");
    let dst_onnx = target_dir.join(&onnx_filename);

    let sample_rate = match crate::pth_import::convert_pth_to_onnx(src_path, &dst_onnx, &rvc_dir) {
        Ok(sr) => sr,
        Err(e) => {
            let _ = fs::remove_dir_all(&target_dir);
            return Err(e);
        }
    };

    let id = target_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&sanitized_id)
        .to_string();

    let params = ParamsJson {
        name: stem.to_string(),
        terms_of_use_url: String::new(),
        model_file: onnx_filename,
        is_onnx: true,
        sample_rate,
        embedder: "hubert_base_l12".to_string(),
        user_imported: true,
    };
    let json = serde_json::to_string_pretty(&params)
        .map_err(|e| format!("Failed to serialize params.json: {e}"))?;
    if let Err(e) = fs::write(target_dir.join("params.json"), json) {
        let _ = fs::remove_dir_all(&target_dir);
        return Err(format!("Failed to write params.json: {e}"));
    }

    Ok(RvcModelInfo {
        id,
        name: stem.to_string(),
        onnx_path: dst_onnx,
        icon_path: None,
        sample_rate,
        embedder: params.embedder,
        is_user_model: true,
    })
}

fn is_supported_icon_ext(ext: &str) -> bool {
    matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
}

fn find_icon_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut imgs: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(is_supported_icon_ext)
        })
        .collect();
    imgs.sort();
    imgs.iter()
        .find(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("icon"))
        })
        .cloned()
        .or_else(|| imgs.into_iter().next())
}

pub fn set_model_icon(model_id: &str, src_img: &Path) -> Result<PathBuf, String> {
    if !src_img.is_file() {
        return Err(format!("Selected image does not exist: {}", src_img.display()));
    }
    let ext = src_img
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|e| is_supported_icon_ext(e))
        .ok_or_else(|| "Unsupported image format (use .png, .jpg, or .jpeg)".to_string())?;

    let model_dir = locate_models_root()?.join("rvc").join(model_id);
    if !model_dir.is_dir() {
        return Err(format!("Model directory does not exist: {}", model_dir.display()));
    }

    if let Ok(entries) = fs::read_dir(&model_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("icon"))
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(is_supported_icon_ext)
            {
                let _ = fs::remove_file(p);
            }
        }
    }

    let dst = model_dir.join(format!("icon.{ext}"));
    fs::copy(src_img, &dst).map_err(|e| format!("Failed to copy icon: {e}"))?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_user_and_sample_models_with_user_first() {
        let models = discover_rvc_models().unwrap();
        assert!(models.len() >= 9, "expected at least 9 ONNX models, found {}", models.len());
        let user_count = models.iter().filter(|m| m.is_user_model).count();
        assert!(user_count >= 4);
        assert!(models[0].is_user_model);
        assert!(models.iter().any(|m| m.id == "egirl" && m.sample_rate == 48000));
        assert!(models.iter().any(|m| m.id == "GOTHMOMMY" && m.sample_rate == 32000));
        assert!(models.iter().any(|m| m.id == "KasumiVA" && m.sample_rate == 32000));
        assert!(models.iter().any(|m| m.id == "model" && m.sample_rate == 40000));
        assert!(models
            .iter()
            .find(|m| m.id == "amitaro")
            .and_then(|m| m.icon_path.as_ref())
            .is_some());
    }
}
