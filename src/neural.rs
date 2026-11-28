use crate::config;
use crate::dsp::{clean_f0_contour, quantize_f0_rvc};
use crate::models::{CoreModelPaths, RvcModelInfo};
use crate::vtsp::{
    align_f0_subframe, apply_cv_layernorm_anchor, normalize_analysis_window, upsample_contentvec_2x,
    F0Grid, FrameAcousticStats, VtspSession,
};
use crate::win_sys;
use half::f16;
use ndarray::{s, Array1, Array2, Array3, Ix3};
use ort::{
    environment::Environment,
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorElementType, TensorRef, ValueType},
};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

const RVC_LRU_CAPACITY: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F0Engine {
    SwiftF0,
    Rmvpe,
}

impl F0Engine {
    pub fn from_str_name(s: &str) -> Self {
        if s.trim().eq_ignore_ascii_case("rmvpe") {
            Self::Rmvpe
        } else {
            Self::SwiftF0
        }
    }

    pub fn to_grid(self) -> F0Grid {
        match self {
            Self::SwiftF0 => F0Grid::SwiftF0,
            Self::Rmvpe => F0Grid::Rmvpe,
        }
    }
}

pub struct InferResult {
    pub audio: Vec<f32>,
    pub model_sr: u32,
    pub mean_f0_hz: f32,
    pub cv_ms: f32,
    pub f0_ms: f32,
    pub front_ms: f32,
    pub rvc_ms: f32,
    pub rvc_frames: usize,
}

struct CachedRvc {
    session: Session,
    sample_rate: u32,
    name: String,
    last_used: u64,
}

struct CvJob {
    wave: Array2<f32>,
}

struct RmJob {
    wave: Array2<f32>,
    thresh: Array1<f32>,
}

struct SwiftJob {
    wave: Array2<f32>,
    conf_thresh: f32,
}

pub struct NeuralEngine {
    env: Environment,
    core_models: CoreModelPaths,
    cv_tx: Option<mpsc::Sender<CvJob>>,
    cv_res_rx: mpsc::Receiver<Result<(Array3<f32>, f32), String>>,
    cv_handle: Option<JoinHandle<()>>,
    rm_tx: Option<mpsc::Sender<RmJob>>,
    rm_res_rx: Option<mpsc::Receiver<Result<(Vec<f32>, f32), String>>>,
    rm_handle: Option<JoinHandle<()>>,
    swift_tx: Option<mpsc::Sender<SwiftJob>>,
    swift_res_rx: Option<mpsc::Receiver<Result<(Vec<f32>, f32), String>>>,
    swift_handle: Option<JoinHandle<()>>,
    rvc_cache: HashMap<String, CachedRvc>,
    active_rvc_id: String,
    lru_tick: u64,
    use_cuda: bool,
    cache_dir: PathBuf,
    model_sample_rate: u32,
    active_ep: String,
    active_model_name: String,
    cv_precision: String,
    cuda_init_error: Option<String>,
}

impl Drop for NeuralEngine {
    fn drop(&mut self) {
        // Drop all senders first so worker threads unblock and exit cleanly
        drop(self.cv_tx.take());
        drop(self.rm_tx.take());
        drop(self.swift_tx.take());
        if let Some(h) = self.cv_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.rm_handle.take() {
            let _ = h.join();
        }
        if let Some(h) = self.swift_handle.take() {
            let _ = h.join();
        }
    }
}

fn build_cuda_ep() -> ep::ExecutionProviderDispatch {
    ep::CUDA::default()
        .with_device_id(0)
        .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested)
        .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
        .with_conv_max_workspace(true)
        .with_conv1d_pad_to_nc1d(true)
        .with_tf32(true)
        .build()
        .error_on_failure()
}

fn build_raw_session(
    env: &Environment,
    model_path: &Path,
    use_cuda: bool,
    write_opt_path: Option<&Path>,
    intra_threads: usize,
) -> Result<Session, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Failed to create ORT session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| format!("Failed to set ORT optimization level: {e}"))?
        .with_memory_pattern(true)
        .map_err(|e| format!("Failed to enable ORT memory pattern: {e}"))?
        .with_intra_threads(intra_threads)
        .map_err(|e| format!("Failed to set ORT intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set ORT inter threads: {e}"))?;

    if use_cuda {
        builder = builder
            .with_execution_providers([build_cuda_ep()])
            .map_err(|e| format!("CUDA EP error for {}: {e}", model_path.display()))?;
    }

    if let Some(opt_path) = write_opt_path {
        builder = builder
            .with_optimized_model_path(opt_path)
            .map_err(|e| format!("Failed to set optimized model path: {e}"))?;
    }

    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("Failed to load {}: {e}", model_path.display()))
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    use_cuda: bool,
    cache_dir: &Path,
) -> Result<Session, String> {
    let file_len = fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let ep_tag = if use_cuda { "cuda" } else { "cpu" };
    let cache_path = cache_dir.join(format!("{stem}_{file_len}_{ep_tag}_v4.opt.onnx"));

    if cache_path.is_file() && fs::metadata(&cache_path).map(|m| m.len() > 1024).unwrap_or(false) {
        if let Ok(cached_session) = build_raw_session(env, &cache_path, use_cuda, None, 2) {
            return Ok(cached_session);
        }
        let _ = fs::remove_file(&cache_path);
    }

    let opt_target = if fs::create_dir_all(cache_dir).is_ok() {
        Some(cache_path.as_path())
    } else {
        None
    };

    match build_raw_session(env, model_path, use_cuda, opt_target, 2) {
        Ok(session) => Ok(session),
        Err(first_err) => {
            if opt_target.is_some() {
                let _ = fs::remove_file(&cache_path);
                build_raw_session(env, model_path, use_cuda, None, 2)
            } else {
                Err(first_err)
            }
        }
    }
}

fn outlet_is_f16(dtype: &ValueType) -> bool {
    matches!(
        dtype,
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        }
    )
}

fn spawn_cv_worker(
    mut session: Session,
) -> (
    mpsc::Sender<CvJob>,
    mpsc::Receiver<Result<(Array3<f32>, f32), String>>,
    JoinHandle<()>,
    String,
) {
    let (in_name, in_is_f16) = session
        .inputs()
        .first()
        .map(|o| (o.name().to_string(), outlet_is_f16(o.dtype())))
        .unwrap_or_else(|| ("audio".to_string(), false));

    let (out_name, out_is_f16) = session
        .outputs()
        .iter()
        .find(|o| o.name() == "unit12")
        .or_else(|| {
            session.outputs().iter().find(|o| {
                matches!(
                    o.dtype(),
                    ValueType::Tensor { shape, .. } if shape.last().copied() == Some(768)
                )
            })
        })
        .or_else(|| session.outputs().last())
        .map(|o| (o.name().to_string(), outlet_is_f16(o.dtype())))
        .unwrap_or_else(|| ("unit12".to_string(), false));

    let precision_label = if in_is_f16 || out_is_f16 {
        "FP16".to_string()
    } else {
        "FP32".to_string()
    };

    let (job_tx, job_rx) = mpsc::channel::<CvJob>();
    let (res_tx, res_rx) = mpsc::channel::<Result<(Array3<f32>, f32), String>>();

    let handle = thread::spawn(move || {
        win_sys::promote_worker_thread();
        while let Ok(job) = job_rx.recv() {
            let outcome = (|| -> Result<(Array3<f32>, f32), String> {
                let t0 = Instant::now();
                let unit12 = if in_is_f16 {
                    let wave_f16 = job.wave.mapv(f16::from_f32);
                    let wave_val =
                        TensorRef::from_array_view(&wave_f16).map_err(|e| e.to_string())?;
                    let cv_out = session
                        .run(ort::inputs![in_name.as_str() => wave_val])
                        .map_err(|e| format!("ContentVec FP16 inference error: {e}"))?;
                    if out_is_f16 {
                        let arr = cv_out[out_name.as_str()]
                            .try_extract_array::<f16>()
                            .map_err(|e| format!("ContentVec FP16 output extract error: {e}"))?
                            .into_dimensionality::<Ix3>()
                            .map_err(|e| format!("ContentVec FP16 dim error: {e}"))?;
                        arr.mapv(f16::to_f32)
                    } else {
                        cv_out[out_name.as_str()]
                            .try_extract_array::<f32>()
                            .map_err(|e| format!("ContentVec output extract error: {e}"))?
                            .into_dimensionality::<Ix3>()
                            .map_err(|e| format!("ContentVec dim error: {e}"))?
                            .to_owned()
                    }
                } else {
                    let wave_val =
                        TensorRef::from_array_view(&job.wave).map_err(|e| e.to_string())?;
                    let cv_out = session
                        .run(ort::inputs![in_name.as_str() => wave_val])
                        .map_err(|e| format!("ContentVec inference error: {e}"))?;
                    if out_is_f16 {
                        let arr = cv_out[out_name.as_str()]
                            .try_extract_array::<f16>()
                            .map_err(|e| format!("ContentVec FP16 output extract error: {e}"))?
                            .into_dimensionality::<Ix3>()
                            .map_err(|e| format!("ContentVec FP16 dim error: {e}"))?;
                        arr.mapv(f16::to_f32)
                    } else {
                        cv_out[out_name.as_str()]
                            .try_extract_array::<f32>()
                            .map_err(|e| format!("ContentVec output extract error: {e}"))?
                            .into_dimensionality::<Ix3>()
                            .map_err(|e| format!("ContentVec dim error: {e}"))?
                            .to_owned()
                    }
                };
                let cv_ms = t0.elapsed().as_secs_f32() * 1000.0;
                Ok((unit12, cv_ms))
            })();
            if res_tx.send(outcome).is_err() {
                break;
            }
        }
    });

    (job_tx, res_rx, handle, precision_label)
}

fn spawn_rmvpe_worker(
    mut session: Session,
) -> (
    mpsc::Sender<RmJob>,
    mpsc::Receiver<Result<(Vec<f32>, f32), String>>,
    JoinHandle<()>,
) {
    let (job_tx, job_rx) = mpsc::channel::<RmJob>();
    let (res_tx, res_rx) = mpsc::channel::<Result<(Vec<f32>, f32), String>>();

    let handle = thread::spawn(move || {
        win_sys::promote_worker_thread();
        while let Ok(job) = job_rx.recv() {
            let outcome = (|| -> Result<(Vec<f32>, f32), String> {
                let t1 = Instant::now();
                let orig_len = job.wave.shape()[1];
                let orig_frames = orig_len / 160 + 1;
                let target_frames = ((orig_frames + 31) / 32).max(1) * 32;
                let target_len = (target_frames - 1) * 160;
                let pad_samples = target_len.saturating_sub(orig_len);
                let padded_wave;
                let wave_ref = if pad_samples > 0 {
                    let mut buf = vec![0.0f32; target_len];
                    if let Some(src) = job.wave.as_slice() {
                        buf[pad_samples..].copy_from_slice(src);
                    }
                    padded_wave = Array2::from_shape_vec((1, target_len), buf)
                        .map_err(|e| e.to_string())?;
                    &padded_wave
                } else {
                    &job.wave
                };

                let wave_val =
                    TensorRef::from_array_view(wave_ref).map_err(|e| e.to_string())?;
                let th_val =
                    TensorRef::from_array_view(&job.thresh).map_err(|e| e.to_string())?;
                let rm_out = session
                    .run(ort::inputs!["waveform" => wave_val, "threshold" => th_val])
                    .map_err(|e| format!("RMVPE inference error: {e}"))?;
                let rmvpe_ms = t1.elapsed().as_secs_f32() * 1000.0;
                let pitchf_raw = rm_out["pitchf"]
                    .try_extract_array::<f32>()
                    .map_err(|e| format!("RMVPE output extract error: {e}"))?;
                let skip_frames = pad_samples / 160;
                let f0_raw: Vec<f32> = pitchf_raw.iter().copied().skip(skip_frames).collect();
                Ok((f0_raw, rmvpe_ms))
            })();
            if res_tx.send(outcome).is_err() {
                break;
            }
        }
    });

    (job_tx, res_rx, handle)
}

fn spawn_swift_worker(
    mut session: Session,
) -> (
    mpsc::Sender<SwiftJob>,
    mpsc::Receiver<Result<(Vec<f32>, f32), String>>,
    JoinHandle<()>,
) {
    let in_name = session
        .inputs()
        .first()
        .map(|o| o.name().to_string())
        .unwrap_or_else(|| "input_audio".to_string());

    let (job_tx, job_rx) = mpsc::channel::<SwiftJob>();
    let (res_tx, res_rx) = mpsc::channel::<Result<(Vec<f32>, f32), String>>();

    let handle = thread::spawn(move || {
        win_sys::promote_worker_thread();
        while let Ok(job) = job_rx.recv() {
            let outcome = (|| -> Result<(Vec<f32>, f32), String> {
                let t1 = Instant::now();
                let wave_val =
                    TensorRef::from_array_view(&job.wave).map_err(|e| e.to_string())?;
                let sw_out = session
                    .run(ort::inputs![in_name.as_str() => wave_val])
                    .map_err(|e| format!("SwiftF0 inference error: {e}"))?;
                let swift_ms = t1.elapsed().as_secs_f32() * 1000.0;

                let pitch_arr = sw_out["pitch_hz"]
                    .try_extract_array::<f32>()
                    .map_err(|e| format!("SwiftF0 pitch_hz extract error: {e}"))?;
                let conf_arr = sw_out["confidence"]
                    .try_extract_array::<f32>()
                    .map_err(|e| format!("SwiftF0 confidence extract error: {e}"))?;

                let mut f0_raw: Vec<f32> = pitch_arr
                    .iter()
                    .zip(conf_arr.iter())
                    .map(|(&p, &c)| {
                        if c >= job.conf_thresh && p.is_finite() && p >= 45.0 && p <= 950.0 {
                            p
                        } else {
                            0.0
                        }
                    })
                    .collect();
                if f0_raw.is_empty() {
                    f0_raw.push(0.0);
                }
                Ok((f0_raw, swift_ms))
            })();
            if res_tx.send(outcome).is_err() {
                break;
            }
        }
    });

    (job_tx, res_rx, handle)
}

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_or_init_ort_env(ort_dll: &Path) -> Result<Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init_from(ort_dll)
        .map_err(|e| format!("Failed to load {}: {e}", ort_dll.display()))?
        .with_name("VoiceThingStudio-v4")
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(env)
}

impl NeuralEngine {
    pub fn new(
        ort_dll: &Path,
        core_models: &CoreModelPaths,
        initial_model: &RvcModelInfo,
        initial_f0: F0Engine,
        fp16_enabled: bool,
    ) -> Result<Self, String> {
        let env = get_or_init_ort_env(ort_dll)?;

        let cache_dir = config::app_data_dir().join("ort_cache");
        let cv_path = if fp16_enabled {
            core_models.cv_fp16.as_deref().unwrap_or(&core_models.cv_fp32)
        } else {
            &core_models.cv_fp32
        };

        let swift_path = if initial_f0 == F0Engine::SwiftF0 {
            core_models.swift_f0.as_deref()
        } else {
            None
        };

        // Load ContentVec + initial F0 detector (SwiftF0 on CPU if available, else RMVPE) + RVC in parallel
        let (
            cv_session,
            swift_session_opt,
            rmvpe_session_opt,
            rvc_session,
            use_cuda,
            active_ep,
            cuda_init_error,
        ) = if let Some(sp) = swift_path {
            let try_cuda = std::thread::scope(|s| {
                let h_cv = s.spawn(|| build_session(&env, cv_path, true, &cache_dir));
                let h_sw = s.spawn(|| build_raw_session(&env, sp, false, None, 2));
                let h_rvc =
                    s.spawn(|| build_session(&env, &initial_model.onnx_path, true, &cache_dir));
                (h_cv.join(), h_sw.join(), h_rvc.join())
            });
            match try_cuda {
                (Ok(Ok(cv)), Ok(Ok(sw)), Ok(Ok(rvc))) => (
                    cv,
                    Some(sw),
                    None,
                    rvc,
                    true,
                    "CUDA (RTX GPU)".to_string(),
                    None,
                ),
                (r_cv, r_sw, r_rvc) => {
                    let mut errs = Vec::new();
                    if let Ok(Err(e)) = r_cv {
                        errs.push(format!("CV: {e}"));
                    } else if r_cv.is_err() {
                        errs.push("CV CUDA thread panic".to_string());
                    }
                    if let Ok(Err(e)) = r_sw {
                        errs.push(format!("SwiftF0: {e}"));
                    } else if r_sw.is_err() {
                        errs.push("SwiftF0 thread panic".to_string());
                    }
                    if let Ok(Err(e)) = r_rvc {
                        errs.push(format!("RVC: {e}"));
                    } else if r_rvc.is_err() {
                        errs.push("RVC CUDA thread panic".to_string());
                    }
                    let err_summary = if errs.is_empty() {
                        Some("Unknown CUDA initialization error".to_string())
                    } else {
                        Some(errs.join(" | "))
                    };
                    let (cv, sw, rvc) = std::thread::scope(|s| {
                        let h_cv = s.spawn(|| build_session(&env, cv_path, false, &cache_dir));
                        let h_sw = s.spawn(|| build_raw_session(&env, sp, false, None, 2));
                        let h_rvc = s.spawn(|| {
                            build_session(&env, &initial_model.onnx_path, false, &cache_dir)
                        });
                        (
                            h_cv.join().unwrap_or_else(|_| Err("CV thread panic".to_string())),
                            h_sw.join().unwrap_or_else(|_| Err("SwiftF0 thread panic".to_string())),
                            h_rvc.join().unwrap_or_else(|_| Err("RVC thread panic".to_string())),
                        )
                    });
                    (
                        cv?,
                        Some(sw?),
                        None,
                        rvc?,
                        false,
                        "CPU (Fallback)".to_string(),
                        err_summary,
                    )
                }
            }
        } else {
            let try_cuda = std::thread::scope(|s| {
                let h_cv = s.spawn(|| build_session(&env, cv_path, true, &cache_dir));
                let h_rm = s.spawn(|| build_session(&env, &core_models.rmvpe, true, &cache_dir));
                let h_rvc =
                    s.spawn(|| build_session(&env, &initial_model.onnx_path, true, &cache_dir));
                (h_cv.join(), h_rm.join(), h_rvc.join())
            });
            match try_cuda {
                (Ok(Ok(cv)), Ok(Ok(rm)), Ok(Ok(rvc))) => (
                    cv,
                    None,
                    Some(rm),
                    rvc,
                    true,
                    "CUDA (RTX GPU)".to_string(),
                    None,
                ),
                (r_cv, r_rm, r_rvc) => {
                    let mut errs = Vec::new();
                    if let Ok(Err(e)) = r_cv {
                        errs.push(format!("CV: {e}"));
                    } else if r_cv.is_err() {
                        errs.push("CV CUDA thread panic".to_string());
                    }
                    if let Ok(Err(e)) = r_rm {
                        errs.push(format!("RMVPE: {e}"));
                    } else if r_rm.is_err() {
                        errs.push("RMVPE CUDA thread panic".to_string());
                    }
                    if let Ok(Err(e)) = r_rvc {
                        errs.push(format!("RVC: {e}"));
                    } else if r_rvc.is_err() {
                        errs.push("RVC CUDA thread panic".to_string());
                    }
                    let err_summary = if errs.is_empty() {
                        Some("Unknown CUDA initialization error".to_string())
                    } else {
                        Some(errs.join(" | "))
                    };
                    let (cv, rm, rvc) = std::thread::scope(|s| {
                        let h_cv = s.spawn(|| build_session(&env, cv_path, false, &cache_dir));
                        let h_rm =
                            s.spawn(|| build_session(&env, &core_models.rmvpe, false, &cache_dir));
                        let h_rvc = s.spawn(|| {
                            build_session(&env, &initial_model.onnx_path, false, &cache_dir)
                        });
                        (
                            h_cv.join().unwrap_or_else(|_| Err("CV thread panic".to_string())),
                            h_rm.join().unwrap_or_else(|_| Err("RMVPE thread panic".to_string())),
                            h_rvc.join().unwrap_or_else(|_| Err("RVC thread panic".to_string())),
                        )
                    });
                    (
                        cv?,
                        None,
                        Some(rm?),
                        rvc?,
                        false,
                        "CPU (Fallback)".to_string(),
                        err_summary,
                    )
                }
            }
        };

        let (cv_tx, cv_res_rx, cv_handle, cv_precision) = spawn_cv_worker(cv_session);
        let (rm_tx, rm_res_rx, rm_handle) = if let Some(rm) = rmvpe_session_opt {
            let (tx, rx, h) = spawn_rmvpe_worker(rm);
            (Some(tx), Some(rx), Some(h))
        } else {
            (None, None, None)
        };
        let (swift_tx, swift_res_rx, swift_handle) = if let Some(sw) = swift_session_opt {
            let (tx, rx, h) = spawn_swift_worker(sw);
            (Some(tx), Some(rx), Some(h))
        } else {
            (None, None, None)
        };

        let mut rvc_cache = HashMap::with_capacity(RVC_LRU_CAPACITY);
        rvc_cache.insert(
            initial_model.id.clone(),
            CachedRvc {
                session: rvc_session,
                sample_rate: initial_model.sample_rate,
                name: initial_model.name.clone(),
                last_used: 1,
            },
        );

        Ok(Self {
            env,
            core_models: core_models.clone(),
            cv_tx: Some(cv_tx),
            cv_res_rx,
            cv_handle: Some(cv_handle),
            rm_tx,
            rm_res_rx,
            rm_handle,
            swift_tx,
            swift_res_rx,
            swift_handle,
            rvc_cache,
            active_rvc_id: initial_model.id.clone(),
            lru_tick: 1,
            use_cuda,
            cache_dir,
            model_sample_rate: initial_model.sample_rate,
            active_ep,
            active_model_name: initial_model.name.clone(),
            cv_precision,
            cuda_init_error,
        })
    }

    pub fn active_ep(&self) -> &str {
        &self.active_ep
    }

    pub fn cuda_init_error(&self) -> Option<&str> {
        self.cuda_init_error.as_deref()
    }

    pub fn active_model_name(&self) -> &str {
        &self.active_model_name
    }

    pub fn model_sample_rate(&self) -> u32 {
        self.model_sample_rate
    }

    pub fn cv_precision(&self) -> &str {
        &self.cv_precision
    }

    #[allow(dead_code)]
    pub fn has_swift_f0(&self) -> bool {
        self.core_models.swift_f0.is_some()
    }

    pub fn ensure_rmvpe_loaded(&mut self) -> Result<(), String> {
        if self.rm_tx.is_some() {
            return Ok(());
        }
        let sess = build_session(
            &self.env,
            &self.core_models.rmvpe,
            self.use_cuda,
            &self.cache_dir,
        )?;
        let (tx, rx, h) = spawn_rmvpe_worker(sess);
        self.rm_tx = Some(tx);
        self.rm_res_rx = Some(rx);
        self.rm_handle = Some(h);
        Ok(())
    }

    pub fn ensure_swift_loaded(&mut self) -> Result<bool, String> {
        if self.swift_tx.is_some() {
            return Ok(true);
        }
        let Some(sp) = self.core_models.swift_f0.as_deref() else {
            return Ok(false);
        };
        let sess = build_raw_session(&self.env, sp, false, None, 2)?;
        let (tx, rx, h) = spawn_swift_worker(sess);
        self.swift_tx = Some(tx);
        self.swift_res_rx = Some(rx);
        self.swift_handle = Some(h);
        Ok(true)
    }

    /// Loads or switches RVC model using 3-slot LRU cache. Returns `Ok(true)` on cache hit.
    pub fn load_rvc_model(&mut self, model: &RvcModelInfo) -> Result<bool, String> {
        self.lru_tick += 1;
        if let Some(entry) = self.rvc_cache.get_mut(&model.id) {
            entry.last_used = self.lru_tick;
            self.active_rvc_id = model.id.clone();
            self.model_sample_rate = entry.sample_rate;
            self.active_model_name = entry.name.clone();
            return Ok(true);
        }

        let session = build_session(&self.env, &model.onnx_path, self.use_cuda, &self.cache_dir)?;

        if self.rvc_cache.len() >= RVC_LRU_CAPACITY {
            if let Some(evict_id) = self
                .rvc_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.rvc_cache.remove(&evict_id);
            }
        }

        self.rvc_cache.insert(
            model.id.clone(),
            CachedRvc {
                session,
                sample_rate: model.sample_rate,
                name: model.name.clone(),
                last_used: self.lru_tick,
            },
        );
        self.active_rvc_id = model.id.clone();
        self.model_sample_rate = model.sample_rate;
        self.active_model_name = model.name.clone();
        Ok(false)
    }

    pub fn resolve_f0_engine(&mut self, requested: F0Engine) -> Result<F0Engine, String> {
        match requested {
            F0Engine::SwiftF0 => {
                if self.ensure_swift_loaded()? {
                    Ok(F0Engine::SwiftF0)
                } else {
                    self.ensure_rmvpe_loaded()?;
                    Ok(F0Engine::Rmvpe)
                }
            }
            F0Engine::Rmvpe => {
                self.ensure_rmvpe_loaded()?;
                Ok(F0Engine::Rmvpe)
            }
        }
    }

    pub fn warmup(&mut self, samples_16k: usize, f0_engine: F0Engine) -> Result<InferResult, String> {
        let len = samples_16k.max(3200);
        let aligned = ((len + 319) / 320) * 320;
        let silent = vec![0.0f32; aligned];
        self.infer(&silent, 0.0, 0.0, 0.03, true, f0_engine, false)
    }

    pub fn run_cv_only(&mut self, audio_16k: &[f32]) -> Result<Array3<f32>, String> {
        if audio_16k.len() < 640 {
            return Err("Input 16kHz buffer too short for ContentVec".to_string());
        }
        let wave_cv = Array2::from_shape_vec((1, audio_16k.len()), audio_16k.to_vec())
            .map_err(|e| format!("CV shape error: {e}"))?;
        self.cv_tx
            .as_ref()
            .ok_or_else(|| "ContentVec worker closed".to_string())?
            .send(CvJob { wave: wave_cv })
            .map_err(|_| "ContentVec worker disconnected".to_string())?;
        let (unit12, _cv_ms) = self
            .cv_res_rx
            .recv()
            .map_err(|_| "ContentVec worker response channel closed".to_string())??;
        Ok(unit12)
    }

    pub fn infer_single_shot(
        &mut self,
        audio_16k: &[f32],
        pitch_shift: f32,
        f0_engine: F0Engine,
        f0_threshold: f32,
        f0_median_filter: bool,
        clean_f0: bool,
    ) -> Result<(Vec<f32>, u32, usize, f32), String> {
        if audio_16k.len() < 640 {
            return Err("Input 16kHz buffer too short for single-shot RVC".to_string());
        }
        let (unit12, _cv_ms, f0_raw, _f0_ms, _front_ms, actual_engine) =
            self.run_front_parallel(f0_engine, audio_16k, audio_16k, f0_threshold)?;
        let t_frames = unit12.shape()[1];
        if t_frames == 0 {
            return Err("ContentVec produced 0 frames".to_string());
        }
        let k_frames = t_frames * 2;
        let feats_vec = upsample_contentvec_2x(&unit12);
        let mut feats_base = Array3::<f32>::zeros((1, k_frames, 768));
        for (i, frame) in feats_vec.iter().enumerate() {
            let mut dst = feats_base.slice_mut(s![0, i, ..]);
            for d in 0..768usize {
                dst[d] = frame[d];
            }
        }

        let mut raw_aligned =
            align_f0_subframe(&f0_raw, k_frames, audio_16k.len(), 0, actual_engine.to_grid());
        if clean_f0 {
            clean_f0_contour(&mut raw_aligned, f0_median_filter);
        }

        let shift_factor = 2.0_f32.powf(pitch_shift / 12.0);
        let mut aligned_f0 = Vec::with_capacity(k_frames);
        let mut voiced_sum = 0.0f32;
        let mut voiced_cnt = 0usize;
        for f in raw_aligned {
            if f > 1.0 {
                voiced_sum += f;
                voiced_cnt += 1;
                aligned_f0.push((f * shift_factor).clamp(20.0, 1200.0));
            } else {
                aligned_f0.push(0.0);
            }
        }
        let mean_f0_hz = if voiced_cnt > 0 {
            voiced_sum / voiced_cnt as f32
        } else {
            0.0
        };

        let (audio, model_sr, _rvc_ms, _k_synth) =
            self.run_rvc_synth(feats_base, aligned_f0, 0.0)?;
        Ok((audio, model_sr, voiced_cnt, mean_f0_hz))
    }

    fn run_front_parallel(
        &mut self,
        f0_engine: F0Engine,
        cv_audio_16k: &[f32],
        f0_audio_16k: &[f32],
        f0_threshold: f32,
    ) -> Result<(Array3<f32>, f32, Vec<f32>, f32, f32, F0Engine), String> {
        let actual_engine = self.resolve_f0_engine(f0_engine)?;

        let wave_cv = Array2::from_shape_vec((1, cv_audio_16k.len()), cv_audio_16k.to_vec())
            .map_err(|e| format!("CV shape error: {e}"))?;
        let wave_f0 = Array2::from_shape_vec((1, f0_audio_16k.len()), f0_audio_16k.to_vec())
            .map_err(|e| format!("F0 shape error: {e}"))?;

        let t_front = Instant::now();
        self.cv_tx
            .as_ref()
            .ok_or_else(|| "ContentVec worker closed".to_string())?
            .send(CvJob { wave: wave_cv })
            .map_err(|_| "ContentVec worker disconnected".to_string())?;

        match actual_engine {
            F0Engine::SwiftF0 => {
                let conf_thresh = (0.78 + 2.5 * f0_threshold).clamp(0.65, 0.96);
                self.swift_tx
                    .as_ref()
                    .ok_or_else(|| "SwiftF0 worker closed".to_string())?
                    .send(SwiftJob {
                        wave: wave_f0,
                        conf_thresh,
                    })
                    .map_err(|_| "SwiftF0 worker disconnected".to_string())?;
            }
            F0Engine::Rmvpe => {
                let thresh = Array1::from_vec(vec![f0_threshold]);
                self.rm_tx
                    .as_ref()
                    .ok_or_else(|| "RMVPE worker closed".to_string())?
                    .send(RmJob {
                        wave: wave_f0,
                        thresh,
                    })
                    .map_err(|_| "RMVPE worker disconnected".to_string())?;
            }
        }

        let (unit12, cv_ms) = self
            .cv_res_rx
            .recv()
            .map_err(|_| "ContentVec worker response channel closed".to_string())??;

        let (f0_raw, f0_ms) = match actual_engine {
            F0Engine::SwiftF0 => self
                .swift_res_rx
                .as_ref()
                .ok_or_else(|| "SwiftF0 response channel missing".to_string())?
                .recv()
                .map_err(|_| "SwiftF0 response channel closed".to_string())??,
            F0Engine::Rmvpe => self
                .rm_res_rx
                .as_ref()
                .ok_or_else(|| "RMVPE response channel missing".to_string())?
                .recv()
                .map_err(|_| "RMVPE response channel closed".to_string())??,
        };
        let front_ms = t_front.elapsed().as_secs_f32() * 1000.0;

        Ok((unit12, cv_ms, f0_raw, f0_ms, front_ms, actual_engine))
    }

    fn run_rvc_synth(
        &mut self,
        feats_base: Array3<f32>,
        aligned_f0: Vec<f32>,
        formant_shift: f32,
    ) -> Result<(Vec<f32>, u32, f32, usize), String> {
        let k_frames = feats_base.shape()[1];
        let (feats, synth_f0, effective_sr) = if formant_shift.abs() > 0.01 && k_frames >= 2 {
            let scale = 2.0_f32.powf(formant_shift / 12.0);
            let k_eff = ((k_frames as f32 * scale).round() as usize).clamp(4, k_frames * 2);
            let mut warped_feats = Array3::<f32>::zeros((1, k_eff, 768));
            let mut warped_f0 = Vec::with_capacity(k_eff);

            let max_src = (k_frames - 1) as f32;
            let denom = (k_eff.saturating_sub(1)).max(1) as f32;

            for i in 0..k_eff {
                let src_pos = (i as f32 / denom) * max_src;
                let idx0 = (src_pos.floor() as usize).min(k_frames - 1);
                let idx1 = (idx0 + 1).min(k_frames - 1);
                let frac = src_pos - idx0 as f32;

                {
                    let f0 = feats_base.slice(s![0, idx0, ..]);
                    let f1 = feats_base.slice(s![0, idx1, ..]);
                    let mut dst = warped_feats.slice_mut(s![0, i, ..]);
                    for d in 0..768usize {
                        dst[d] = f0[d] + frac * (f1[d] - f0[d]);
                    }
                }

                let nearest = (src_pos.round() as usize).min(k_frames - 1);
                if aligned_f0[nearest] > 1.0 {
                    let v0 = aligned_f0[idx0];
                    let v1 = aligned_f0[idx1];
                    let interp_v = if v0 > 1.0 && v1 > 1.0 {
                        2.0_f32.powf(v0.log2() * (1.0 - frac) + v1.log2() * frac)
                    } else {
                        aligned_f0[nearest]
                    };
                    warped_f0.push((interp_v / scale).clamp(20.0, 1200.0));
                } else {
                    warped_f0.push(0.0);
                }
            }

            let eff_sr = (self.model_sample_rate as f32 * scale)
                .round()
                .max(8000.0) as u32;
            (warped_feats, warped_f0, eff_sr)
        } else {
            (feats_base, aligned_f0, self.model_sample_rate)
        };

        let k_synth = synth_f0.len();
        let coarse_pitch = quantize_f0_rvc(&synth_f0);
        let p_len = Array1::from_vec(vec![k_synth as i64]);
        let pitch = Array2::from_shape_vec((1, k_synth), coarse_pitch)
            .map_err(|e| format!("Pitch shape error: {e}"))?;
        let pitchf = Array2::from_shape_vec((1, k_synth), synth_f0)
            .map_err(|e| format!("Pitchf shape error: {e}"))?;
        let sid = Array1::from_vec(vec![0i64]);

        let active_entry = self
            .rvc_cache
            .get_mut(&self.active_rvc_id)
            .ok_or_else(|| "No active RVC model loaded in cache".to_string())?;

        let t2 = Instant::now();
        let rvc_out = active_entry
            .session
            .run(ort::inputs![
                "feats" => TensorRef::from_array_view(&feats).map_err(|e| e.to_string())?,
                "p_len" => TensorRef::from_array_view(&p_len).map_err(|e| e.to_string())?,
                "pitch" => TensorRef::from_array_view(&pitch).map_err(|e| e.to_string())?,
                "pitchf" => TensorRef::from_array_view(&pitchf).map_err(|e| e.to_string())?,
                "sid" => TensorRef::from_array_view(&sid).map_err(|e| e.to_string())?
            ])
            .map_err(|e| format!("RVC inference error: {e}"))?;
        let rvc_ms = t2.elapsed().as_secs_f32() * 1000.0;

        let audio_arr = rvc_out["audio"]
            .try_extract_array::<f32>()
            .map_err(|e| format!("RVC audio extract error: {e}"))?;
        let audio: Vec<f32> = audio_arr.iter().copied().collect();

        Ok((audio, effective_sr, rvc_ms, k_synth))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn infer_vtsp(
        &mut self,
        vtsp: &mut VtspSession,
        f0_engine: F0Engine,
        cv_audio_16k: &[f32],
        f0_audio_16k: &[f32],
        frame_stats_new: &[FrameAcousticStats],
        delta_frames: usize,
        chunk_ms: u32,
        crossfade_ms: u32,
        lookahead_ms: u32,
        rvc_left_ctx_frames: usize,
        pitch_shift: f32,
        formant_shift: f32,
        f0_threshold: f32,
        consonant_protect: f32,
        f0_median_filter: bool,
    ) -> Result<InferResult, String> {
        if cv_audio_16k.len() < 640 || f0_audio_16k.len() < 640 {
            return Err("Input 16kHz buffer too short for VTSP front-end".to_string());
        }

        let (unit12, cv_ms, f0_raw, f0_ms, front_ms, actual_engine) =
            self.run_front_parallel(f0_engine, cv_audio_16k, f0_audio_16k, f0_threshold)?;

        let synth = vtsp.commit_and_slice_rvc(
            &unit12,
            &f0_raw,
            f0_audio_16k.len(),
            actual_engine.to_grid(),
            frame_stats_new,
            delta_frames,
            chunk_ms,
            crossfade_ms,
            lookahead_ms,
            rvc_left_ctx_frames,
            pitch_shift,
            consonant_protect,
            f0_median_filter,
        )?;

        let (audio, model_sr, rvc_ms, rvc_frames) =
            self.run_rvc_synth(synth.feats, synth.f0_hz, formant_shift)?;

        Ok(InferResult {
            audio,
            model_sr,
            mean_f0_hz: synth.mean_f0_hz,
            cv_ms,
            f0_ms,
            front_ms,
            rvc_ms,
            rvc_frames,
        })
    }

    pub fn infer(
        &mut self,
        audio_16k: &[f32],
        pitch_shift: f32,
        formant_shift: f32,
        f0_threshold: f32,
        f0_median_filter: bool,
        f0_engine: F0Engine,
        input_agc: bool,
    ) -> Result<InferResult, String> {
        if audio_16k.len() < 640 {
            return Err("Input 16kHz buffer too short for ContentVec/F0".to_string());
        }

        let mut analysis_buf = audio_16k.to_vec();
        if input_agc {
            let real_len = audio_16k.len();
            normalize_analysis_window(&mut analysis_buf, real_len, 2.5);
        }

        let (unit12, cv_ms, f0_raw, f0_ms, front_ms, actual_engine) =
            self.run_front_parallel(f0_engine, &analysis_buf, &analysis_buf, f0_threshold)?;

        let t_frames = unit12.shape()[1];
        if t_frames == 0 {
            return Err("ContentVec produced 0 frames".to_string());
        }

        let k_frames = t_frames * 2;
        let feats_vec = upsample_contentvec_2x(&unit12);
        let mut feats_base = Array3::<f32>::zeros((1, k_frames, 768));
        for (i, frame) in feats_vec.iter().enumerate() {
            let mut dst = feats_base.slice_mut(s![0, i, ..]);
            for d in 0..768usize {
                dst[d] = frame[d];
            }
        }

        let mut raw_aligned =
            align_f0_subframe(&f0_raw, k_frames, audio_16k.len(), 0, actual_engine.to_grid());
        clean_f0_contour(&mut raw_aligned, f0_median_filter);

        let shift_factor = 2.0_f32.powf(pitch_shift / 12.0);
        let mut aligned_f0 = Vec::with_capacity(k_frames);
        let mut voiced_sum = 0.0f32;
        let mut voiced_cnt = 0usize;

        for f in raw_aligned {
            if f > 1.0 {
                voiced_sum += f;
                voiced_cnt += 1;
                aligned_f0.push((f * shift_factor).clamp(20.0, 1200.0));
            } else {
                aligned_f0.push(0.0);
            }
        }
        let mean_f0_hz = if voiced_cnt > 0 {
            voiced_sum / voiced_cnt as f32
        } else {
            0.0
        };

        let (audio, model_sr, rvc_ms, rvc_frames) =
            self.run_rvc_synth(feats_base, aligned_f0, formant_shift)?;

        Ok(InferResult {
            audio,
            model_sr,
            mean_f0_hz,
            cv_ms,
            f0_ms,
            front_ms,
            rvc_ms,
            rvc_frames,
        })
    }

    /// Decoupled Ultra-Context Studio Engine: runs full-length ContentVec (up to ~3s with
    /// discarded-edge LayerNorm energy anchor) and un-polluted right-aligned RMVPE/SwiftF0
    /// concurrently on GPU, then synthesizes ONLY the needed trailing `rvc_synth_frames` in HiFi-GAN.
    #[allow(clippy::too_many_arguments)]
    pub fn infer_studio_hq(
        &mut self,
        audio_16k: &[f32],
        cv_anchor_rms: f32,
        rvc_synth_frames: usize,
        pitch_shift: f32,
        formant_shift: f32,
        f0_threshold: f32,
        f0_median_filter: bool,
        f0_engine: F0Engine,
        input_agc: bool,
    ) -> Result<InferResult, String> {
        if audio_16k.len() < 640 {
            return Err("Input 16kHz buffer too short for Studio HQ inference".to_string());
        }

        let mut cv_buf = audio_16k.to_vec();
        if input_agc {
            let real_len = cv_buf.len();
            normalize_analysis_window(&mut cv_buf, real_len, 2.5);
        } else if cv_anchor_rms > 0.0 && cv_buf.len() >= 6400 {
            apply_cv_layernorm_anchor(&mut cv_buf, cv_anchor_rms);
        }

        // Clean right-aligned F0 slice (NEVER polluted by the CV LayerNorm pilot tone)
        let f0_slice: &[f32] = match f0_engine {
            F0Engine::Rmvpe => {
                if audio_16k.len() >= 30560 {
                    &audio_16k[audio_16k.len() - 30560..]
                } else if audio_16k.len() >= 25440 {
                    &audio_16k[audio_16k.len() - 25440..]
                } else {
                    audio_16k
                }
            }
            F0Engine::SwiftF0 => {
                let target = 16384usize.min((audio_16k.len() / 256) * 256);
                if target >= 256 && audio_16k.len() > target {
                    &audio_16k[audio_16k.len() - target..]
                } else {
                    audio_16k
                }
            }
        };

        let (unit12, cv_ms, f0_raw, f0_ms, front_ms, actual_engine) =
            self.run_front_parallel(f0_engine, &cv_buf, f0_slice, f0_threshold)?;

        let t_frames = unit12.shape()[1];
        if t_frames == 0 {
            return Err("ContentVec produced 0 frames".to_string());
        }

        let k_frames = t_frames * 2;
        let feats_vec = upsample_contentvec_2x(&unit12);
        let take_k = rvc_synth_frames.clamp(24, k_frames);
        let feat_start = k_frames - take_k;

        let mut feats_base = Array3::<f32>::zeros((1, take_k, 768));
        for (i, frame) in feats_vec[feat_start..].iter().enumerate() {
            let mut dst = feats_base.slice_mut(s![0, i, ..]);
            for d in 0..768usize {
                dst[d] = frame[d];
            }
        }

        let mut raw_aligned = align_f0_subframe(
            &f0_raw,
            take_k,
            f0_slice.len(),
            0,
            actual_engine.to_grid(),
        );
        clean_f0_contour(&mut raw_aligned, f0_median_filter);

        let shift_factor = 2.0_f32.powf(pitch_shift / 12.0);
        let mut aligned_f0 = Vec::with_capacity(take_k);
        let tail_start = take_k.saturating_sub(32);
        let mut voiced_sum = 0.0f32;
        let mut voiced_cnt = 0usize;

        for (idx, f) in raw_aligned.into_iter().enumerate() {
            if f > 1.0 {
                if idx >= tail_start {
                    voiced_sum += f;
                    voiced_cnt += 1;
                }
                aligned_f0.push((f * shift_factor).clamp(20.0, 1200.0));
            } else {
                aligned_f0.push(0.0);
            }
        }
        let mean_f0_hz = if voiced_cnt > 0 {
            voiced_sum / voiced_cnt as f32
        } else {
            0.0
        };

        let (audio, model_sr, rvc_ms, rvc_frames) =
            self.run_rvc_synth(feats_base, aligned_f0, formant_shift)?;

        Ok(InferResult {
            audio,
            model_sr,
            mean_f0_hz,
            cv_ms,
            f0_ms,
            front_ms,
            rvc_ms,
            rvc_frames,
        })
    }
}
