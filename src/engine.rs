use crate::audio::{self, ActiveAudioStreams};
use crate::config::AppConfig;
use crate::dsp::{
    apply_gain_ramped, apply_rms_envelope_match, rms_dbfs, soft_limit_in_place, BiquadHighPass,
    BiquadHighShelf, DcBlocker, DynamicDeEsser, NeuralDenoiser, NoiseGate, SincResampler,
    SolaCrossfader, StreamingSincResampler, VocalCompressor,
};
use crate::models::{self, RvcModelInfo};
use crate::neural::{F0Engine, NeuralEngine};
use crate::vtsp::VtspSession;
use crate::win_sys;
use ringbuf::traits::{Consumer, Observer, Producer};
use serde::Serialize;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub enum EngineCommand {
    Start,
    Stop,
    SwitchModel(RvcModelInfo),
    RestartAudio,
    StartAbRecord,
    StopAbRecord,
    SetAbLoop(bool),
    SetAbDry(bool),
    SaveAbAnalysis,
    Shutdown,
}

pub struct Telemetry {
    pub is_running: AtomicBool,
    pub gate_open: AtomicBool,
    pub is_ready: AtomicBool,
    pub ab_recording: AtomicBool,
    pub ab_looping: AtomicBool,
    pub ab_dry: AtomicBool,
    pub ab_clip_ms: AtomicU32,
    in_db_bits: AtomicU32,
    out_db_bits: AtomicU32,
    f0_hz_bits: AtomicU32,
    vad_prob_bits: AtomicU32,
    cv_ms_bits: AtomicU32,
    f0_ms_bits: AtomicU32,
    front_ms_bits: AtomicU32,
    rvc_ms_bits: AtomicU32,
    total_ms_bits: AtomicU32,
    pub underruns: AtomicU64,
    pub active_ep: Mutex<String>,
    pub cv_precision: Mutex<String>,
    pub active_model: Mutex<String>,
    pub status_text: Mutex<String>,
    pub cuda_init_error: Mutex<Option<String>>,
    pub audio_stream_info: Mutex<String>,
    pub event_log: Mutex<VecDeque<String>>,
    pub chunk_history: Mutex<VecDeque<String>>,
    pub started_at: Instant,
    pub waveform_in: Mutex<Vec<f32>>,
    pub waveform_out: Mutex<Vec<f32>>,
}

impl Telemetry {
    pub fn new() -> Self {
        Self {
            is_running: AtomicBool::new(false),
            gate_open: AtomicBool::new(false),
            is_ready: AtomicBool::new(false),
            ab_recording: AtomicBool::new(false),
            ab_looping: AtomicBool::new(false),
            ab_dry: AtomicBool::new(false),
            ab_clip_ms: AtomicU32::new(0),
            in_db_bits: AtomicU32::new((-120.0f32).to_bits()),
            out_db_bits: AtomicU32::new((-120.0f32).to_bits()),
            f0_hz_bits: AtomicU32::new(0.0f32.to_bits()),
            vad_prob_bits: AtomicU32::new(0.0f32.to_bits()),
            cv_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            f0_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            front_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            rvc_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            total_ms_bits: AtomicU32::new(0.0f32.to_bits()),
            underruns: AtomicU64::new(0),
            active_ep: Mutex::new("Initializing...".to_string()),
            cv_precision: Mutex::new("FP16".to_string()),
            active_model: Mutex::new(String::new()),
            status_text: Mutex::new("Initializing neural engines...".to_string()),
            cuda_init_error: Mutex::new(None),
            audio_stream_info: Mutex::new("not started".to_string()),
            event_log: Mutex::new(VecDeque::with_capacity(120)),
            chunk_history: Mutex::new(VecDeque::with_capacity(80)),
            started_at: Instant::now(),
            waveform_in: Mutex::new(vec![0.0; 128]),
            waveform_out: Mutex::new(vec![0.0; 128]),
        }
    }

    pub fn set_in_db(&self, v: f32) {
        self.in_db_bits.store(v.to_bits(), Ordering::Relaxed);
    }
    pub fn in_db(&self) -> f32 {
        f32::from_bits(self.in_db_bits.load(Ordering::Relaxed))
    }

    pub fn set_out_db(&self, v: f32) {
        self.out_db_bits.store(v.to_bits(), Ordering::Relaxed);
    }
    pub fn out_db(&self) -> f32 {
        f32::from_bits(self.out_db_bits.load(Ordering::Relaxed))
    }

    pub fn set_f0_hz(&self, v: f32) {
        self.f0_hz_bits.store(v.to_bits(), Ordering::Relaxed);
    }
    pub fn f0_hz(&self) -> f32 {
        f32::from_bits(self.f0_hz_bits.load(Ordering::Relaxed))
    }

    pub fn set_vad_prob(&self, v: f32) {
        self.vad_prob_bits.store(v.to_bits(), Ordering::Relaxed);
    }
    #[allow(dead_code)]
    pub fn vad_prob(&self) -> f32 {
        f32::from_bits(self.vad_prob_bits.load(Ordering::Relaxed))
    }

    pub fn set_timings(&self, cv: f32, f0: f32, front: f32, rvc: f32, total: f32) {
        self.cv_ms_bits.store(cv.to_bits(), Ordering::Relaxed);
        self.f0_ms_bits.store(f0.to_bits(), Ordering::Relaxed);
        self.front_ms_bits.store(front.to_bits(), Ordering::Relaxed);
        self.rvc_ms_bits.store(rvc.to_bits(), Ordering::Relaxed);
        self.total_ms_bits.store(total.to_bits(), Ordering::Relaxed);
    }
    pub fn timings(&self) -> (f32, f32, f32, f32) {
        (
            f32::from_bits(self.cv_ms_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.f0_ms_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.rvc_ms_bits.load(Ordering::Relaxed)),
            f32::from_bits(self.total_ms_bits.load(Ordering::Relaxed)),
        )
    }
    pub fn front_ms(&self) -> f32 {
        f32::from_bits(self.front_ms_bits.load(Ordering::Relaxed))
    }

    pub fn push_event(&self, msg: impl AsRef<str>) {
        let secs = self.started_at.elapsed().as_secs_f32();
        if let Ok(mut logs) = self.event_log.lock() {
            if logs.len() >= 120 {
                logs.pop_front();
            }
            logs.push_back(format!("[+{secs:7.2}s] {}", msg.as_ref()));
        }
    }

    pub fn record_chunk(&self, line: String) {
        if let Ok(mut chunks) = self.chunk_history.lock() {
            if chunks.len() >= 80 {
                chunks.pop_front();
            }
            chunks.push_back(line);
        }
    }

    pub fn set_status(&self, msg: impl Into<String>) {
        let text = msg.into();
        self.push_event(&text);
        if let Ok(mut g) = self.status_text.lock() {
            *g = text;
        }
    }
}

fn push_waveform(dst: &Mutex<Vec<f32>>, samples: &[f32]) {
    if samples.is_empty() {
        return;
    }
    const TARGET_LEN: usize = 128;
    let step = (samples.len() / 32).max(1);
    let mut down = Vec::with_capacity(32);
    for chunk in samples.chunks(step).take(32) {
        let peak = chunk
            .iter()
            .copied()
            .fold(0.0f32, |acc, x| if x.abs() > acc.abs() { x } else { acc });
        down.push(peak);
    }
    if let Ok(mut buf) = dst.lock() {
        let keep = TARGET_LEN.saturating_sub(down.len());
        if buf.len() > keep {
            let drop_len = buf.len() - keep;
            buf.drain(0..drop_len);
        }
        buf.extend_from_slice(&down);
    }
}

fn push_and_get_delayed_ref(
    buf: &mut VecDeque<f32>,
    raw_chunk: &[f32],
    delay_samples: usize,
) -> Vec<f32> {
    let chunk_len = raw_chunk.len();
    for &s in raw_chunk {
        buf.push_back(s);
    }
    let max_keep = chunk_len + delay_samples + 4096;
    while buf.len() > max_keep {
        buf.pop_front();
    }
    if buf.len() >= chunk_len + delay_samples {
        let start = buf.len() - delay_samples - chunk_len;
        buf.iter().skip(start).take(chunk_len).copied().collect()
    } else {
        raw_chunk.to_vec()
    }
}

pub struct EngineController {
    cmd_tx: mpsc::Sender<EngineCommand>,
    pub config: Arc<RwLock<AppConfig>>,
    pub telemetry: Arc<Telemetry>,
    worker: Option<JoinHandle<()>>,
}

impl EngineController {
    pub fn spawn(config: AppConfig, initial_model: RvcModelInfo) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let config_arc = Arc::new(RwLock::new(config));
        let telemetry = Arc::new(Telemetry::new());

        let cfg_clone = Arc::clone(&config_arc);
        let tel_clone = Arc::clone(&telemetry);

        let worker = thread::spawn(move || {
            run_worker(cmd_rx, cfg_clone, tel_clone, initial_model);
        });

        Self {
            cmd_tx,
            config: config_arc,
            telemetry,
            worker: Some(worker),
        }
    }

    pub fn send(&self, cmd: EngineCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn clone_sender(&self) -> mpsc::Sender<EngineCommand> {
        self.cmd_tx.clone()
    }

    pub fn shutdown(&mut self) {
        let _ = self.cmd_tx.send(EngineCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EngineController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn open_streams_with_cfg(cfg: &AppConfig) -> Result<ActiveAudioStreams, String> {
    audio::open_streams(
        cfg.input_device.as_deref(),
        cfg.output_device.as_deref(),
        cfg.monitor_device.as_deref(),
        cfg.monitor_enabled,
    )
}

fn run_worker(
    cmd_rx: mpsc::Receiver<EngineCommand>,
    config: Arc<RwLock<AppConfig>>,
    telemetry: Arc<Telemetry>,
    initial_model: RvcModelInfo,
) {
    let _mmcss = win_sys::promote_audio_thread();
    let _timer = win_sys::enable_high_res_timer();

    let ort_dll = match win_sys::setup_runtime_dll_paths() {
        Ok(p) => p,
        Err(e) => {
            telemetry.set_status(format!("DLL Error: {e}"));
            return;
        }
    };
    let core_models = match models::resolve_core_models() {
        Ok(paths) => paths,
        Err(e) => {
            telemetry.set_status(format!("Core model error: {e}"));
            return;
        }
    };

    let init_cfg = config.read().unwrap().clone();
    let init_f0 = F0Engine::from_str_name(&init_cfg.f0_method);

    let mut neural = match NeuralEngine::new(
        &ort_dll,
        &core_models,
        &initial_model,
        init_f0,
        init_cfg.fp16_enabled,
    ) {
        Ok(eng) => eng,
        Err(e) => {
            telemetry.set_status(format!("ONNX/CUDA error: {e}"));
            return;
        }
    };

    if let Ok(mut ep) = telemetry.active_ep.lock() {
        *ep = neural.active_ep().to_string();
    }
    if let Some(err) = neural.cuda_init_error() {
        if let Ok(mut ce) = telemetry.cuda_init_error.lock() {
            *ce = Some(err.to_string());
        }
        telemetry.push_event(format!("CUDA fallback reason: {err}"));
    }
    if let Ok(mut prec) = telemetry.cv_precision.lock() {
        *prec = neural.cv_precision().to_string();
    }
    if let Ok(mut m) = telemetry.active_model.lock() {
        *m = neural.active_model_name().to_string();
    }
    telemetry.set_status("Warming up CUDA engine...");
    if let Err(e) = neural.warmup(4960, init_f0) {
        telemetry.set_status(format!("Warmup warning: {e}"));
    } else {
        telemetry.set_status("Ready");
    }
    telemetry.is_ready.store(true, Ordering::Release);

    let mut streams: Option<ActiveAudioStreams> = None;
    let mut in_accum_raw: Vec<f32> = Vec::with_capacity(48000);
    let mut ctx_16k: VecDeque<f32> = VecDeque::with_capacity(56000);
    let mut vtsp = VtspSession::new();
    let mut studio_rms_ema = 0.085f32;
    let mut ref_delay_in: VecDeque<f32> = VecDeque::with_capacity(16000);

    // Live A/B Voice Tester buffers (unlimited duration until Stop Rec)
    let mut ab_clip_raw: Vec<f32> = Vec::with_capacity(48000 * 30);
    let mut ab_clip_sr: u32 = 48000;
    let mut ab_play_pos: usize = 0;

    let mut hpf = BiquadHighPass::new(48000, 80.0);
    let mut denoiser = NeuralDenoiser::new(48000);
    let mut gate = NoiseGate::new(48000, -50.0);
    let mut dc_blocker = DcBlocker::new(48000);
    let mut vocal_comp = VocalCompressor::new(48000);
    let mut high_shelf = BiquadHighShelf::new(48000, 3800.0, 1.5);
    let mut deesser = DynamicDeEsser::new(48000);
    let mut rms_prev_scale = 1.0f32;
    let mut prev_in_gain = 1.0f32;
    let mut prev_out_gain = 1.0f32;
    let mut prev_mon_gain = 0.7f32;
    let mut resampler_in_16k = StreamingSincResampler::new(48000, 16000);
    let mut resampler_pass = StreamingSincResampler::new(48000, 48000);
    let mut resampler_model_out = SincResampler::new(neural.model_sample_rate(), 48000);
    let mut resampler_out_mon = StreamingSincResampler::new(48000, 48000);
    let mut sola = SolaCrossfader::new(1200, 768);

    loop {
        let cmd_opt = if streams.is_some() {
            cmd_rx.try_recv().ok()
        } else {
            match cmd_rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        if let Some(cmd) = cmd_opt {
            match cmd {
                EngineCommand::Shutdown => break,
                EngineCommand::Stop => {
                    streams = None;
                    in_accum_raw.clear();
                    ctx_16k.clear();
                    vtsp.reset();
                    studio_rms_ema = 0.085;
                    ref_delay_in.clear();
                    denoiser.reset();
                    resampler_in_16k.reset();
                    resampler_pass.reset();
                    resampler_out_mon.reset();
                    dc_blocker.reset();
                    vocal_comp.reset();
                    deesser.reset();
                    rms_prev_scale = 1.0;
                    sola.reset();
                    telemetry.ab_recording.store(false, Ordering::Release);
                    telemetry.ab_looping.store(false, Ordering::Release);
                    telemetry.is_running.store(false, Ordering::Release);
                    telemetry.gate_open.store(false, Ordering::Release);
                    telemetry.set_in_db(-120.0);
                    telemetry.set_out_db(-120.0);
                    telemetry.set_f0_hz(0.0);
                    telemetry.set_vad_prob(0.0);
                    telemetry.set_status("Stopped");
                }
                EngineCommand::Start | EngineCommand::RestartAudio => {
                    streams = None;
                    in_accum_raw.clear();
                    ctx_16k.clear();
                    vtsp.reset();
                    studio_rms_ema = 0.085;
                    ref_delay_in.clear();
                    denoiser.reset();
                    dc_blocker.reset();
                    vocal_comp.reset();
                    deesser.reset();
                    rms_prev_scale = 1.0;
                    sola.reset();
                    telemetry.ab_recording.store(false, Ordering::Release);
                    let cfg = config.read().unwrap().clone();
                    prev_in_gain = cfg.input_gain;
                    prev_out_gain = cfg.output_gain;
                    prev_mon_gain = cfg.monitor_gain;
                    match open_streams_with_cfg(&cfg) {
                        Ok(s) => {
                            hpf.set_cutoff(s.in_sr, cfg.hpf_hz);
                            denoiser.set_sample_rate(s.in_sr);
                            gate.set_params(s.in_sr, cfg.noise_gate_db);
                            dc_blocker.set_sample_rate(s.out_sr);
                            vocal_comp.set_sample_rate(s.out_sr);
                            high_shelf.set_params(s.out_sr, 3800.0, cfg.clarity_db);
                            deesser.set_sample_rate(s.out_sr);
                            if !resampler_in_16k.matches(s.in_sr, 16000) {
                                resampler_in_16k = StreamingSincResampler::new(s.in_sr, 16000);
                            } else {
                                resampler_in_16k.reset();
                            }
                            if !resampler_pass.matches(s.in_sr, s.out_sr) {
                                resampler_pass = StreamingSincResampler::new(s.in_sr, s.out_sr);
                            } else {
                                resampler_pass.reset();
                            }
                            if !resampler_model_out.matches(neural.model_sample_rate(), s.out_sr) {
                                resampler_model_out =
                                    SincResampler::new(neural.model_sample_rate(), s.out_sr);
                            }
                            if !resampler_out_mon.matches(s.out_sr, s.mon_sr) {
                                resampler_out_mon = StreamingSincResampler::new(s.out_sr, s.mon_sr);
                            } else {
                                resampler_out_mon.reset();
                            }
                            let stream_desc = format!(
                                "in={}Hz out={}Hz mon={}Hz",
                                s.in_sr, s.out_sr, s.mon_sr
                            );
                            if let Ok(mut si) = telemetry.audio_stream_info.lock() {
                                *si = stream_desc.clone();
                            }
                            telemetry.push_event(format!("Audio opened ({stream_desc})"));
                            streams = Some(s);
                            telemetry.is_running.store(true, Ordering::Release);
                            telemetry.set_status("Live Processing");
                        }
                        Err(e) => {
                            telemetry.is_running.store(false, Ordering::Release);
                            telemetry.ab_looping.store(false, Ordering::Release);
                            telemetry.set_status(format!("Audio error: {e}"));
                        }
                    }
                }
                EngineCommand::SwitchModel(model) => {
                    telemetry.set_status(format!("Switching to {}...", model.name));
                    let cur_f0 = F0Engine::from_str_name(&config.read().unwrap().f0_method);
                    match neural.load_rvc_model(&model) {
                        Ok(cache_hit) => {
                            if !cache_hit {
                                let _ = neural.warmup(4960, cur_f0);
                            }
                            if let Ok(mut m) = telemetry.active_model.lock() {
                                *m = model.name.clone();
                            }
                            if let Some(s) = &streams {
                                if !resampler_model_out.matches(model.sample_rate, s.out_sr) {
                                    resampler_model_out =
                                        SincResampler::new(model.sample_rate, s.out_sr);
                                }
                            }
                            dc_blocker.reset();
                            vocal_comp.reset();
                            rms_prev_scale = 1.0;
                            sola.reset();
                            telemetry.set_status(if streams.is_some() {
                                "Live Processing"
                            } else {
                                "Ready"
                            });
                        }
                        Err(e) => {
                            telemetry.set_status(format!("Model error: {e}"));
                        }
                    }
                }
                EngineCommand::StartAbRecord => {
                    ab_clip_raw.clear();
                    ab_play_pos = 0;
                    telemetry.ab_clip_ms.store(0, Ordering::Relaxed);
                    telemetry.ab_looping.store(false, Ordering::Release);
                    telemetry.ab_recording.store(true, Ordering::Release);
                    if streams.is_none() {
                        let cfg = config.read().unwrap().clone();
                        match open_streams_with_cfg(&cfg) {
                            Ok(s) => {
                                ab_clip_sr = s.in_sr;
                                hpf.set_cutoff(s.in_sr, cfg.hpf_hz);
                                denoiser.set_sample_rate(s.in_sr);
                                gate.set_params(s.in_sr, cfg.noise_gate_db);
                                dc_blocker.set_sample_rate(s.out_sr);
                                vocal_comp.set_sample_rate(s.out_sr);
                                high_shelf.set_params(s.out_sr, 3800.0, cfg.clarity_db);
                                deesser.set_sample_rate(s.out_sr);
                                streams = Some(s);
                                telemetry.is_running.store(true, Ordering::Release);
                            }
                            Err(e) => {
                                telemetry.ab_recording.store(false, Ordering::Release);
                                telemetry.set_status(format!("A/B record error: {e}"));
                                continue;
                            }
                        }
                    } else if let Some(s) = &streams {
                        ab_clip_sr = s.in_sr;
                    }
                    telemetry.set_status("Recording A/B sample (click Stop Rec to finish)...");
                }
                EngineCommand::StopAbRecord => {
                    telemetry.ab_recording.store(false, Ordering::Release);
                    let secs = telemetry.ab_clip_ms.load(Ordering::Relaxed) as f32 / 1000.0;
                    telemetry.set_status(format!("A/B clip recorded ({secs:.1}s) — click Loop or Save Analysis"));
                }
                EngineCommand::SetAbLoop(enable) => {
                    if enable && !ab_clip_raw.is_empty() {
                        if streams.is_none() {
                            let cfg = config.read().unwrap().clone();
                            match open_streams_with_cfg(&cfg) {
                                Ok(s) => {
                                    hpf.set_cutoff(s.in_sr, cfg.hpf_hz);
                                    denoiser.set_sample_rate(s.in_sr);
                                    gate.set_params(s.in_sr, cfg.noise_gate_db);
                                    dc_blocker.set_sample_rate(s.out_sr);
                                    vocal_comp.set_sample_rate(s.out_sr);
                                    high_shelf.set_params(s.out_sr, 3800.0, cfg.clarity_db);
                                    streams = Some(s);
                                    telemetry.is_running.store(true, Ordering::Release);
                                }
                                Err(e) => {
                                    telemetry.set_status(format!("A/B loop error: {e}"));
                                    continue;
                                }
                            }
                        }
                        ab_play_pos = 0;
                        vtsp.reset();
                        studio_rms_ema = 0.085;
                        ctx_16k.clear();
                        ref_delay_in.clear();
                        denoiser.reset();
                        sola.reset();
                        rms_prev_scale = 1.0;
                        telemetry.ab_recording.store(false, Ordering::Release);
                        telemetry.ab_looping.store(true, Ordering::Release);
                        telemetry.set_status("A/B loop active (tune parameters live)");
                    } else {
                        telemetry.ab_looping.store(false, Ordering::Release);
                        vtsp.reset();
                        sola.reset();
                        telemetry.set_status(if streams.is_some() {
                            "Live Processing"
                        } else {
                            "Ready"
                        });
                    }
                }
                EngineCommand::SetAbDry(dry) => {
                    telemetry.ab_dry.store(dry, Ordering::Release);
                    sola.reset();
                }
                EngineCommand::SaveAbAnalysis => {
                    telemetry.ab_recording.store(false, Ordering::Release);
                    let was_looping = telemetry.ab_looping.swap(false, Ordering::Release);
                    telemetry.set_status("Saving and analyzing clip...");
                    let cfg = config.read().unwrap().clone();
                    match export_ab_analysis(&ab_clip_raw, ab_clip_sr, &cfg, &mut neural) {
                        Ok(dir) => {
                            telemetry.set_status(format!("Analysis saved: {}", dir.display()));
                        }
                        Err(e) => {
                            telemetry.set_status(format!("Analysis error: {e}"));
                        }
                    }
                    if was_looping {
                        telemetry.ab_looping.store(true, Ordering::Release);
                    }
                }
            }
            continue;
        }

        let Some(s) = &mut streams else {
            continue;
        };

        let cfg = config.read().unwrap().clone();
        let chunk_raw_len = ((s.in_sr as usize * cfg.chunk_ms as usize) / 1000).max(256);
        let out_chunk_len = ((s.out_sr as usize * cfg.chunk_ms as usize) / 1000).max(256);

        let is_ab_loop = telemetry.ab_looping.load(Ordering::Relaxed) && !ab_clip_raw.is_empty();
        let mut raw_chunk: Vec<f32> = if is_ab_loop {
            // Drain mic buffer quietly while looping recorded clip
            while s.in_cons.try_pop().is_some() {}
            // Pace A/B playback against WASAPI output ring buffer
            if s.out_prod.occupied_len() > out_chunk_len * 2 {
                thread::sleep(Duration::from_millis(2));
                continue;
            }
            let mut slice = Vec::with_capacity(chunk_raw_len);
            for _ in 0..chunk_raw_len {
                slice.push(ab_clip_raw[ab_play_pos]);
                ab_play_pos += 1;
                if ab_play_pos >= ab_clip_raw.len() {
                    ab_play_pos = 0;
                }
            }
            slice
        } else {
            // Drain lock-free audio input ring buffer
            while let Some(sample) = s.in_cons.try_pop() {
                if telemetry.ab_recording.load(Ordering::Relaxed) {
                    ab_clip_raw.push(sample);
                    let ms = ((ab_clip_raw.len() as u64 * 1000) / s.in_sr.max(1) as u64) as u32;
                    telemetry.ab_clip_ms.store(ms, Ordering::Relaxed);
                }
                in_accum_raw.push(sample);
            }

            if in_accum_raw.len() < chunk_raw_len {
                thread::sleep(Duration::from_millis(1));
                continue;
            }

            // Prevent runaway backlog if system stalled
            if in_accum_raw.len() > chunk_raw_len * 4 {
                let drop_count = in_accum_raw.len() - chunk_raw_len * 2;
                in_accum_raw.drain(0..drop_count);
                vtsp.reset();
                ctx_16k.clear();
                denoiser.reset();
                sola.reset();
                ref_delay_in.clear();
            }

            in_accum_raw.drain(0..chunk_raw_len).collect()
        };

        let t_total = Instant::now();

        apply_gain_ramped(&mut raw_chunk, &mut prev_in_gain, cfg.input_gain);
        hpf.set_cutoff(s.in_sr, cfg.hpf_hz);
        hpf.process_in_place(&mut raw_chunk);

        let vad_prob = if cfg.denoiser_enabled {
            denoiser.set_sample_rate(s.in_sr);
            denoiser.process(&mut raw_chunk)
        } else {
            1.0
        };
        telemetry.set_vad_prob(vad_prob);

        // Preserve un-chopped audio for neural ContentVec/RMVPE analysis so plosive onsets & soft breaths survive intact
        let analysis_chunk = raw_chunk.clone();

        let raw_db = rms_dbfs(&raw_chunk);
        gate.set_params(s.in_sr, cfg.noise_gate_db);
        let gate_active = gate.process_in_place(&mut raw_chunk);

        telemetry.gate_open.store(gate_active, Ordering::Relaxed);
        telemetry.set_in_db(raw_db);
        push_waveform(&telemetry.waveform_in, &raw_chunk);

        let eff_la_ms = cfg.lookahead_ms.max(10) as usize;
        let target_delay =
            (s.in_sr as usize * (eff_la_ms + cfg.crossfade_ms as usize + 30)) / 1000;
        let aligned_ref = push_and_get_delayed_ref(&mut ref_delay_in, &raw_chunk, target_delay);

        let force_dry = cfg.pass_through || (is_ab_loop && telemetry.ab_dry.load(Ordering::Relaxed));
        let f0_engine = F0Engine::from_str_name(&cfg.f0_method);

        let mut pre_gain_out: Vec<f32> = if force_dry {
            telemetry.set_f0_hz(0.0);
            telemetry.set_timings(0.0, 0.0, 0.0, 0.0, t_total.elapsed().as_secs_f32() * 1000.0);
            if !resampler_pass.matches(s.in_sr, s.out_sr) {
                resampler_pass = StreamingSincResampler::new(s.in_sr, s.out_sr);
            }
            let mut pass = resampler_pass.process(&raw_chunk);
            pass.resize(out_chunk_len, 0.0);
            pass
        } else {
            if !resampler_in_16k.matches(s.in_sr, 16000) {
                resampler_in_16k = StreamingSincResampler::new(s.in_sr, 16000);
            }
            let chunk_16k = resampler_in_16k.process(&analysis_chunk);
            if gate_active && !chunk_16k.is_empty() {
                let c_rms = (chunk_16k.iter().map(|&x| x * x).sum::<f32>()
                    / chunk_16k.len() as f32)
                    .sqrt();
                if c_rms > 0.015 {
                    studio_rms_ema = (0.94 * studio_rms_ema + 0.06 * c_rms).clamp(0.055, 0.14);
                }
            }

            if cfg.vtsp_enabled {
                let delta_frames = vtsp.push_audio_16k(&chunk_16k);
                if !gate_active {
                    vtsp.advance_silence(delta_frames);
                    rms_prev_scale = 1.0;
                    telemetry.set_f0_hz(0.0);
                    telemetry.set_timings(
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        t_total.elapsed().as_secs_f32() * 1000.0,
                    );
                    sola.drain_fade_out(out_chunk_len)
                } else {
                    let front = vtsp.build_front_windows(
                        cfg.extra_ms,
                        cfg.chunk_ms,
                        delta_frames,
                        f0_engine.to_grid(),
                        cfg.input_agc,
                    );
                    match neural.infer_vtsp(
                        &mut vtsp,
                        f0_engine,
                        &front.cv_input_16k,
                        &front.f0_input_16k,
                        &front.frame_stats_new,
                        front.delta_frames,
                        cfg.chunk_ms,
                        cfg.crossfade_ms,
                        cfg.lookahead_ms,
                        cfg.rvc_left_ctx_frames(),
                        cfg.pitch_shift,
                        cfg.formant_shift,
                        cfg.rmvpe_threshold,
                        cfg.consonant_protect,
                        cfg.f0_median_filter,
                    ) {
                        Ok(res) => {
                            let out_fade_len =
                                ((s.out_sr as usize * cfg.crossfade_ms as usize) / 1000).max(64);
                            let out_search_len = (s.out_sr as usize * 16) / 1000;

                            let trim_m = ((res.model_sr as usize * eff_la_ms) / 1000)
                                .min(res.audio.len() / 2);
                            let valid_end = res.audio.len().saturating_sub(trim_m);
                            let need_m = ((res.model_sr as usize
                                * (cfg.chunk_ms as usize + cfg.crossfade_ms as usize + 16))
                                / 1000)
                                .max(256);
                            let tail_start = valid_end.saturating_sub(need_m);
                            let active_m = &res.audio[tail_start..valid_end];

                            if !resampler_model_out.matches(res.model_sr, s.out_sr) {
                                resampler_model_out = SincResampler::new(res.model_sr, s.out_sr);
                            }
                            let candidate_out = resampler_model_out.resample(active_m);

                            sola.reconfigure(out_fade_len, out_search_len);
                            let mut stitched = sola.process(&candidate_out, out_chunk_len);
                            dc_blocker.process_in_place(&mut stitched);

                            apply_rms_envelope_match(
                                &aligned_ref,
                                &mut stitched,
                                cfg.rms_mix_rate,
                                &mut rms_prev_scale,
                            );

                            let total_ms = t_total.elapsed().as_secs_f32() * 1000.0;
                            telemetry.set_f0_hz(res.mean_f0_hz);
                            telemetry.set_timings(
                                res.cv_ms,
                                res.f0_ms,
                                res.front_ms,
                                res.rvc_ms,
                                total_ms,
                            );
                            stitched
                        }
                        Err(e) => {
                            telemetry.set_status(format!("VTSP inference error: {e}"));
                            vec![0.0; out_chunk_len]
                        }
                    }
                }
            } else {
                // Decoupled Ultra-Context Studio HQ path (up to ~3s ContentVec + clean 1.91s RMVPE + wide RVC synth)
                let chunk_16k_len = (16 * cfg.chunk_ms as usize).max(320);
                let fade_16k_len = 16 * cfg.crossfade_ms as usize;
                let search_16k_len = 16 * 16;
                let la_16k_len = 16 * eff_la_ms;
                let extra_16k_len = 16 * cfg.extra_ms as usize;
                let raw_win = extra_16k_len
                    + search_16k_len
                    + fade_16k_len
                    + chunk_16k_len
                    + la_16k_len;
                let win_16k = ((raw_win + 319) / 320) * 320;

                for sample in chunk_16k {
                    ctx_16k.push_back(sample);
                }
                while ctx_16k.len() > win_16k {
                    ctx_16k.pop_front();
                }

                if !gate_active {
                    rms_prev_scale = 1.0;
                    telemetry.set_f0_hz(0.0);
                    telemetry.set_timings(
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        t_total.elapsed().as_secs_f32() * 1000.0,
                    );
                    sola.drain_fade_out(out_chunk_len)
                } else {
                    let mut input_16k = vec![0.0f32; win_16k];
                    let start_pad = win_16k.saturating_sub(ctx_16k.len());
                    for (i, &v) in ctx_16k.iter().enumerate() {
                        input_16k[start_pad + i] = v;
                    }

                    let rvc_synth_frames = cfg.rvc_left_ctx_frames().max(32)
                        + 2
                        + ((cfg.crossfade_ms as usize + 9) / 10)
                        + ((cfg.chunk_ms as usize + 9) / 10)
                        + ((eff_la_ms + 9) / 10)
                        + 2;

                    match neural.infer_studio_hq(
                        &input_16k,
                        studio_rms_ema,
                        rvc_synth_frames,
                        cfg.pitch_shift,
                        cfg.formant_shift,
                        cfg.rmvpe_threshold,
                        cfg.f0_median_filter,
                        f0_engine,
                        cfg.input_agc,
                    ) {
                        Ok(res) => {
                            let out_fade_len =
                                ((s.out_sr as usize * cfg.crossfade_ms as usize) / 1000).max(64);
                            let out_search_len = (s.out_sr as usize * 16) / 1000;

                            let trim_m = ((res.model_sr as usize * eff_la_ms) / 1000)
                                .min(res.audio.len() / 2);
                            let valid_end = res.audio.len().saturating_sub(trim_m);
                            let need_m = ((res.model_sr as usize
                                * (cfg.chunk_ms as usize + cfg.crossfade_ms as usize + 16))
                                / 1000)
                                .max(256);
                            let tail_start = valid_end.saturating_sub(need_m);
                            let active_m = &res.audio[tail_start..valid_end];

                            if !resampler_model_out.matches(res.model_sr, s.out_sr) {
                                resampler_model_out = SincResampler::new(res.model_sr, s.out_sr);
                            }
                            let candidate_out = resampler_model_out.resample(active_m);

                            sola.reconfigure(out_fade_len, out_search_len);
                            let mut stitched = sola.process(&candidate_out, out_chunk_len);
                            dc_blocker.process_in_place(&mut stitched);

                            apply_rms_envelope_match(
                                &aligned_ref,
                                &mut stitched,
                                cfg.rms_mix_rate,
                                &mut rms_prev_scale,
                            );

                            let total_ms = t_total.elapsed().as_secs_f32() * 1000.0;
                            telemetry.set_f0_hz(res.mean_f0_hz);
                            telemetry.set_timings(
                                res.cv_ms,
                                res.f0_ms,
                                res.front_ms,
                                res.rvc_ms,
                                total_ms,
                            );
                            stitched
                        }
                        Err(e) => {
                            telemetry.set_status(format!("Inference error: {e}"));
                            vec![0.0; out_chunk_len]
                        }
                    }
                }
            }
        };

        if cfg.vocal_comp {
            vocal_comp.set_sample_rate(s.out_sr);
            vocal_comp.process_in_place(&mut pre_gain_out);
        }

        high_shelf.set_params(s.out_sr, 3800.0, cfg.clarity_db);
        high_shelf.process_in_place(&mut pre_gain_out);

        if cfg.deesser_enabled {
            deesser.set_sample_rate(s.out_sr);
            deesser.process_in_place(&mut pre_gain_out);
        }

        let mut primary_out = pre_gain_out.clone();
        apply_gain_ramped(&mut primary_out, &mut prev_out_gain, cfg.output_gain);
        soft_limit_in_place(&mut primary_out);

        let out_rms_db = rms_dbfs(&primary_out);
        telemetry.set_out_db(out_rms_db);
        push_waveform(&telemetry.waveform_out, &primary_out);
        let drops = s.underruns.load(Ordering::Relaxed);
        telemetry.underruns.store(drops, Ordering::Relaxed);
        let (cv_ms, f0_ms, rvc_ms, total_ms) = telemetry.timings();
        telemetry.record_chunk(format!(
            "mode={} gate={} in={raw_db:.1}dB out={out_rms_db:.1}dB f0={:.1}Hz cv={cv_ms:.1} f0ms={f0_ms:.1} rvc={rvc_ms:.1} tot={total_ms:.1}ms drop={drops}",
            if force_dry { "DRY" } else { "WET" },
            if gate_active { "open" } else { "shut" },
            telemetry.f0_hz(),
        ));

        let occ = s.out_prod.occupied_len();
        let max_occ = (out_chunk_len * 2).max(s.out_sr as usize / 4);
        let skip_silent = if occ > max_occ && out_rms_db < -42.0 {
            (occ - out_chunk_len).min(out_chunk_len / 4)
        } else {
            0
        };
        for sample in primary_out.into_iter().skip(skip_silent) {
            let _ = s.out_prod.try_push(sample);
        }

        if let Some(mon_prod) = &mut s.mon_prod {
            if !resampler_out_mon.matches(s.out_sr, s.mon_sr) {
                resampler_out_mon = StreamingSincResampler::new(s.out_sr, s.mon_sr);
            }
            let mut mon_out = if s.mon_sr != s.out_sr {
                resampler_out_mon.process(&pre_gain_out)
            } else {
                pre_gain_out
            };
            apply_gain_ramped(&mut mon_out, &mut prev_mon_gain, cfg.monitor_gain);
            soft_limit_in_place(&mut mon_out);
            for sample in mon_out {
                let _ = mon_prod.try_push(sample);
            }
        }
    }
}

#[derive(Serialize)]
struct AnalysisChunkTelemetry {
    idx: usize,
    in_db: f32,
    out_db: f32,
    vad: f32,
    gate_open: bool,
    f0_hz: f32,
    front_ms: f32,
    rvc_ms: f32,
    rvc_frames: usize,
    delta_frames: usize,
}

#[derive(Serialize)]
struct AnalysisReport {
    version: String,
    active_ep: String,
    cv_precision: String,
    active_model: String,
    model_sample_rate: u32,
    clip_sample_rate: u32,
    clip_duration_sec: f32,
    raw_rms_dbfs: f32,
    converted_rms_dbfs: f32,
    voiced_chunks: usize,
    total_chunks: usize,
    mean_f0_hz: f32,
    config: AppConfig,
    chunks: Vec<AnalysisChunkTelemetry>,
}

fn analysis_output_dir() -> PathBuf {
    let ws = PathBuf::from(r"c:\Users\maria\Desktop\Voicething");
    if ws.is_dir() {
        return ws.join("analysis");
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("analysis");
        }
    }
    PathBuf::from("analysis")
}

pub fn write_wav_f32_mono(path: &Path, sr: u32, samples: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    for &s in samples {
        let s16 = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer
            .write_sample(s16)
            .map_err(|e| format!("Failed to write {}: {e}", path.display()))?;
    }
    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize {}: {e}", path.display()))
}

fn export_ab_analysis(
    clip_raw: &[f32],
    clip_sr: u32,
    cfg: &AppConfig,
    neural: &mut NeuralEngine,
) -> Result<PathBuf, String> {
    export_ab_analysis_with_prefix(clip_raw, clip_sr, cfg, neural, "analysis", true)
}

pub fn read_wav_mono(wav_path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut reader = hound::WavReader::open(wav_path)
        .map_err(|e| format!("Failed to open {}: {e}", wav_path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let raw_interleaved: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader
            .samples::<f32>()
            .map(|s| s.unwrap_or(0.0))
            .collect(),
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|s| s.unwrap_or(0) as f32 / 32768.0)
            .collect(),
        (hound::SampleFormat::Int, 24 | 32) => {
            let max_val = (1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 / max_val)
                .collect()
        }
        _ => {
            return Err(format!(
                "Unsupported WAV format {:?} {}bit",
                spec.sample_format, spec.bits_per_sample
            ))
        }
    };
    let mono: Vec<f32> = if channels == 1 {
        raw_interleaved
    } else {
        raw_interleaved
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect()
    };
    Ok((mono, spec.sample_rate))
}

pub fn reprocess_analysis_wav(
    wav_path: &Path,
    cfg: &AppConfig,
    neural: &mut NeuralEngine,
) -> Result<PathBuf, String> {
    let (mono, sr) = read_wav_mono(wav_path)?;
    export_ab_analysis_with_prefix(
        &mono,
        sr,
        cfg,
        neural,
        "analysis_calibrated",
        false,
    )
}

pub fn export_ab_analysis_to_dir(
    clip_raw: &[f32],
    clip_sr: u32,
    cfg: &AppConfig,
    neural: &mut NeuralEngine,
    out_dir: &Path,
    stem: &str,
) -> Result<(f32, usize, usize, f32), String> {
    export_ab_analysis_core(
        clip_raw,
        clip_sr,
        cfg,
        neural,
        out_dir,
        &format!("{stem}.wav"),
        &format!("{stem}.json"),
        None,
    )
}

pub fn export_ab_analysis_with_prefix(
    clip_raw: &[f32],
    clip_sr: u32,
    cfg: &AppConfig,
    neural: &mut NeuralEngine,
    prefix: &str,
    write_raw: bool,
) -> Result<PathBuf, String> {
    let out_dir = analysis_output_dir();
    let raw_name = write_raw.then(|| format!("{prefix}_raw.wav"));
    let _ = export_ab_analysis_core(
        clip_raw,
        clip_sr,
        cfg,
        neural,
        &out_dir,
        &format!("{prefix}_converted.wav"),
        &format!("{prefix}_report.json"),
        raw_name.as_deref(),
    )?;
    Ok(out_dir)
}

fn export_ab_analysis_core(
    clip_raw: &[f32],
    clip_sr: u32,
    cfg: &AppConfig,
    neural: &mut NeuralEngine,
    out_dir: &Path,
    conv_name: &str,
    report_name: &str,
    raw_name: Option<&str>,
) -> Result<(f32, usize, usize, f32), String> {
    if clip_raw.is_empty() {
        return Err("No recorded A/B clip".to_string());
    }
    let sr = clip_sr.max(8000);
    let out_sr = sr;
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    let chunk_raw_len = ((sr as usize * cfg.chunk_ms as usize) / 1000).max(256);
    let out_chunk_len = ((out_sr as usize * cfg.chunk_ms as usize) / 1000).max(256);

    let mut vtsp = VtspSession::new();
    let mut studio_rms_ema = 0.085f32;
    let mut ctx_16k: VecDeque<f32> = VecDeque::with_capacity(56000);
    let mut ref_delay_in: VecDeque<f32> = VecDeque::with_capacity(16000);
    let mut hpf = BiquadHighPass::new(sr, cfg.hpf_hz);
    let mut denoiser = NeuralDenoiser::new(sr);
    let mut gate = NoiseGate::new(sr, cfg.noise_gate_db);
    let mut dc_blocker = DcBlocker::new(out_sr);
    let mut vocal_comp = VocalCompressor::new(out_sr);
    let mut high_shelf = BiquadHighShelf::new(out_sr, 3800.0, cfg.clarity_db);
    let mut deesser = DynamicDeEsser::new(out_sr);
    let mut resampler_in_16k = StreamingSincResampler::new(sr, 16000);
    let mut resampler_model_out = SincResampler::new(neural.model_sample_rate(), out_sr);
    let mut sola = SolaCrossfader::new(
        ((out_sr as usize * cfg.crossfade_ms as usize) / 1000).max(64),
        (out_sr as usize * 16) / 1000,
    );
    let mut rms_prev_scale = 1.0f32;
    let mut prev_in_gain = cfg.input_gain;
    let mut prev_out_gain = cfg.output_gain;

    let mut converted_all = Vec::with_capacity(clip_raw.len() + out_chunk_len);
    let mut chunks_tel = Vec::new();
    let f0_engine = F0Engine::from_str_name(&cfg.f0_method);

    let mut f0_sum = 0.0f32;
    let mut voiced_chunks = 0usize;

    for (idx, chunk) in clip_raw.chunks(chunk_raw_len).enumerate() {
        let mut raw_chunk = chunk.to_vec();
        if raw_chunk.len() < chunk_raw_len {
            raw_chunk.resize(chunk_raw_len, 0.0);
        }

        apply_gain_ramped(&mut raw_chunk, &mut prev_in_gain, cfg.input_gain);
        hpf.process_in_place(&mut raw_chunk);

        let vad = if cfg.denoiser_enabled {
            denoiser.process(&mut raw_chunk)
        } else {
            1.0
        };
        let analysis_chunk = raw_chunk.clone();
        let in_db = rms_dbfs(&raw_chunk);
        let gate_active = gate.process_in_place(&mut raw_chunk);

        let eff_la_ms = cfg.lookahead_ms.max(10) as usize;
        let target_delay = (sr as usize * (eff_la_ms + cfg.crossfade_ms as usize + 30)) / 1000;
        let aligned_ref = push_and_get_delayed_ref(&mut ref_delay_in, &raw_chunk, target_delay);
        let chunk_16k = resampler_in_16k.process(&analysis_chunk);
        if gate_active && !chunk_16k.is_empty() {
            let c_rms =
                (chunk_16k.iter().map(|&x| x * x).sum::<f32>() / chunk_16k.len() as f32).sqrt();
            if c_rms > 0.015 {
                studio_rms_ema = (0.94 * studio_rms_ema + 0.06 * c_rms).clamp(0.055, 0.14);
            }
        }

        let mut f0_hz = 0.0f32;
        let mut front_ms = 0.0f32;
        let mut rvc_ms = 0.0f32;
        let mut rvc_frames = 0usize;
        let mut delta_frames = 0usize;

        let mut pre_gain_out = if cfg.vtsp_enabled {
            delta_frames = vtsp.push_audio_16k(&chunk_16k);
            if !gate_active {
                vtsp.advance_silence(delta_frames);
                rms_prev_scale = 1.0;
                sola.drain_fade_out(out_chunk_len)
            } else {
                let front = vtsp.build_front_windows(
                    cfg.extra_ms,
                    cfg.chunk_ms,
                    delta_frames,
                    f0_engine.to_grid(),
                    cfg.input_agc,
                );
                let res = neural.infer_vtsp(
                    &mut vtsp,
                    f0_engine,
                    &front.cv_input_16k,
                    &front.f0_input_16k,
                    &front.frame_stats_new,
                    front.delta_frames,
                    cfg.chunk_ms,
                    cfg.crossfade_ms,
                    cfg.lookahead_ms,
                    cfg.rvc_left_ctx_frames(),
                    cfg.pitch_shift,
                    cfg.formant_shift,
                    cfg.rmvpe_threshold,
                    cfg.consonant_protect,
                    cfg.f0_median_filter,
                )?;
                f0_hz = res.mean_f0_hz;
                front_ms = res.front_ms;
                rvc_ms = res.rvc_ms;
                rvc_frames = res.rvc_frames;

                let trim_m = ((res.model_sr as usize * eff_la_ms) / 1000).min(res.audio.len() / 2);
                let valid_end = res.audio.len().saturating_sub(trim_m);
                let need_m = ((res.model_sr as usize
                    * (cfg.chunk_ms as usize + cfg.crossfade_ms as usize + 16))
                    / 1000)
                    .max(256);
                let tail_start = valid_end.saturating_sub(need_m);
                let active_m = &res.audio[tail_start..valid_end];
                if !resampler_model_out.matches(res.model_sr, out_sr) {
                    resampler_model_out = SincResampler::new(res.model_sr, out_sr);
                }
                let candidate_out = resampler_model_out.resample(active_m);
                let mut stitched = sola.process(&candidate_out, out_chunk_len);
                dc_blocker.process_in_place(&mut stitched);
                apply_rms_envelope_match(
                    &aligned_ref,
                    &mut stitched,
                    cfg.rms_mix_rate,
                    &mut rms_prev_scale,
                );
                stitched
            }
        } else {
            let chunk_16k_len = (16 * cfg.chunk_ms as usize).max(320);
            let fade_16k_len = 16 * cfg.crossfade_ms as usize;
            let search_16k_len = 16 * 16;
            let la_16k_len = 16 * eff_la_ms;
            let extra_16k_len = 16 * cfg.extra_ms as usize;
            let raw_win =
                extra_16k_len + search_16k_len + fade_16k_len + chunk_16k_len + la_16k_len;
            let win_16k = ((raw_win + 319) / 320) * 320;
            for sample in chunk_16k {
                ctx_16k.push_back(sample);
            }
            while ctx_16k.len() > win_16k {
                ctx_16k.pop_front();
            }
            if !gate_active {
                rms_prev_scale = 1.0;
                sola.drain_fade_out(out_chunk_len)
            } else {
                let mut input_16k = vec![0.0f32; win_16k];
                let start_pad = win_16k.saturating_sub(ctx_16k.len());
                for (i, &v) in ctx_16k.iter().enumerate() {
                    input_16k[start_pad + i] = v;
                }
                let rvc_synth_frames = cfg.rvc_left_ctx_frames().max(32)
                    + 2
                    + ((cfg.crossfade_ms as usize + 9) / 10)
                    + ((cfg.chunk_ms as usize + 9) / 10)
                    + ((eff_la_ms + 9) / 10)
                    + 2;
                let res = neural.infer_studio_hq(
                    &input_16k,
                    studio_rms_ema,
                    rvc_synth_frames,
                    cfg.pitch_shift,
                    cfg.formant_shift,
                    cfg.rmvpe_threshold,
                    cfg.f0_median_filter,
                    f0_engine,
                    cfg.input_agc,
                )?;
                f0_hz = res.mean_f0_hz;
                front_ms = res.front_ms;
                rvc_ms = res.rvc_ms;
                rvc_frames = res.rvc_frames;
                let trim_m = ((res.model_sr as usize * eff_la_ms) / 1000).min(res.audio.len() / 2);
                let valid_end = res.audio.len().saturating_sub(trim_m);
                let need_m = ((res.model_sr as usize
                    * (cfg.chunk_ms as usize + cfg.crossfade_ms as usize + 16))
                    / 1000)
                    .max(256);
                let tail_start = valid_end.saturating_sub(need_m);
                let active_m = &res.audio[tail_start..valid_end];
                if !resampler_model_out.matches(res.model_sr, out_sr) {
                    resampler_model_out = SincResampler::new(res.model_sr, out_sr);
                }
                let candidate_out = resampler_model_out.resample(active_m);
                let mut stitched = sola.process(&candidate_out, out_chunk_len);
                dc_blocker.process_in_place(&mut stitched);
                apply_rms_envelope_match(
                    &aligned_ref,
                    &mut stitched,
                    cfg.rms_mix_rate,
                    &mut rms_prev_scale,
                );
                stitched
            }
        };

        if cfg.vocal_comp {
            vocal_comp.process_in_place(&mut pre_gain_out);
        }
        high_shelf.process_in_place(&mut pre_gain_out);
        if cfg.deesser_enabled {
            deesser.process_in_place(&mut pre_gain_out);
        }
        apply_gain_ramped(&mut pre_gain_out, &mut prev_out_gain, cfg.output_gain);
        soft_limit_in_place(&mut pre_gain_out);

        let out_db = rms_dbfs(&pre_gain_out);
        if f0_hz > 1.0 {
            f0_sum += f0_hz;
            voiced_chunks += 1;
        }
        converted_all.extend_from_slice(&pre_gain_out);
        chunks_tel.push(AnalysisChunkTelemetry {
            idx,
            in_db,
            out_db,
            vad,
            gate_open: gate_active,
            f0_hz,
            front_ms,
            rvc_ms,
            rvc_frames,
            delta_frames,
        });
    }

    converted_all.truncate(clip_raw.len());
    if let Some(rn) = raw_name {
        let raw_path = out_dir.join(rn);
        write_wav_f32_mono(&raw_path, sr, clip_raw)?;
    }
    let conv_path = out_dir.join(conv_name);
    write_wav_f32_mono(&conv_path, out_sr, &converted_all)?;

    let conv_rms = rms_dbfs(&converted_all);
    let mean_f0 = if voiced_chunks > 0 {
        f0_sum / voiced_chunks as f32
    } else {
        0.0
    };
    let total_chunks = chunks_tel.len();

    let report = AnalysisReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        active_ep: neural.active_ep().to_string(),
        cv_precision: neural.cv_precision().to_string(),
        active_model: neural.active_model_name().to_string(),
        model_sample_rate: neural.model_sample_rate(),
        clip_sample_rate: sr,
        clip_duration_sec: clip_raw.len() as f32 / sr as f32,
        raw_rms_dbfs: rms_dbfs(clip_raw),
        converted_rms_dbfs: conv_rms,
        voiced_chunks,
        total_chunks,
        mean_f0_hz: mean_f0,
        config: cfg.clone(),
        chunks: chunks_tel,
    };
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize analysis report: {e}"))?;
    fs::write(out_dir.join(report_name), json)
        .map_err(|e| format!("Failed to write {report_name}: {e}"))?;

    Ok((conv_rms, voiced_chunks, total_chunks, mean_f0))
}
