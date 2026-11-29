#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod audio;
mod config;
mod diag;
mod dsp;
mod engine;
mod hotkeys;
mod models;
mod neural;
mod pth_import;
mod ui;
mod updater;
mod vtsp;
mod win_sys;

use crate::config::AppConfig;
use crate::dsp::{
    DcBlocker, DynamicDeEsser, NeuralDenoiser, SincResampler, SolaCrossfader,
    StreamingSincResampler, VocalCompressor,
};
use crate::engine::EngineController;
use crate::neural::{F0Engine, NeuralEngine};
use crate::ui::VoiceThingApp;
use crate::vtsp::VtspSession;
use eframe::egui;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn print_help() {
    println!(
        "VoiceThing Studio v{}\n\
         Pure-Rust RVC Neural Voice Changer (VTSP v4 + ContentVec-FP16 + SwiftF0 + RNNoise)\n\n\
         USAGE:\n\
           voicething-studio [OPTIONS]\n\n\
         OPTIONS:\n\
           --benchmark            Run offline CUDA + VTSP v4 streaming benchmark and write benchmark_out.wav\n\
           --reprocess-analysis   Reprocess analysis_raw.wav offline and emit analysis_calibrated_*\n\
           --import-model <PATH>  Convert/import an RVC v2 .pth or .onnx model into models/rvc/\n\
           --verify-model <ID>    Load model ID on CUDA and verify synthetic voice inference\n\
           --check-update         Check GitHub Releases for a newer VoiceThing Studio version\n\
           --export-diag          Save a diagnostics report to Desktop\\VoiceThing_Diagnostics.txt\n\
           -h, --help             Print help information\n\
           -V, --version          Print version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn generate_harmonic_voice_test(sample_rate: u32, duration_sec: f32, f0_hz: f32) -> Vec<f32> {
    generate_harmonic_voice_amp(sample_rate, duration_sec, f0_hz, 0.14)
}

fn generate_harmonic_voice_amp(
    sample_rate: u32,
    duration_sec: f32,
    f0_hz: f32,
    amp_scale: f32,
) -> Vec<f32> {
    let len = (sample_rate as f32 * duration_sec).round() as usize;
    let fade = (sample_rate as usize / 50).max(1);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / sample_rate as f32;
        let mut s = 0.0f32;
        for h in 1..=8 {
            let amp = 1.0 / (h as f32).powf(1.1);
            s += amp * (2.0 * std::f32::consts::PI * f0_hz * h as f32 * t).sin();
        }
        let env = if i < fade {
            i as f32 / fade as f32
        } else if i + fade >= len {
            (len - 1 - i) as f32 / fade as f32
        } else {
            1.0
        };
        out.push(s * amp_scale * env);
    }
    out
}

fn max_chunk_seam_jump(audio: &[f32], chunk_samples: usize) -> f32 {
    if chunk_samples == 0 || audio.len() <= chunk_samples {
        return 0.0;
    }
    let mut max_jump = 0.0f32;
    let mut pos = chunk_samples;
    while pos < audio.len() {
        let j = (audio[pos] - audio[pos - 1]).abs();
        if j > max_jump {
            max_jump = j;
        }
        pos += chunk_samples;
    }
    max_jump
}

fn run_vtsp_streaming_bench_amp(
    neural: &mut NeuralEngine,
    f0_engine: F0Engine,
    chunk_ms: u32,
    extra_ms: u32,
    crossfade_ms: u32,
    chunks: usize,
    amp_scale: f32,
) -> Result<(f32, f32, f32, f32, f32, Vec<f32>, f32, usize), String> {
    let mut vtsp = VtspSession::new();
    let model_sr = neural.model_sample_rate();
    let chunk_48k_len = 48 * chunk_ms as usize;
    let total_48k = chunk_48k_len * chunks;
    let full_voice_48k =
        generate_harmonic_voice_amp(48000, total_48k as f32 / 48000.0, 220.0, amp_scale);

    let out_chunk_len = ((model_sr as usize * chunk_ms as usize) / 1000).max(256);
    let out_fade_len = ((model_sr as usize * crossfade_ms as usize) / 1000).max(64);
    let out_search_len = (model_sr as usize * 16) / 1000;

    let mut denoiser = NeuralDenoiser::new(48000);
    let in_rs = SincResampler::new(48000, 16000);
    let mut sola = SolaCrossfader::new(out_fade_len, out_search_len);
    let mut dc = DcBlocker::new(model_sr);
    let mut comp = VocalCompressor::new(model_sr);
    let mut deesser = DynamicDeEsser::new(model_sr);

    let mut continuous_out: Vec<f32> = Vec::with_capacity(out_chunk_len * chunks);
    let mut last_f0 = 0.0f32;
    let mut rvc_frames_last = 0usize;

    let mut cv_sum = 0.0f32;
    let mut f0_sum = 0.0f32;
    let mut front_sum = 0.0f32;
    let mut rvc_sum = 0.0f32;
    let mut wall_sum = 0.0f32;
    let measured_runs = (chunks - 1).max(1) as f32;

    for idx in 0..chunks {
        let start = idx * chunk_48k_len;
        let mut raw_chunk = full_voice_48k[start..start + chunk_48k_len].to_vec();

        let t_pass = Instant::now();
        let _vad = denoiser.process(&mut raw_chunk);
        let chunk_16k = in_rs.resample(&raw_chunk);
        let delta_frames = vtsp.push_audio_16k(&chunk_16k);
        let front = vtsp.build_front_windows(
            extra_ms,
            chunk_ms,
            delta_frames,
            f0_engine.to_grid(),
            true,
        );

        let res = neural.infer_vtsp(
            &mut vtsp,
            f0_engine,
            &front.cv_input_16k,
            &front.f0_input_16k,
            &front.frame_stats_new,
            front.delta_frames,
            chunk_ms,
            crossfade_ms,
            10,
            12,
            0.0,
            0.0,
            0.03,
            0.33,
            true,
        )?;
        let pass_ms = t_pass.elapsed().as_secs_f32() * 1000.0;

        let trim_m = (res.model_sr as usize / 100).min(res.audio.len() / 2);
        let valid_end = res.audio.len().saturating_sub(trim_m);
        let need_m = ((res.model_sr as usize * (chunk_ms as usize + crossfade_ms as usize + 16))
            / 1000)
            .max(256);
        let tail_start = valid_end.saturating_sub(need_m);
        let mut active_m = res.audio[tail_start..valid_end].to_vec();

        dc.process_in_place(&mut active_m);
        let mut stitched = sola.process(&active_m, out_chunk_len);
        comp.process_in_place(&mut stitched);
        deesser.process_in_place(&mut stitched);
        dsp::soft_limit_in_place(&mut stitched);

        continuous_out.extend_from_slice(&stitched);

        if idx > 0 {
            cv_sum += res.cv_ms;
            f0_sum += res.f0_ms;
            front_sum += res.front_ms;
            rvc_sum += res.rvc_ms;
            wall_sum += pass_ms;
        }
        last_f0 = res.mean_f0_hz;
        rvc_frames_last = res.rvc_frames;
    }

    Ok((
        cv_sum / measured_runs,
        f0_sum / measured_runs,
        front_sum / measured_runs,
        rvc_sum / measured_runs,
        wall_sum / measured_runs,
        continuous_out,
        last_f0,
        rvc_frames_last,
    ))
}

fn run_vtsp_streaming_bench(
    neural: &mut NeuralEngine,
    f0_engine: F0Engine,
    chunk_ms: u32,
    extra_ms: u32,
    crossfade_ms: u32,
    chunks: usize,
) -> Result<(f32, f32, f32, f32, f32, Vec<f32>, f32, usize), String> {
    run_vtsp_streaming_bench_amp(neural, f0_engine, chunk_ms, extra_ms, crossfade_ms, chunks, 0.14)
}

fn run_benchmark() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case("egirl"))
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for benchmark".to_string())?;

    println!("ORT DLL: {}", ort_dll.display());
    println!(
        "Benchmark model: {} ({} Hz) | SwiftF0={} | ContentVecFP16={}",
        model.name,
        model.sample_rate,
        core_models.swift_f0.is_some(),
        core_models.cv_fp16.is_some()
    );

    let t_load = Instant::now();
    let mut neural =
        NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::SwiftF0, true)?;
    println!(
        "Loaded v4 sessions in {:.1} ms | Active EP: {} | CV Precision: {}",
        t_load.elapsed().as_secs_f32() * 1000.0,
        neural.active_ep(),
        neural.cv_precision()
    );

    if !neural.active_ep().contains("CUDA") {
        return Err(format!(
            "Expected CUDAExecutionProvider, got {}",
            neural.active_ep()
        ));
    }

    let _ = neural.warmup(4960, F0Engine::SwiftF0)?;

    // 1. VTSP v4 + FP16 + SwiftF0 + RNNoise across 120ms, 80ms, and 60ms chunks (all with EXTRA=640!)
    let (v120_cv, v120_f0ms, v120_front, v120_rvc, v120_wall, out_120, f0_120, rf_120) =
        run_vtsp_streaming_bench(&mut neural, F0Engine::SwiftF0, 120, 640, 25, 8)?;
    let out_chunk_120 = ((neural.model_sample_rate() as usize * 120) / 1000).max(256);
    let seam_120 = max_chunk_seam_jump(&out_120, out_chunk_120);
    let rms_120 = (out_120.iter().map(|&x| x * x).sum::<f32>() / out_120.len() as f32).sqrt();
    let rtf_120 = v120_wall / 120.0;
    println!(
        "VTSP v4 SwiftF0 (8x120ms, EXTRA=640, RVC={rf_120}f): CV={v120_cv:.2} ms | SwiftF0={v120_f0ms:.2} ms | Front={v120_front:.2} ms | RVC={v120_rvc:.2} ms | Wall={v120_wall:.2} ms | RTF={rtf_120:.3} | SeamMaxJump={seam_120:.4} | F0={f0_120:.1} Hz | RMS={rms_120:.4}"
    );

    let (v80_cv, v80_f0ms, v80_front, v80_rvc, v80_wall, out_80, f0_80, rf_80) =
        run_vtsp_streaming_bench(&mut neural, F0Engine::SwiftF0, 80, 640, 20, 8)?;
    let out_chunk_80 = ((neural.model_sample_rate() as usize * 80) / 1000).max(256);
    let seam_80 = max_chunk_seam_jump(&out_80, out_chunk_80);
    let rms_80 = (out_80.iter().map(|&x| x * x).sum::<f32>() / out_80.len() as f32).sqrt();
    let rtf_80 = v80_wall / 80.0;
    println!(
        "VTSP v4 SwiftF0 (8x80ms, EXTRA=640, RVC={rf_80}f): CV={v80_cv:.2} ms | SwiftF0={v80_f0ms:.2} ms | Front={v80_front:.2} ms | RVC={v80_rvc:.2} ms | Wall={v80_wall:.2} ms | RTF={rtf_80:.3} | SeamMaxJump={seam_80:.4} | F0={f0_80:.1} Hz | RMS={rms_80:.4}"
    );

    let (v60_cv, v60_f0ms, v60_front, v60_rvc, v60_wall, out_60, f0_60, rf_60) =
        run_vtsp_streaming_bench(&mut neural, F0Engine::SwiftF0, 60, 640, 15, 8)?;
    let out_chunk_60 = ((neural.model_sample_rate() as usize * 60) / 1000).max(256);
    let seam_60 = max_chunk_seam_jump(&out_60, out_chunk_60);
    let rms_60 = (out_60.iter().map(|&x| x * x).sum::<f32>() / out_60.len() as f32).sqrt();
    let rtf_60 = v60_wall / 60.0;
    println!(
        "VTSP v4 SwiftF0 (8x60ms, EXTRA=640, RVC={rf_60}f): CV={v60_cv:.2} ms | SwiftF0={v60_f0ms:.2} ms | Front={v60_front:.2} ms | RVC={v60_rvc:.2} ms | Wall={v60_wall:.2} ms | RTF={rtf_60:.3} | SeamMaxJump={seam_60:.4} | F0={f0_60:.1} Hz | RMS={rms_60:.4}"
    );

    // 2. Lazy RMVPE load + comparison (VTSP 8x80ms vs Monolithic 920ms)
    let _ = neural.warmup(4960, F0Engine::Rmvpe)?;
    let (rm80_cv, rm80_f0ms, rm80_front, rm80_rvc, rm80_wall, _out_rm80, f0_rm80, rf_rm80) =
        run_vtsp_streaming_bench(&mut neural, F0Engine::Rmvpe, 80, 640, 20, 8)?;
    println!(
        "VTSP v4 RMVPE (8x80ms, EXTRA=640, RVC={rf_rm80}f): CV={rm80_cv:.2} ms | RMVPE={rm80_f0ms:.2} ms | Front={rm80_front:.2} ms | RVC={rm80_rvc:.2} ms | Wall={rm80_wall:.2} ms | F0={f0_rm80:.1} Hz"
    );

    let sig_920 = generate_harmonic_voice_test(16000, 0.92, 220.0);
    let aligned_920 = ((sig_920.len() + 319) / 320) * 320;
    let mut sig_920_pad = sig_920;
    sig_920_pad.resize(aligned_920, 0.0);
    let mut mu_front = 0.0f32;
    let mut mu_rvc = 0.0f32;
    let mut mu_wall = 0.0f32;
    for _ in 0..4 {
        let t = Instant::now();
        let res = neural.infer(&sig_920_pad, 0.0, 0.0, 0.03, true, F0Engine::Rmvpe, true)?;
        mu_wall += t.elapsed().as_secs_f32() * 1000.0;
        mu_front += res.front_ms;
        mu_rvc += res.rvc_ms;
    }
    println!(
        "Monolithic RMVPE (920ms win): Front={:.2} ms | RVC={:.2} ms | Wall={:.2} ms",
        mu_front / 4.0,
        mu_rvc / 4.0,
        mu_wall / 4.0
    );

    if f0_120 < 215.0 || f0_120 > 225.0 {
        return Err(format!("SwiftF0 120ms F0 out of 215..225 Hz: {f0_120:.2} Hz"));
    }
    if f0_rm80 < 215.0 || f0_rm80 > 225.0 {
        return Err(format!("RMVPE 80ms F0 out of 215..225 Hz: {f0_rm80:.2} Hz"));
    }
    if out_120.iter().any(|x| !x.is_finite()) || rms_120 <= 0.005 || rms_80 <= 0.005 || rms_60 <= 0.005 {
        return Err(format!(
            "Invalid audio RMS: 120ms={rms_120:.4} 80ms={rms_80:.4} 60ms={rms_60:.4}"
        ));
    }
    if seam_120 >= 0.25 || seam_80 >= 0.25 || seam_60 >= 0.25 {
        return Err(format!(
            "High seam discontinuity: 120ms={seam_120:.4}, 80ms={seam_80:.4}, 60ms={seam_60:.4}"
        ));
    }
    if rtf_80 >= 0.65 || rtf_60 >= 0.85 {
        return Err(format!(
            "VTSP v4 RTF target exceeded: RTF(80ms)={rtf_80:.3}, RTF(60ms)={rtf_60:.3}"
        ));
    }

    // Studio Whisper Capture Test (-34 dBFS quiet speech @ 220 Hz)
    let (_w_cv, _w_f0ms, _w_front, _w_rvc, w_wall, out_whisper, f0_whisper, _w_rf) =
        run_vtsp_streaming_bench_amp(&mut neural, F0Engine::SwiftF0, 80, 640, 20, 6, 0.02)?;
    let whisper_rms =
        (out_whisper.iter().map(|&x| x * x).sum::<f32>() / out_whisper.len() as f32).sqrt();
    let whisper_seam = max_chunk_seam_jump(&out_whisper, out_chunk_80);
    println!(
        "Whisper Capture (-34 dBFS, 80ms): F0={f0_whisper:.1} Hz | Wall={w_wall:.2} ms | SeamMaxJump={whisper_seam:.4} | OutRMS={whisper_rms:.4}"
    );
    if f0_whisper < 215.0 || f0_whisper > 225.0 || whisper_rms <= 0.005 {
        return Err(format!(
            "Whisper capture failed: F0={f0_whisper:.1} Hz OutRMS={whisper_rms:.4}"
        ));
    }

    // 3. Formant Shift (+2.0 st)
    let sig_480 = generate_harmonic_voice_test(16000, 0.48, 220.0);
    let fmt_res = neural.infer(&sig_480, 0.0, 2.0, 0.03, true, F0Engine::SwiftF0, true)?;
    if fmt_res.audio.is_empty() || fmt_res.audio.iter().any(|x| !x.is_finite()) {
        return Err("Formant Shift (+2.0 st) produced empty or non-finite audio".to_string());
    }
    let fmt_rms =
        (fmt_res.audio.iter().map(|&x| x * x).sum::<f32>() / fmt_res.audio.len() as f32).sqrt();
    if fmt_rms <= 0.005 {
        return Err(format!("Formant Shift (+2.0 st) RMS too low: {fmt_rms:.6}"));
    }
    println!(
        "Formant Shift (+2.0 st): EffSR={} Hz | OutLen={} | RMS={fmt_rms:.4}",
        fmt_res.model_sr,
        fmt_res.audio.len()
    );

    // 4. LRU Hot-Swap
    if let Some(alt_model) = model_list.iter().find(|m| m.id != model.id) {
        let t_cold = Instant::now();
        let hit1 = neural.load_rvc_model(alt_model)?;
        let cold_ms = t_cold.elapsed().as_secs_f32() * 1000.0;

        let t_hot = Instant::now();
        let hit2 = neural.load_rvc_model(&model)?;
        let hot_ms = t_hot.elapsed().as_secs_f32() * 1000.0;
        println!(
            "LRU Hot-Swap: {} load={cold_ms:.2} ms (hit={hit1}) -> {} switch={hot_ms:.3} ms (hit={hit2})",
            alt_model.name, model.name
        );
        if !hit2 || hot_ms >= 5.0 {
            return Err(format!(
                "Expected LRU cache hit < 5ms for {}, got hit={hit2} ({hot_ms:.3} ms)",
                model.name
            ));
        }
    }

    let out_wav_path = if let Ok(models_root) = models::locate_models_root() {
        models_root
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."))
            .join("benchmark_out.wav")
    } else {
        PathBuf::from("benchmark_out.wav")
    };

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: model.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&out_wav_path, spec)
        .map_err(|e| format!("Failed to create {}: {e}", out_wav_path.display()))?;
    for &sample in &out_80 {
        let s16 = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer
            .write_sample(s16)
            .map_err(|e| format!("Failed to write WAV sample: {e}"))?;
    }
    writer
        .finalize()
        .map_err(|e| format!("Failed to finalize WAV: {e}"))?;

    println!("Saved VTSP v4 continuous output: {}", out_wav_path.display());
    Ok(())
}

fn run_reprocess_analysis() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let cfg = AppConfig::load();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id == cfg.selected_model)
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for analysis reprocessing".to_string())?;

    let f0_engine = F0Engine::from_str_name(&cfg.f0_method);
    let mut neural = NeuralEngine::new(
        &ort_dll,
        &core_models,
        &model,
        f0_engine,
        cfg.fp16_enabled,
    )?;
    let _ = neural.warmup(4960, f0_engine);

    let wav_path = std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\analysis_raw.wav");
    let out_dir = engine::reprocess_analysis_wav(wav_path, &cfg, &mut neural)?;
    println!(
        "Calibrated analysis saved in {}: analysis_calibrated_converted.wav + analysis_calibrated_report.json",
        out_dir.display()
    );
    Ok(())
}

fn render_single_shot_30s(
    neural: &mut NeuralEngine,
    audio_16k: &[f32],
    split_16k: usize,
    pitch_shift: f32,
    f0_engine: F0Engine,
    f0_threshold: f32,
    f0_median_filter: bool,
    clean_f0: bool,
) -> Result<(Vec<f32>, u32, usize, f32, f32), String> {
    let t0 = Instant::now();
    let s1_len = ((split_16k.min(audio_16k.len()) / 320) * 320).max(640);
    let h1 = &audio_16k[..s1_len];
    let (a1, sr, v1, f1) = neural.infer_single_shot(
        h1,
        pitch_shift,
        f0_engine,
        f0_threshold,
        f0_median_filter,
        clean_f0,
    )?;

    let rem = &audio_16k[s1_len..];
    let s2_len = (rem.len() / 320) * 320;
    let mut out = a1;
    let mut total_voiced = v1;
    let mut f_mean = f1;
    if s2_len >= 640 {
        let h2 = &rem[..s2_len];
        let (a2, _sr2, v2, f2) = neural.infer_single_shot(
            h2,
            pitch_shift,
            f0_engine,
            f0_threshold,
            f0_median_filter,
            clean_f0,
        )?;
        let fade = ((sr as usize) / 100).min(out.len()).min(a2.len());
        let start = out.len() - fade;
        for i in 0..fade {
            let t = i as f32 / fade.max(1) as f32;
            out[start + i] = out[start + i] * (1.0 - t) + a2[i] * t;
        }
        out.extend_from_slice(&a2[fade..]);
        if v1 + v2 > 0 {
            f_mean = (f1 * v1 as f32 + f2 * v2 as f32) / (v1 + v2) as f32;
        }
        total_voiced += v2;
    }
    let wall_ms = t0.elapsed().as_secs_f32() * 1000.0;
    Ok((out, sr, total_voiced, f_mean, wall_ms))
}

fn run_ablation() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let base_cfg = AppConfig::load();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id == base_cfg.selected_model)
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for ablation".to_string())?;

    let wav_path =
        std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\analysis_raw.wav");
    let (raw_audio, raw_sr) = engine::read_wav_mono(wav_path)?;
    let out_dir = std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\ablation");
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    let resamp_16k = SincResampler::new(raw_sr, 16000);
    let mut audio_16k = resamp_16k.resample(&raw_audio);
    let aligned_total = (audio_16k.len() / 320) * 320;
    audio_16k.truncate(aligned_total);

    // Pick quietest 20ms frame between 13s and 17s so two-part single-shot splits cleanly in pause
    let search_lo = (16000 * 13).min(audio_16k.len());
    let search_hi = (16000 * 17).min(audio_16k.len());
    let mut split_16k = (16000 * 15).min(audio_16k.len());
    let mut best_sq = f32::INFINITY;
    let mut pos = (search_lo / 320) * 320;
    while pos + 320 <= search_hi {
        let sq: f32 = audio_16k[pos..pos + 320].iter().map(|&x| x * x).sum();
        if sq < best_sq {
            best_sq = sq;
            split_16k = pos;
        }
        pos += 320;
    }

    let mut log = String::new();
    let mut push_line = |s: String| {
        println!("{s}");
        log.push_str(&s);
        log.push('\n');
    };

    push_line(format!(
        "=== VoiceThing Studio 7-Way Ablation | model={} ({} Hz) | raw={:.2}s ({} Hz) | split={:.2}s ===",
        model.name,
        model.sample_rate,
        raw_audio.len() as f32 / raw_sr as f32,
        raw_sr,
        split_16k as f32 / 16000.0
    ));

    let mut neural_fp32 = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, false)?;
    let _ = neural_fp32.warmup(4960, F0Engine::Rmvpe);
    let mut neural_fp16 = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, true)?;
    let _ = neural_fp16.warmup(4960, F0Engine::Rmvpe);

    // 1. ContentVec FP32 vs FP16 tensor check on first 10s
    let diag_len = (16000 * 10).min(audio_16k.len());
    let cv32 = neural_fp32.run_cv_only(&audio_16k[..diag_len])?;
    let cv16 = neural_fp16.run_cv_only(&audio_16k[..diag_len])?;
    let s32 = cv32.as_slice().unwrap_or(&[]);
    let s16 = cv16.as_slice().unwrap_or(&[]);
    let n_elem = s32.len().min(s16.len()).max(1);

    let stats_of = |arr: &[f32]| -> (f32, f32, f32, f32, usize) {
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut bad = 0usize;
        for &v in arr {
            if !v.is_finite() {
                bad += 1;
                continue;
            }
            sum += v as f64;
            sq += (v as f64) * (v as f64);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let cnt = (arr.len() - bad).max(1) as f64;
        let mean = (sum / cnt) as f32;
        let var = (sq / cnt - (sum / cnt).powi(2)).max(0.0);
        (mean, var.sqrt() as f32, min_v, max_v, bad)
    };
    let (m32, std32, min32, max32, bad32) = stats_of(s32);
    let (m16, std16, min16, max16, bad16) = stats_of(s16);

    let mut dot = 0.0f64;
    let mut n32 = 0.0f64;
    let mut n16 = 0.0f64;
    let mut mae = 0.0f64;
    let mut max_err = 0.0f32;
    for i in 0..n_elem {
        let a = s32[i];
        let b = s16[i];
        if a.is_finite() && b.is_finite() {
            dot += (a as f64) * (b as f64);
            n32 += (a as f64) * (a as f64);
            n16 += (b as f64) * (b as f64);
            let d = (a - b).abs();
            mae += d as f64;
            if d > max_err {
                max_err = d;
            }
        }
    }
    let cos_sim = dot / ((n32.sqrt() * n16.sqrt()).max(1e-12));
    push_line(format!(
        "CV FP32 {:?}: mean={m32:.5} std={std32:.5} min={min32:.4} max={max32:.4} nonfinite={bad32}",
        cv32.shape()
    ));
    push_line(format!(
        "CV FP16 {:?}: mean={m16:.5} std={std16:.5} min={min16:.4} max={max16:.4} nonfinite={bad16}",
        cv16.shape()
    ));
    push_line(format!(
        "CV FP32 vs FP16 diff: cosine_sim={cos_sim:.6} | MAE={:.6} | max_abs_err={max_err:.5}",
        mae / n_elem as f64
    ));

    // 2. Single-shot offline runs
    let pitch = 12.0f32;
    let (w01, sr01, v01, f01, ms01) = render_single_shot_30s(
        &mut neural_fp32,
        &audio_16k,
        split_16k,
        pitch,
        F0Engine::Rmvpe,
        0.03,
        false,
        false,
    )?;
    engine::write_wav_f32_mono(&out_dir.join("01_offline_fp32_rmvpe_rawf0.wav"), sr01, &w01)?;
    push_line(format!(
        "01_offline_fp32_rmvpe_rawf0: voiced_frames={v01} | mean_f0={f01:.2} Hz | rms={:.2} dBFS | wall={ms01:.1} ms",
        dsp::rms_dbfs(&w01)
    ));

    let (w02, sr02, v02, f02, ms02) = render_single_shot_30s(
        &mut neural_fp32,
        &audio_16k,
        split_16k,
        pitch,
        F0Engine::Rmvpe,
        0.03,
        true,
        true,
    )?;
    engine::write_wav_f32_mono(&out_dir.join("02_offline_fp32_rmvpe_median7.wav"), sr02, &w02)?;
    push_line(format!(
        "02_offline_fp32_rmvpe_median7: voiced_frames={v02} | mean_f0={f02:.2} Hz | rms={:.2} dBFS | wall={ms02:.1} ms",
        dsp::rms_dbfs(&w02)
    ));

    let (w03, sr03, v03, f03, ms03) = render_single_shot_30s(
        &mut neural_fp16,
        &audio_16k,
        split_16k,
        pitch,
        F0Engine::Rmvpe,
        0.03,
        false,
        false,
    )?;
    engine::write_wav_f32_mono(&out_dir.join("03_offline_fp16_rmvpe_rawf0.wav"), sr03, &w03)?;
    push_line(format!(
        "03_offline_fp16_rmvpe_rawf0: voiced_frames={v03} | mean_f0={f03:.2} Hz | rms={:.2} dBFS | wall={ms03:.1} ms",
        dsp::rms_dbfs(&w03)
    ));

    let (w04, sr04, v04, f04, ms04) = render_single_shot_30s(
        &mut neural_fp32,
        &audio_16k,
        split_16k,
        pitch,
        F0Engine::SwiftF0,
        0.03,
        false,
        false,
    )?;
    engine::write_wav_f32_mono(&out_dir.join("04_offline_fp32_swiftf0_rawf0.wav"), sr04, &w04)?;
    push_line(format!(
        "04_offline_fp32_swiftf0_rawf0: voiced_frames={v04} | mean_f0={f04:.2} Hz | rms={:.2} dBFS | wall={ms04:.1} ms",
        dsp::rms_dbfs(&w04)
    ));

    // 3. Streaming ablation runs
    let mut clean_cfg = base_cfg.clone();
    clean_cfg.vtsp_enabled = false;
    clean_cfg.f0_method = "rmvpe".to_string();
    clean_cfg.fp16_enabled = false;
    clean_cfg.denoiser_enabled = false;
    clean_cfg.input_agc = false;
    clean_cfg.vocal_comp = false;
    clean_cfg.deesser_enabled = false;
    clean_cfg.clarity_db = 0.0;
    clean_cfg.consonant_protect = 0.0;
    clean_cfg.f0_median_filter = false;
    clean_cfg.noise_gate_db = -65.0;
    clean_cfg.rms_mix_rate = 0.25;
    clean_cfg.chunk_ms = 120;
    clean_cfg.extra_ms = 640;
    clean_cfg.crossfade_ms = 25;
    clean_cfg.pitch_shift = 12.0;
    clean_cfg.output_gain = 1.25;

    let t05 = Instant::now();
    let (rms05, vc05, tc05, f05) = engine::export_ab_analysis_to_dir(
        &raw_audio,
        raw_sr,
        &clean_cfg,
        &mut neural_fp32,
        out_dir,
        "05_mono_stream_fp32_rmvpe_clean",
    )?;
    push_line(format!(
        "05_mono_stream_fp32_rmvpe_clean: voiced_chunks={vc05}/{tc05} | mean_f0={f05:.2} Hz | rms={rms05:.2} dBFS | wall={:.1} ms ({:.2} ms/chunk)",
        t05.elapsed().as_secs_f32() * 1000.0,
        t05.elapsed().as_secs_f32() * 1000.0 / tc05.max(1) as f32
    ));

    clean_cfg.vtsp_enabled = true;
    let t06 = Instant::now();
    let (rms06, vc06, tc06, f06) = engine::export_ab_analysis_to_dir(
        &raw_audio,
        raw_sr,
        &clean_cfg,
        &mut neural_fp32,
        out_dir,
        "06_vtsp_fp32_rmvpe_clean",
    )?;
    push_line(format!(
        "06_vtsp_fp32_rmvpe_clean: voiced_chunks={vc06}/{tc06} | mean_f0={f06:.2} Hz | rms={rms06:.2} dBFS | wall={:.1} ms ({:.2} ms/chunk)",
        t06.elapsed().as_secs_f32() * 1000.0,
        t06.elapsed().as_secs_f32() * 1000.0 / tc06.max(1) as f32
    ));

    drop(neural_fp32);
    drop(neural_fp16);

    let cur_f0 = F0Engine::from_str_name(&base_cfg.f0_method);
    let mut neural_cur = NeuralEngine::new(
        &ort_dll,
        &core_models,
        &model,
        cur_f0,
        base_cfg.fp16_enabled,
    )?;
    let _ = neural_cur.warmup(4960, cur_f0);
    let t07 = Instant::now();
    let (rms07, vc07, tc07, f07) = engine::export_ab_analysis_to_dir(
        &raw_audio,
        raw_sr,
        &base_cfg,
        &mut neural_cur,
        out_dir,
        "07_current_app_config",
    )?;
    push_line(format!(
        "07_current_app_config: voiced_chunks={vc07}/{tc07} | mean_f0={f07:.2} Hz | rms={rms07:.2} dBFS | wall={:.1} ms ({:.2} ms/chunk)",
        t07.elapsed().as_secs_f32() * 1000.0,
        t07.elapsed().as_secs_f32() * 1000.0 / tc07.max(1) as f32
    ));

    std::fs::write(out_dir.join("summary.txt"), &log)
        .map_err(|e| format!("Failed to write summary.txt: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_custom_stream_test(
    raw_audio: &[f32],
    raw_sr: u32,
    neural: &mut NeuralEngine,
    chunk_ms: u32,
    extra_ms: u32,
    fade_ms: u32,
    search_ms: u32,
    lookahead_ms: u32,
    use_reflect: bool,
) -> Result<(Vec<f32>, f32, usize), String> {
    let out_sr = raw_sr.max(8000);
    let chunk_raw_len = ((raw_sr as usize * chunk_ms as usize) / 1000).max(256);
    let out_chunk_len = ((out_sr as usize * chunk_ms as usize) / 1000).max(256);
    let mut resampler_in_16k = StreamingSincResampler::new(raw_sr, 16000);
    let mut resampler_out = SincResampler::new(neural.model_sample_rate(), out_sr);
    let mut sola = SolaCrossfader::new(
        ((out_sr as usize * fade_ms as usize) / 1000).max(16),
        (out_sr as usize * search_ms as usize) / 1000,
    );

    let reflect_16k = if use_reflect { 160usize } else { 0usize };
    let raw_win = 16 * (extra_ms + search_ms + fade_ms + chunk_ms + lookahead_ms) as usize
        + reflect_16k;
    let win_16k = ((raw_win + 319) / 320) * 320;
    let hist_cap = win_16k.saturating_sub(reflect_16k);
    let mut ctx_16k: VecDeque<f32> = VecDeque::with_capacity(hist_cap + 1600);

    let mut out = Vec::with_capacity(raw_audio.len() + out_chunk_len);
    let t_all = Instant::now();
    let mut chunks = 0usize;

    for chunk in raw_audio.chunks(chunk_raw_len) {
        chunks += 1;
        let mut raw_chunk = chunk.to_vec();
        if raw_chunk.len() < chunk_raw_len {
            raw_chunk.resize(chunk_raw_len, 0.0);
        }
        let chunk_16k = resampler_in_16k.process(&raw_chunk);
        for s in chunk_16k {
            ctx_16k.push_back(s);
        }
        while ctx_16k.len() > hist_cap {
            ctx_16k.pop_front();
        }

        let mut input_16k = vec![0.0f32; win_16k];
        let hist_end = win_16k - reflect_16k;
        let start_pad = hist_end.saturating_sub(ctx_16k.len());
        for (i, &v) in ctx_16k.iter().enumerate() {
            input_16k[start_pad + i] = v;
        }
        let ctx_len = ctx_16k.len();
        if use_reflect && ctx_len > 0 && reflect_16k > 0 {
            let denom = (reflect_16k.saturating_sub(1)).max(1) as f32;
            for j in 0..reflect_16k {
                let back = j.min(ctx_len - 1);
                let src_idx = ctx_len - 1 - back;
                let taper = 1.0 - 0.8 * (j as f32 / denom);
                input_16k[hist_end + j] = ctx_16k[src_idx] * taper;
            }
        }

        let (audio, model_sr, _vc, _mf0) = neural.infer_single_shot(
            &input_16k,
            12.0,
            F0Engine::Rmvpe,
            0.03,
            false,
            false,
        )?;
        let trim_m = ((model_sr as usize * lookahead_ms as usize) / 1000).min(audio.len() / 2);
        let valid_end = audio.len().saturating_sub(trim_m);
        let need_m = ((model_sr as usize * (chunk_ms + fade_ms + search_ms) as usize) / 1000)
            .max(256);
        let tail_start = valid_end.saturating_sub(need_m);
        let active_m = &audio[tail_start..valid_end];

        if !resampler_out.matches(model_sr, out_sr) {
            resampler_out = SincResampler::new(model_sr, out_sr);
        }
        let cand_out = resampler_out.resample(active_m);
        let mut stitched = sola.process(&cand_out, out_chunk_len);
        for s in stitched.iter_mut() {
            *s *= 1.25;
        }
        dsp::soft_limit_in_place(&mut stitched);
        out.extend_from_slice(&stitched);
    }

    let la_samples = ((raw_sr as usize * lookahead_ms as usize) / 1000).min(out.len());
    let shifted: Vec<f32> = out[la_samples..].to_vec();
    let mut final_out = shifted;
    final_out.truncate(raw_audio.len());
    let avg_ms = t_all.elapsed().as_secs_f32() * 1000.0 / chunks.max(1) as f32;
    Ok((final_out, avg_ms, chunks))
}

fn run_ablation2() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let base_cfg = AppConfig::load();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id == base_cfg.selected_model)
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for ablation2".to_string())?;

    let wav_path =
        std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\analysis_raw.wav");
    let (raw_audio, raw_sr) = engine::read_wav_mono(wav_path)?;
    let out_dir = std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\ablation2");
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    let mut neural = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, true)?;
    let _ = neural.warmup(4960, F0Engine::Rmvpe);

    let variants: &[(&str, u32, u32, u32, u32, u32, bool)] = &[
        ("A_nogate_norms_reflect_la10_fade25", 120, 640, 25, 16, 10, true),
        ("B_no_reflect_la10_fade25", 120, 640, 25, 16, 10, false),
        ("C_no_reflect_la60_fade25", 120, 640, 25, 16, 60, false),
        ("D_no_reflect_la100_fade10", 120, 640, 10, 10, 100, false),
        ("E_lowlat_chunk80_la60_fade10", 80, 640, 10, 10, 60, false),
    ];

    let mut log = format!(
        "=== VoiceThing Studio Phase 2 Micro-Ablation | model={} ({} Hz) | RMVPE + CV-FP16 ===\n",
        model.name, model.sample_rate
    );
    for &(name, chunk_ms, extra_ms, fade_ms, search_ms, la_ms, use_reflect) in variants {
        let (wav, avg_ms, n_chunks) = run_custom_stream_test(
            &raw_audio,
            raw_sr,
            &mut neural,
            chunk_ms,
            extra_ms,
            fade_ms,
            search_ms,
            la_ms,
            use_reflect,
        )?;
        engine::write_wav_f32_mono(&out_dir.join(format!("{name}.wav")), raw_sr, &wav)?;
        let line = format!(
            "{name}: chunks={n_chunks} | avg={avg_ms:.2} ms/chunk | rms={:.2} dBFS",
            dsp::rms_dbfs(&wav)
        );
        println!("{line}");
        log.push_str(&line);
        log.push('\n');
    }

    std::fs::write(out_dir.join("summary.txt"), &log)
        .map_err(|e| format!("Failed to write summary.txt: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_stream_v3(
    raw_audio: &[f32],
    raw_sr: u32,
    neural: &mut NeuralEngine,
    chunk_ms: u32,
    extra_ms: u32,
    fade_ms: u32,
    search_ms: u32,
    lookahead_ms: u32,
    anchor_rms: f32,
) -> Result<(Vec<f32>, f32, usize), String> {
    let out_sr = raw_sr.max(8000);
    let chunk_raw_len = ((raw_sr as usize * chunk_ms as usize) / 1000).max(256);
    let out_chunk_len = ((out_sr as usize * chunk_ms as usize) / 1000).max(256);
    let mut resampler_in_16k = StreamingSincResampler::new(raw_sr, 16000);
    let mut resampler_out = SincResampler::new(neural.model_sample_rate(), out_sr);
    let mut sola = SolaCrossfader::new(
        ((out_sr as usize * fade_ms as usize) / 1000).max(16),
        (out_sr as usize * search_ms as usize) / 1000,
    );

    let raw_win = 16 * (extra_ms + search_ms + fade_ms + chunk_ms + lookahead_ms) as usize;
    let win_16k = ((raw_win + 5119) / 5120) * 5120;
    let mut ctx_16k: VecDeque<f32> = VecDeque::with_capacity(win_16k + 1600);

    let mut out = Vec::with_capacity(raw_audio.len() + out_chunk_len);
    let t_all = Instant::now();
    let mut chunks = 0usize;

    for chunk in raw_audio.chunks(chunk_raw_len) {
        chunks += 1;
        let mut raw_chunk = chunk.to_vec();
        if raw_chunk.len() < chunk_raw_len {
            raw_chunk.resize(chunk_raw_len, 0.0);
        }
        let chunk_16k = resampler_in_16k.process(&raw_chunk);
        for s in chunk_16k {
            ctx_16k.push_back(s);
        }
        while ctx_16k.len() > win_16k {
            ctx_16k.pop_front();
        }

        let mut input_16k = vec![0.0f32; win_16k];
        let start_pad = win_16k.saturating_sub(ctx_16k.len());
        for (i, &v) in ctx_16k.iter().enumerate() {
            input_16k[start_pad + i] = v;
        }

        if anchor_rms > 0.0 {
            let speech_sq: f32 = input_16k[320..].iter().map(|&x| x * x).sum();
            let target_total_sq = anchor_rms * anchor_rms * win_16k as f32;
            if target_total_sq > speech_sq {
                let need_pilot_sq = target_total_sq - speech_sq;
                let pilot_rms = (need_pilot_sq / 320.0).sqrt();
                let amp = (pilot_rms * std::f32::consts::SQRT_2).min(0.85);
                for j in 0..320 {
                    // Integer cycles of 4000 Hz over 320 samples @ 16 kHz -> exact zero mean
                    input_16k[j] += amp * (2.0 * std::f32::consts::PI * 80.0 * j as f32 / 320.0).sin();
                }
            }
        }

        let (audio, model_sr, _vc, _mf0) = neural.infer_single_shot(
            &input_16k,
            12.0,
            F0Engine::Rmvpe,
            0.03,
            false,
            false,
        )?;
        let trim_m = ((model_sr as usize * lookahead_ms as usize) / 1000).min(audio.len() / 2);
        let valid_end = audio.len().saturating_sub(trim_m);
        let need_m = ((model_sr as usize * (chunk_ms + fade_ms + search_ms) as usize) / 1000)
            .max(256);
        let tail_start = valid_end.saturating_sub(need_m);
        let active_m = &audio[tail_start..valid_end];

        if !resampler_out.matches(model_sr, out_sr) {
            resampler_out = SincResampler::new(model_sr, out_sr);
        }
        let cand_out = resampler_out.resample(active_m);
        let mut stitched = sola.process(&cand_out, out_chunk_len);
        for s in stitched.iter_mut() {
            *s *= 1.25;
        }
        dsp::soft_limit_in_place(&mut stitched);
        out.extend_from_slice(&stitched);
    }

    let la_samples = ((raw_sr as usize * lookahead_ms as usize) / 1000).min(out.len());
    let mut final_out = out[la_samples..].to_vec();
    final_out.truncate(raw_audio.len());
    let avg_ms = t_all.elapsed().as_secs_f32() * 1000.0 / chunks.max(1) as f32;
    Ok((final_out, avg_ms, chunks))
}

fn run_ablation3() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let base_cfg = AppConfig::load();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id == base_cfg.selected_model)
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for ablation3".to_string())?;

    let wav_path =
        std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\analysis_raw.wav");
    let (raw_audio, raw_sr) = engine::read_wav_mono(wav_path)?;
    let out_dir = std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\ablation3");
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    let mut neural = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, true)?;
    let _ = neural.warmup(4960, F0Engine::Rmvpe);

    let mut log = format!(
        "=== VoiceThing Studio Phase 3 Ablation | model={} ({} Hz) | RMVPE + CV-FP16 ===\n",
        model.name, model.sample_rate
    );
    let mut push = |line: String| {
        println!("{line}");
        log.push_str(&line);
        log.push('\n');
    };

    // Test 0: ContentVec LayerNorm scale-invariance check on a 2.0s voiced segment
    let resamp_16k = SincResampler::new(raw_sr, 16000);
    let mut full_16k = resamp_16k.resample(&raw_audio);
    full_16k.truncate((full_16k.len() / 320) * 320);

    let seg_start = (16000 * 1).min(full_16k.len().saturating_sub(32000));
    let seg_full = &full_16k[seg_start..seg_start + 32000];
    let seg_quiet: Vec<f32> = seg_full.iter().map(|&x| x * 0.05).collect();
    let cv_full = neural.run_cv_only(seg_full)?;
    let cv_quiet = neural.run_cv_only(&seg_quiet)?;
    let a = cv_full.as_slice().unwrap_or(&[]);
    let b = cv_quiet.as_slice().unwrap_or(&[]);
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut mae = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        dot += (va as f64) * (vb as f64);
        na += (va as f64) * (va as f64);
        nb += (vb as f64) * (vb as f64);
        mae += (va - vb).abs() as f64;
    }
    let cos_scale = dot / ((na.sqrt() * nb.sqrt()).max(1e-12));
    push(format!(
        "CV Scale-Invariance (1.0x vs 0.05x): cosine_sim={cos_scale:.6} | MAE={:.6}",
        mae / a.len().max(1) as f64
    ));

    // Find quietest pause near 13..17s for clean single-shot reference
    let mut split_16k = (16000 * 15).min(full_16k.len());
    let mut best_sq = f32::INFINITY;
    let mut pos = ((16000 * 13).min(full_16k.len()) / 320) * 320;
    let hi = (16000 * 17).min(full_16k.len());
    while pos + 320 <= hi {
        let sq: f32 = full_16k[pos..pos + 320].iter().map(|&x| x * x).sum();
        if sq < best_sq {
            best_sq = sq;
            split_16k = pos;
        }
        pos += 320;
    }

    // X1: offline synthesized audio passed through SolaCrossfader (25ms fade, 16ms search) every 120ms
    let (ref_wav, ref_sr, _vc, _mf0, _ms) = render_single_shot_30s(
        &mut neural,
        &full_16k,
        split_16k,
        12.0,
        F0Engine::Rmvpe,
        0.03,
        false,
        false,
    )?;
    let chunk_ref = ((ref_sr as usize) * 120) / 1000; // 5760
    let need_ref = ((ref_sr as usize) * (120 + 25 + 16)) / 1000; // 7728
    let mut sola_x1 = SolaCrossfader::new((ref_sr as usize * 25) / 1000, (ref_sr as usize * 16) / 1000);
    let mut out_x1 = Vec::with_capacity(ref_wav.len());
    let mut p = 0usize;
    while p < ref_wav.len() {
        let mut slice = vec![0.0f32; need_ref];
        let avail = (ref_wav.len() - p).min(need_ref);
        slice[..avail].copy_from_slice(&ref_wav[p..p + avail]);
        let mut st = sola_x1.process(&slice, chunk_ref);
        for s in st.iter_mut() {
            *s *= 1.25;
        }
        dsp::soft_limit_in_place(&mut st);
        out_x1.extend_from_slice(&st);
        p += chunk_ref;
    }
    out_x1.truncate(ref_wav.len());
    engine::write_wav_f32_mono(&out_dir.join("X1_offline01_through_sola25_only.wav"), ref_sr, &out_x1)?;
    push(format!("X1_offline01_through_sola25_only: rms={:.2} dBFS", dsp::rms_dbfs(&out_x1)));

    // X2: raw audio passed through StreamingSincResampler(raw_sr -> 16k), then rendered single-shot offline
    let mut sres = StreamingSincResampler::new(raw_sr, 16000);
    let raw_chunk_n = ((raw_sr as usize) * 120) / 1000;
    let mut stream_16k = Vec::with_capacity(full_16k.len());
    for c in raw_audio.chunks(raw_chunk_n) {
        let mut rc = c.to_vec();
        if rc.len() < raw_chunk_n {
            rc.resize(raw_chunk_n, 0.0);
        }
        stream_16k.extend_from_slice(&sres.process(&rc));
    }
    stream_16k.truncate((stream_16k.len() / 320) * 320);
    let split_x2 = split_16k.min(stream_16k.len());
    let (mut out_x2, sr_x2, _v2, _f2, _m2) = render_single_shot_30s(
        &mut neural,
        &stream_16k,
        split_x2,
        12.0,
        F0Engine::Rmvpe,
        0.03,
        false,
        false,
    )?;
    for s in out_x2.iter_mut() {
        *s *= 1.25;
    }
    dsp::soft_limit_in_place(&mut out_x2);
    engine::write_wav_f32_mono(&out_dir.join("X2_streaming_resampler_into_offline01.wav"), sr_x2, &out_x2)?;
    push(format!("X2_streaming_resampler_into_offline01: rms={:.2} dBFS", dsp::rms_dbfs(&out_x2)));

    // X3, X4, X5: Streaming context & anchor tests with 5120-aligned windows
    let stream_variants: &[(&str, u32, u32, u32, u32, u32, f32)] = &[
        ("X3_stream_win2880ms_chunk120_la60_sola10", 120, 2560, 10, 10, 60, 0.0),
        ("X4_stream_win960ms_anchored009_chunk120_la60_sola10", 120, 640, 10, 10, 60, 0.09),
        ("X5_stream_chunk240_win1920ms_anchored009_la60_sola10", 240, 1500, 10, 10, 60, 0.09),
    ];
    for &(name, chunk_ms, extra_ms, fade_ms, search_ms, la_ms, anchor) in stream_variants {
        let (wav, avg_ms, n_chunks) = run_stream_v3(
            &raw_audio,
            raw_sr,
            &mut neural,
            chunk_ms,
            extra_ms,
            fade_ms,
            search_ms,
            la_ms,
            anchor,
        )?;
        engine::write_wav_f32_mono(&out_dir.join(format!("{name}.wav")), raw_sr, &wav)?;
        push(format!(
            "{name}: chunks={n_chunks} | avg={avg_ms:.2} ms/chunk | rms={:.2} dBFS",
            dsp::rms_dbfs(&wav)
        ));
    }

    std::fs::write(out_dir.join("summary.txt"), &log)
        .map_err(|e| format!("Failed to write summary.txt: {e}"))?;
    Ok(())
}

fn run_verify_presets() -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let base_cfg = AppConfig::load();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id == base_cfg.selected_model)
        .or_else(|| model_list.first())
        .cloned()
        .ok_or_else(|| "No RVC models found for verify-presets".to_string())?;

    let wav_path =
        std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\analysis_raw.wav");
    let (raw_audio, raw_sr) = engine::read_wav_mono(wav_path)?;
    let out_dir = std::path::Path::new(r"c:\Users\maria\Desktop\Voicething\analysis\presets");
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create {}: {e}", out_dir.display()))?;

    let mut neural = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, true)?;
    let _ = neural.warmup(4960, F0Engine::Rmvpe);
    let _ = neural.ensure_swift_loaded();
    let _ = neural.warmup(3072, F0Engine::SwiftF0);

    let clip_dur = raw_audio.len() as f32 / raw_sr.max(1) as f32;
    let mut log = format!(
        "=== VoiceThing Studio v5.0 Speed-Quality Presets | model={} ({} Hz) | raw={:.2}s ===\n",
        model.name, model.sample_rate, clip_dur
    );

    for (stem, bal) in [
        ("preset_00_speed", 0.0_f32),
        ("preset_50_balance", 0.5_f32),
        ("preset_100_quality", 1.0_f32),
    ] {
        let mut cfg = base_cfg.clone();
        cfg.apply_quality_balance(bal);
        cfg.pitch_shift = 12.0;
        cfg.output_gain = 1.25;
        let t0 = Instant::now();
        let (conv_rms, vc, tc, mean_f0) = engine::export_ab_analysis_to_dir(
            &raw_audio,
            raw_sr,
            &cfg,
            &mut neural,
            out_dir,
            stem,
        )?;
        let wall_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let avg_chunk = wall_ms / tc.max(1) as f32;
        let rtf = avg_chunk / cfg.chunk_ms.max(1) as f32;
        let line = format!(
            "{stem} ({}) : chunk={}ms la={}ms f0={} vtsp={} | avg={avg_chunk:.2} ms/chunk | RTF={rtf:.3} | voiced={vc}/{tc} | mean_f0={mean_f0:.2} Hz | rms={conv_rms:.2} dBFS",
            cfg.quality_tier_label(),
            cfg.chunk_ms,
            cfg.lookahead_ms,
            cfg.f0_method,
            cfg.vtsp_enabled
        );
        println!("{line}");
        log.push_str(&line);
        log.push('\n');
    }

    std::fs::write(out_dir.join("summary.txt"), &log)
        .map_err(|e| format!("Failed to write summary.txt: {e}"))?;
    Ok(())
}

fn run_import_model(path: &str) -> Result<(), String> {
    let info = models::import_model_file(std::path::Path::new(path), 48000)?;
    println!(
        "IMPORTED_MODEL id={} name={} sr={} path={}",
        info.id,
        info.name,
        info.sample_rate,
        info.onnx_path.display()
    );
    Ok(())
}

fn run_verify_model(model_id: &str) -> Result<(), String> {
    win_sys::apply_process_optimizations();
    let ort_dll = win_sys::setup_runtime_dll_paths()?;
    let core_models = models::resolve_core_models()?;
    let model_list = models::discover_rvc_models()?;
    let model = model_list
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(model_id))
        .cloned()
        .ok_or_else(|| format!("Model ID '{model_id}' not found in models/rvc/"))?;

    let t0 = Instant::now();
    let mut neural = NeuralEngine::new(&ort_dll, &core_models, &model, F0Engine::Rmvpe, true)?;
    if !neural.active_ep().contains("CUDA") {
        return Err(format!(
            "Expected CUDAExecutionProvider for '{}', got {}",
            model.id,
            neural.active_ep()
        ));
    }

    let sig_480 = generate_harmonic_voice_test(16000, 0.48, 220.0);
    let res = neural.infer(&sig_480, 12.0, 0.0, 0.03, true, F0Engine::Rmvpe, true)?;
    if res.audio.is_empty() || res.audio.iter().any(|x| !x.is_finite()) {
        return Err(format!("Model '{}' produced empty or non-finite audio", model.id));
    }
    let rms = (res.audio.iter().map(|&x| x * x).sum::<f32>() / res.audio.len() as f32).sqrt();
    if rms <= 0.005 {
        return Err(format!(
            "Model '{}' output RMS too low ({rms:.5}); expected > 0.005",
            model.id
        ));
    }
    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
    println!(
        "VERIFIED_MODEL id={} sr={} ep={} mean_f0={:.1}Hz rms={:.4} rvc_ms={:.2} total_ms={:.1}",
        model.id,
        model.sample_rate,
        neural.active_ep(),
        res.mean_f0_hz,
        rms,
        res.rvc_ms,
        elapsed_ms
    );
    Ok(())
}

fn run_gui() -> Result<(), String> {
    win_sys::apply_process_optimizations();

    let mut cfg = AppConfig::load();
    let model_list = models::discover_rvc_models()?;
    if model_list.is_empty() {
        return Err("No RVC models found in models/rvc/".to_string());
    }

    let initial_model = model_list
        .iter()
        .find(|m| m.id == cfg.selected_model)
        .cloned()
        .unwrap_or_else(|| model_list[0].clone());
    cfg.selected_model = initial_model.id.clone();

    let engine = EngineController::spawn(cfg.clone(), initial_model);

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("VoiceThing Studio")
        .with_inner_size([940.0, 780.0])
        .with_min_inner_size([820.0, 620.0]);
    if let Some(icon) = ui::load_app_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "VoiceThing Studio",
        native_options,
        Box::new(move |cc| Ok(Box::new(VoiceThingApp::new(cc, engine, cfg, model_list)))),
    )
    .map_err(|e| format!("GUI startup error: {e}"))
}

fn main() {
    diag::install_panic_hook();
    updater::cleanup_old_exe();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        win_sys::attach_parent_console();
        print_help();
        return;
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        win_sys::attach_parent_console();
        println!("voicething-studio {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.iter().any(|a| a == "--benchmark") {
        win_sys::attach_parent_console();
        if let Err(e) = run_benchmark() {
            eprintln!("BENCHMARK ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--reprocess-analysis") {
        win_sys::attach_parent_console();
        if let Err(e) = run_reprocess_analysis() {
            eprintln!("REPROCESS ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--ablation") {
        win_sys::attach_parent_console();
        if let Err(e) = run_ablation() {
            eprintln!("ABLATION ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--ablation2") {
        win_sys::attach_parent_console();
        if let Err(e) = run_ablation2() {
            eprintln!("ABLATION2 ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--ablation3") {
        win_sys::attach_parent_console();
        if let Err(e) = run_ablation3() {
            eprintln!("ABLATION3 ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--verify-presets") {
        win_sys::attach_parent_console();
        if let Err(e) = run_verify_presets() {
            eprintln!("VERIFY-PRESETS ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--import-model") {
        win_sys::attach_parent_console();
        let Some(path) = args.get(pos + 1) else {
            eprintln!("IMPORT-MODEL ERROR: missing <PATH> argument");
            std::process::exit(1);
        };
        if let Err(e) = run_import_model(path) {
            eprintln!("IMPORT-MODEL ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--verify-model") {
        win_sys::attach_parent_console();
        let Some(model_id) = args.get(pos + 1) else {
            eprintln!("VERIFY-MODEL ERROR: missing <ID> argument");
            std::process::exit(1);
        };
        if let Err(e) = run_verify_model(model_id) {
            eprintln!("VERIFY-MODEL ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--check-update") {
        win_sys::attach_parent_console();
        let repo = AppConfig::load().update_repo;
        match updater::check_latest_release(&repo) {
            updater::UpdateStatus::UpToDate { latest_tag: tag, .. } => {
                println!("UPDATE_CHECK repo={repo} status=UpToDate tag={tag}");
            }
            updater::UpdateStatus::NoReleases { .. } => {
                println!("UPDATE_CHECK repo={repo} status=NoReleases");
            }
            updater::UpdateStatus::Available(rel) => {
                println!(
                    "UPDATE_CHECK repo={repo} status=Available tag={} asset={} url={}",
                    rel.tag, rel.asset_name, rel.download_url
                );
            }
            updater::UpdateStatus::Error(e) => {
                eprintln!("UPDATE_CHECK ERROR: {e}");
                std::process::exit(1);
            }
            other => {
                println!("UPDATE_CHECK repo={repo} status={other:?}");
            }
        }
        return;
    }
    if args.iter().any(|a| a == "--export-diag") {
        win_sys::attach_parent_console();
        let cfg = AppConfig::load();
        let models = models::discover_rvc_models().unwrap_or_default();
        let devices = audio::enumerate_devices().unwrap_or_default();
        match diag::export_diagnostics_to_desktop(&cfg, &models, &devices, None, false) {
            Ok(p) => println!("DIAG_EXPORTED path={}", p.display()),
            Err(e) => {
                eprintln!("EXPORT-DIAG ERROR: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Err(e) = run_gui() {
        win_sys::attach_parent_console();
        eprintln!("FATAL: {e}");
        std::process::exit(1);
    }
}
