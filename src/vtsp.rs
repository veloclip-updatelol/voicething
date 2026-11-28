use crate::dsp::clean_f0_contour;
use ndarray::{s, Array3};
use std::collections::VecDeque;

pub const HOP_16K: usize = 160; // 10 ms @ 16 kHz
pub const CV_RIGHT_REFLECT: usize = 0; // Do not feed backwards speech into bidirectional ContentVec/RMVPE
pub const RMVPE_RIGHT_REFLECT: usize = 0;
pub const RVC_LEFT_CTX_FRAMES: usize = 12; // Min HiFi-GAN + Flow receptive field
pub const RVC_SEARCH_FRAMES: usize = 2; // centered SOLA search headroom
pub const RVC_RIGHT_GUARD_FRAMES: usize = 1; // 10 ms right-edge guard when lookahead_ms == 0

const FEATURE_RING_CAP: usize = 256; // 2.56 s @ 100 fps
const AUDIO_RING_CAP: usize = 32000; // 2.0 s @ 16 kHz
const OVERLAP_BLEND_FRAMES: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum F0Grid {
    Rmvpe,
    SwiftF0,
}

impl F0Grid {
    /// Returns `(hop_samples, center_offset_samples)` at 16 kHz.
    #[inline]
    pub fn hop_and_offset(self) -> (f32, f32) {
        match self {
            F0Grid::Rmvpe => (160.0, 0.0),
            F0Grid::SwiftF0 => (256.0, 127.5),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FrameAcousticStats {
    pub zcr: f32,
    pub low_ratio: f32,
}

pub struct VtspFrontWindows {
    pub cv_input_16k: Vec<f32>,
    pub f0_input_16k: Vec<f32>,
    pub delta_frames: usize,
    pub frame_stats_new: Vec<FrameAcousticStats>,
}

pub struct VtspSynthSlice {
    pub feats: Array3<f32>,
    pub f0_hz: Vec<f32>,
    pub mean_f0_hz: f32,
    #[allow(dead_code)]
    pub guard_frames: usize,
}

pub struct VtspSession {
    audio_16k: VecDeque<f32>,
    feat_ring: VecDeque<[f32; 768]>,
    f0_ring: VecDeque<f32>, // unshifted cleaned F0 Hz for pitch-change continuity
    total_16k_samples: u64,
    committed_frames: u64,
    initialized: bool,
    speaker_f0_log2_ema: Option<f32>,
    speaker_rms_ema: f32,
}

/// Stabilizes ContentVec LayerNorm energy across soft whispers and pauses by placing a tiny zero-mean
/// 4 kHz pilot tone strictly in the discarded leftmost 20 ms edge `[0..320]` of the ContentVec buffer.
/// Never apply this to F0 estimator inputs.
pub fn apply_cv_layernorm_anchor(cv_buf: &mut [f32], target_rms: f32) {
    const ANCHOR_LEN: usize = 320;
    if cv_buf.len() < 1600 || target_rms <= 0.0 {
        return;
    }
    let speech_sq: f32 = cv_buf[ANCHOR_LEN..].iter().map(|&x| x * x).sum();
    let target_total_sq = target_rms * target_rms * cv_buf.len() as f32;
    if target_total_sq > speech_sq {
        let need_pilot_sq = target_total_sq - speech_sq;
        let pilot_rms = (need_pilot_sq / ANCHOR_LEN as f32).sqrt();
        let amp = (pilot_rms * std::f32::consts::SQRT_2).min(0.85);
        for j in 0..ANCHOR_LEN {
            // Integer cycles of 4000 Hz over 320 samples @ 16 kHz -> exact zero mean
            cv_buf[j] += amp * (2.0 * std::f32::consts::PI * 80.0 * j as f32 / ANCHOR_LEN as f32).sin();
        }
    }
}

/// Normalizes an analysis window `[0..real_len]` over active speech (`|x| > 0.004`) to ~ -20 dBFS
/// (0.10 RMS) with a strict `max_gain` cap so zero-padded windows never explode plosive onsets
/// and sub-whisper floor noise (< -42 dBFS) is left unboosted.
pub fn normalize_analysis_window(buf: &mut [f32], real_len: usize, max_gain: f32) {
    let check_len = real_len.min(buf.len());
    if check_len == 0 {
        return;
    }
    let mut active_sum_sq = 0.0f32;
    let mut active_count = 0usize;
    let mut peak = 0.0f32;
    for &x in &buf[..check_len] {
        let ax = x.abs();
        if ax > peak {
            peak = ax;
        }
        if ax > 0.004 {
            active_sum_sq += x * x;
            active_count += 1;
        }
    }
    if active_count < 160 {
        return;
    }
    let active_rms = (active_sum_sq / active_count as f32).sqrt();
    if active_rms <= 0.008 {
        return;
    }
    let mut gain = (0.10 / active_rms).clamp(1.0, max_gain.max(1.0));
    if peak > 1e-4 {
        gain = gain.min(0.85 / peak);
    }
    if gain > 1.01 {
        for x in buf.iter_mut() {
            *x *= gain;
        }
    }
}

fn fill_tail_and_reflect(src: &VecDeque<f32>, total_win: usize, reflect_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; total_win];
    let reflect = reflect_len.min(total_win);
    let hist_len = total_win - reflect;
    let available = src.len();
    let copy_len = available.min(hist_len);
    let src_start = available - copy_len;
    let dst_start = hist_len - copy_len;

    for (i, &v) in src.iter().skip(src_start).enumerate() {
        out[dst_start + i] = v;
    }

    if available > 0 && reflect > 0 {
        let denom = (reflect.saturating_sub(1)).max(1) as f32;
        for j in 0..reflect {
            let back = j.min(available - 1);
            let src_idx = available - 1 - back;
            let taper = 1.0 - 0.8 * (j as f32 / denom);
            out[hist_len + j] = src[src_idx] * taper;
        }
    }
    out
}

/// Samples F0 contour at fractional frame position `m` in log2 (semitone) domain across voiced neighbors.
pub fn sample_f0_log2(f0_raw: &[f32], m: f32) -> f32 {
    if f0_raw.is_empty() || !m.is_finite() {
        return 0.0;
    }
    let max_idx = f0_raw.len() - 1;
    let clamped = m.clamp(0.0, max_idx as f32);
    let i0 = (clamped.floor() as usize).min(max_idx);
    let i1 = (i0 + 1).min(max_idx);
    let frac = clamped - i0 as f32;

    let v0 = f0_raw[i0];
    let v1 = f0_raw[i1];
    if v0 > 1.0 && v1 > 1.0 {
        2.0_f32.powf(v0.log2() * (1.0 - frac) + v1.log2() * frac)
    } else {
        let nearest = (clamped.round() as usize).min(max_idx);
        let vn = f0_raw[nearest];
        if vn > 1.0 {
            vn
        } else {
            0.0
        }
    }
}

#[inline]
pub fn sample_f0_at_sample(
    f0_raw: &[f32],
    sample_pos: f32,
    hop_samples: f32,
    offset_samples: f32,
) -> f32 {
    let m = (sample_pos - offset_samples) / hop_samples.max(1.0);
    sample_f0_log2(f0_raw, m)
}

/// Aligns F0 contour (either RMVPE 160-hop or SwiftF0 256-hop) sub-frame-accurately against ContentVec 2x frames.
pub fn align_f0_subframe(
    f0_raw: &[f32],
    k_frames: usize,
    win_len_16k: usize,
    right_reflect_16k: usize,
    grid: F0Grid,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(k_frames);
    let anchor_end = win_len_16k.saturating_sub(right_reflect_16k) as f32;
    let last_center_sample = (anchor_end - 360.0).max(0.0);
    let (hop, offset) = grid.hop_and_offset();

    for k in 0..k_frames {
        let j = (k_frames - 1 - k) as f32;
        let sample_pos = last_center_sample - 160.0 * j;
        out.push(sample_f0_at_sample(f0_raw, sample_pos, hop, offset));
    }
    out
}

/// Exact RVC v2 nearest-neighbor 2x upsampling from 20ms ContentVec frames to 10ms RVC frames.
/// Preserves sharp plosive/consonant frame boundaries without temporal smearing.
pub fn upsample_contentvec_2x(unit12: &Array3<f32>) -> Vec<[f32; 768]> {
    let t_frames = unit12.shape()[1];
    let mut feats_vec: Vec<[f32; 768]> = Vec::with_capacity(t_frames * 2);
    for i in 0..t_frames {
        let cur = unit12.slice(s![0, i, ..]);
        let mut frame = [0.0f32; 768];
        for d in 0..768usize {
            frame[d] = cur[d];
        }
        feats_vec.push(frame);
        feats_vec.push(frame);
    }
    feats_vec
}

impl VtspSession {
    pub fn new() -> Self {
        Self {
            audio_16k: VecDeque::with_capacity(AUDIO_RING_CAP),
            feat_ring: VecDeque::with_capacity(FEATURE_RING_CAP),
            f0_ring: VecDeque::with_capacity(FEATURE_RING_CAP),
            total_16k_samples: 0,
            committed_frames: 0,
            initialized: false,
            speaker_f0_log2_ema: None,
            speaker_rms_ema: 0.085,
        }
    }

    pub fn reset(&mut self) {
        self.audio_16k.clear();
        self.feat_ring.clear();
        self.f0_ring.clear();
        self.total_16k_samples = 0;
        self.committed_frames = 0;
        self.initialized = false;
        self.speaker_f0_log2_ema = None;
        self.speaker_rms_ema = 0.085;
    }

    pub fn push_audio_16k(&mut self, samples: &[f32]) -> usize {
        if !samples.is_empty() {
            let rms = (samples.iter().map(|&x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
            if rms > 0.015 {
                self.speaker_rms_ema = (0.94 * self.speaker_rms_ema + 0.06 * rms).clamp(0.055, 0.14);
            }
        }
        for &s in samples {
            self.audio_16k.push_back(s);
        }
        while self.audio_16k.len() > AUDIO_RING_CAP {
            self.audio_16k.pop_front();
        }
        self.total_16k_samples += samples.len() as u64;
        (self.total_16k_samples / HOP_16K as u64).saturating_sub(self.committed_frames) as usize
    }

    pub fn advance_silence(&mut self, delta_frames: usize) {
        self.committed_frames += delta_frames as u64;
        if delta_frames > 0 {
            self.feat_ring.clear();
            self.f0_ring.clear();
            self.initialized = false;
        }
    }

    pub fn build_front_windows(
        &self,
        extra_ms: u32,
        chunk_ms: u32,
        delta_frames: usize,
        grid: F0Grid,
        input_agc: bool,
    ) -> VtspFrontWindows {
        let chunk_16k = (16 * chunk_ms as usize).max(320);
        let raw_cv = 16 * extra_ms as usize + chunk_16k + 400;
        let cv_win = (((raw_cv + 319) / 320) * 320).max(3200);
        let mut cv_input_16k = fill_tail_and_reflect(&self.audio_16k, cv_win, CV_RIGHT_REFLECT);

        let f0_win = match grid {
            F0Grid::SwiftF0 => {
                // Compact 256-hop window (~280-360ms) tailored for SwiftF0 (1024-pt STFT / 256 hop)
                let need = 16 * 160 + chunk_16k + RMVPE_RIGHT_REFLECT + 256;
                (((need + 255) / 256) * 256).max(3072)
            }
            F0Grid::Rmvpe => {
                if chunk_ms <= 80 {
                    // Exact 32-frame UNet bucket (31 * 160 = 4960 samples -> 32 STFT frames)
                    4960
                } else {
                    let need_rmvpe = 16 * 320 + chunk_16k + RMVPE_RIGHT_REFLECT;
                    if need_rmvpe <= 10080 {
                        // Exact 64-frame UNet bucket (630 ms) for 2x richer RMVPE BiGRU context
                        10080
                    } else {
                        ((need_rmvpe + 159) / 160) * 160
                    }
                }
            }
        };
        let mut f0_input_16k =
            fill_tail_and_reflect(&self.audio_16k, f0_win, RMVPE_RIGHT_REFLECT);

        // Compute spectral & ZCR stats on raw audio BEFORE AGC scaling across fresh + overlap frames
        let df = delta_frames.max(1);
        let avail = self.audio_16k.len();
        let stats_n = (df + 60).min(avail / HOP_16K).max(df);
        let mut frame_stats_new = Vec::with_capacity(stats_n);
        const LP_ALPHA: f32 = 0.27; // ~800 Hz 1-pole lowpass @ 16 kHz
        let center_back = avail.saturating_sub(stats_n * HOP_16K).min(280);
        for f_idx in 0..stats_n {
            let frames_from_end = stats_n - 1 - f_idx;
            let frame_end = avail.saturating_sub(center_back + frames_from_end * HOP_16K);
            let frame_start = frame_end.saturating_sub(HOP_16K);
            if frame_end <= frame_start + 1 {
                frame_stats_new.push(FrameAcousticStats::default());
                continue;
            }
            let mut crossings = 0usize;
            let mut sum_sq = 0.0f32;
            let mut lp_sq = 0.0f32;
            let mut prev = self.audio_16k[frame_start];
            let mut lp = prev;
            sum_sq += prev * prev;
            lp_sq += lp * lp;
            for idx in (frame_start + 1)..frame_end {
                let cur = self.audio_16k[idx];
                sum_sq += cur * cur;
                lp += LP_ALPHA * (cur - lp);
                lp_sq += lp * lp;
                if (prev >= 0.0 && cur < 0.0) || (prev < 0.0 && cur >= 0.0) {
                    crossings += 1;
                }
                prev = cur;
            }
            let len = (frame_end - frame_start) as f32;
            let rms = (sum_sq / len).sqrt();
            if rms < 0.0012 {
                frame_stats_new.push(FrameAcousticStats::default());
            } else {
                let zcr = crossings as f32 / (len - 1.0).max(1.0);
                let low_ratio = (lp_sq / (sum_sq + 1e-9)).clamp(0.0, 1.0);
                frame_stats_new.push(FrameAcousticStats { zcr, low_ratio });
            }
        }

        if input_agc {
            normalize_analysis_window(
                &mut cv_input_16k,
                cv_win.saturating_sub(CV_RIGHT_REFLECT),
                2.5,
            );
            normalize_analysis_window(
                &mut f0_input_16k,
                f0_win.saturating_sub(RMVPE_RIGHT_REFLECT),
                1.6,
            );
        } else if cv_input_16k.len() >= 6400 {
            apply_cv_layernorm_anchor(&mut cv_input_16k, self.speaker_rms_ema);
        }

        VtspFrontWindows {
            cv_input_16k,
            f0_input_16k,
            delta_frames: df,
            frame_stats_new,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_and_slice_rvc(
        &mut self,
        unit12: &Array3<f32>,
        f0_raw: &[f32],
        f0_win_len: usize,
        grid: F0Grid,
        frame_stats_new: &[FrameAcousticStats],
        delta_frames: usize,
        chunk_ms: u32,
        crossfade_ms: u32,
        lookahead_ms: u32,
        rvc_left_ctx_frames: usize,
        pitch_shift: f32,
        consonant_protect: f32,
        f0_median_filter: bool,
    ) -> Result<VtspSynthSlice, String> {
        let t_frames = unit12.shape()[1];
        if t_frames == 0 {
            return Err("ContentVec produced 0 frames".to_string());
        }
        let k_frames = t_frames * 2;
        let feats_vec = upsample_contentvec_2x(unit12);

        let chunk_frames = ((chunk_ms as usize + 9) / 10).max(2);
        let fade_frames = ((crossfade_ms as usize + 9) / 10).max(1);
        let df = delta_frames.max(1).min(k_frames);

        let left_ctx = rvc_left_ctx_frames.clamp(RVC_LEFT_CTX_FRAMES, 64);
        let la_frames = ((lookahead_ms as usize + 9) / 10).min(16);

        // Retroactive refresh covers left context + SOLA search + crossfade + lookahead so prior frames benefit from new right context!
        let desired_refresh = left_ctx.min(36) + RVC_SEARCH_FRAMES + fade_frames + la_frames + 4;
        let refresh_n = desired_refresh
            .min(k_frames.saturating_sub(df))
            .min(self.feat_ring.len());
        let extract_n = (df + refresh_n).min(k_frames);

        let anchor_end = f0_win_len.saturating_sub(RMVPE_RIGHT_REFLECT) as f32;
        let last_center = (anchor_end - 360.0).max(0.0);
        let (hop, offset) = grid.hop_and_offset();

        let mut ext_f0 = vec![0.0f32; extract_n];
        for r in 0..extract_n {
            let j = (extract_n - 1 - r) as f32;
            let sample_pos = last_center - 160.0 * j;
            ext_f0[r] = sample_f0_at_sample(f0_raw, sample_pos, hop, offset);
        }

        // Smart Spectral Consonant Shield: only suppress F0 on genuine voiceless fricatives (high ZCR AND low<800Hz < 22%)
        let shield_zero = |stats: FrameAcousticStats| -> bool {
            if consonant_protect <= 0.01 {
                return false;
            }
            let zcr_thresh = (0.44 - 0.25 * consonant_protect).clamp(0.24, 0.44);
            stats.zcr > zcr_thresh && stats.low_ratio < 0.22
        };

        if consonant_protect > 0.01 {
            let stats_len = frame_stats_new.len();
            for r in 0..extract_n {
                let dist_from_end = extract_n - 1 - r;
                if let Some(s_idx) = stats_len.checked_sub(1 + dist_from_end) {
                    if shield_zero(frame_stats_new[s_idx]) {
                        ext_f0[r] = 0.0;
                    }
                }
            }
        }

        if !self.initialized {
            let full_f0 =
                align_f0_subframe(f0_raw, k_frames, f0_win_len, RMVPE_RIGHT_REFLECT, grid);
            let stats_len = frame_stats_new.len();
            for k in 0..k_frames {
                if let Some(f) = feats_vec.get(k).copied() {
                    self.feat_ring.push_back(f);
                }
                let mut fval = full_f0[k];
                if consonant_protect > 0.01 {
                    let dist_from_end = k_frames - 1 - k;
                    if let Some(s_idx) = stats_len.checked_sub(1 + dist_from_end) {
                        if shield_zero(frame_stats_new[s_idx]) {
                            fval = 0.0;
                        }
                    }
                }
                self.f0_ring.push_back(fval);
            }
            self.initialized = true;
        } else {
            // Retroactive Context Refresh: update trailing `refresh_n` frames in feat_ring/f0_ring with future-aware features
            let ring_len = self.feat_ring.len();
            let feat_refresh_start = k_frames - df - refresh_n;
            let f0_refresh_start = extract_n - df - refresh_n;
            let blend_edge = OVERLAP_BLEND_FRAMES.min(refresh_n);
            let alphas = [0.35f32, 0.65f32];

            for r in 0..refresh_n {
                let ring_idx = ring_len - refresh_n + r;
                let new_f = &feats_vec[feat_refresh_start + r];
                let old_f = &mut self.feat_ring[ring_idx];
                if r < blend_edge {
                    let a = alphas.get(r).copied().unwrap_or(0.5);
                    for d in 0..768usize {
                        old_f[d] = old_f[d] * (1.0 - a) + new_f[d] * a;
                    }
                } else {
                    *old_f = *new_f;
                }
                let ref_f0 = ext_f0[f0_refresh_start + r];
                if r >= blend_edge {
                    self.f0_ring[ring_idx] = ref_f0;
                } else if ref_f0 <= 1.0 || self.f0_ring[ring_idx] <= 1.0 {
                    self.f0_ring[ring_idx] = ref_f0;
                }
            }

            let fresh_feat_start = k_frames - df;
            let fresh_f0_start = extract_n - df;
            for i in 0..df {
                self.feat_ring.push_back(feats_vec[fresh_feat_start + i]);
                self.f0_ring.push_back(ext_f0[fresh_f0_start + i]);
            }
        }

        while self.feat_ring.len() > FEATURE_RING_CAP {
            self.feat_ring.pop_front();
        }
        while self.f0_ring.len() > FEATURE_RING_CAP {
            self.f0_ring.pop_front();
        }
        self.committed_frames += delta_frames as u64;

        let guard_frames = if la_frames > 0 {
            0
        } else {
            RVC_RIGHT_GUARD_FRAMES
        };
        let core_frames =
            (left_ctx + RVC_SEARCH_FRAMES + fade_frames + chunk_frames + la_frames).max(20);
        let take_n = core_frames.min(self.feat_ring.len());
        let ring_start = self.feat_ring.len() - take_n;
        let rvc_frames = take_n + guard_frames;

        let mut feats = Array3::<f32>::zeros((1, rvc_frames, 768));
        let mut raw_slice_f0 = Vec::with_capacity(rvc_frames);

        for (i, frame) in self.feat_ring.iter().skip(ring_start).enumerate() {
            let mut dst = feats.slice_mut(s![0, i, ..]);
            for d in 0..768usize {
                dst[d] = frame[d];
            }
        }
        for &f in self.f0_ring.iter().skip(ring_start) {
            raw_slice_f0.push(f);
        }

        if take_n > 0 && guard_frames > 0 {
            let last_feat = &self.feat_ring[self.feat_ring.len() - 1];
            let last_f0 = self.f0_ring[self.f0_ring.len() - 1];
            for g in 0..guard_frames {
                let mut dst = feats.slice_mut(s![0, take_n + g, ..]);
                for d in 0..768usize {
                    dst[d] = last_feat[d];
                }
                raw_slice_f0.push(last_f0);
            }
        }

        clean_f0_contour(&mut raw_slice_f0, f0_median_filter);

        // Speaker-adaptive EMA outlier guard (> 1.4 octaves away from running speaker pitch & neighbors)
        if let Some(ema_l2) = self.speaker_f0_log2_ema {
            let len_f = raw_slice_f0.len();
            let orig = raw_slice_f0.clone();
            for i in 1..len_f.saturating_sub(1) {
                let f = orig[i];
                if f <= 1.0 {
                    continue;
                }
                let fl2 = f.log2();
                if (fl2 - ema_l2).abs() > 1.4 {
                    let prev = orig[i - 1];
                    let next = orig[i + 1];
                    let prev_ok = prev > 1.0 && (prev.log2() - ema_l2).abs() <= 0.7;
                    let next_ok = next > 1.0 && (next.log2() - ema_l2).abs() <= 0.7;
                    if prev_ok && next_ok {
                        raw_slice_f0[i] = 2.0_f32.powf(0.5 * (prev.log2() + next.log2()));
                    } else if prev_ok || next_ok {
                        raw_slice_f0[i] = if prev_ok { prev } else { next };
                    }
                }
            }
        }

        // Update speaker F0 EMA and compute mean unshifted F0 on fresh tail
        let tail_start = take_n.saturating_sub(df);
        let mut voiced_sum = 0.0f32;
        let mut voiced_l2_sum = 0.0f32;
        let mut voiced_cnt = 0usize;
        for &f in &raw_slice_f0[tail_start..take_n] {
            if f > 1.0 {
                voiced_sum += f;
                voiced_l2_sum += f.log2();
                voiced_cnt += 1;
            }
        }
        let mean_f0_hz = if voiced_cnt > 0 {
            let block_l2 = voiced_l2_sum / voiced_cnt as f32;
            self.speaker_f0_log2_ema = Some(match self.speaker_f0_log2_ema {
                Some(prev) => 0.90 * prev + 0.10 * block_l2,
                None => block_l2,
            });
            voiced_sum / voiced_cnt as f32
        } else {
            0.0
        };

        let shift_factor = 2.0_f32.powf(pitch_shift / 12.0);
        let f0_hz: Vec<f32> = raw_slice_f0
            .into_iter()
            .map(|f| {
                if f > 1.0 {
                    (f * shift_factor).clamp(20.0, 1200.0)
                } else {
                    0.0
                }
            })
            .collect();

        Ok(VtspSynthSlice {
            feats,
            f0_hz,
            mean_f0_hz,
            guard_frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtsp_unet32_bucket_sizing() {
        let mut vtsp = VtspSession::new();
        let samples = vec![0.1f32; 160 * 48];
        let df = vtsp.push_audio_16k(&samples);
        assert_eq!(df, 48);

        let w80 = vtsp.build_front_windows(640, 80, 8, F0Grid::Rmvpe, false);
        assert_eq!(w80.f0_input_16k.len(), 4960);
        assert_eq!(w80.cv_input_16k.len() % 320, 0);
        assert!(w80.cv_input_16k.len() >= 11840);

        let ws80 = vtsp.build_front_windows(640, 80, 8, F0Grid::SwiftF0, false);
        assert_eq!(ws80.f0_input_16k.len() % 256, 0);
        assert!(ws80.f0_input_16k.len() <= 4608);
    }

    #[test]
    fn vtsp_swiftf0_256hop_subframe_alignment() {
        let f0_swift = vec![220.0f32; 16];
        let aligned =
            align_f0_subframe(&f0_swift, 24, 4096, RMVPE_RIGHT_REFLECT, F0Grid::SwiftF0);
        assert_eq!(aligned.len(), 24);
        assert!(aligned.iter().all(|&f| (f - 220.0).abs() < 0.01));

        let f0_pair = vec![100.0f32, 400.0f32];
        let mid = sample_f0_at_sample(&f0_pair, 255.5, 256.0, 127.5);
        assert!((mid - 200.0).abs() < 0.1, "expected 200 Hz, got {mid}");
    }

    #[test]
    fn vtsp_feature_ring_continuity_and_slicing() {
        let mut vtsp = VtspSession::new();
        let df1 = vtsp.push_audio_16k(&vec![0.1f32; 1920]);
        assert_eq!(df1, 12);
        let w1 = vtsp.build_front_windows(640, 120, df1, F0Grid::SwiftF0, false);
        let t1 = w1.cv_input_16k.len() / 320;
        let unit1 = Array3::<f32>::from_elem((1, t1, 768), 0.25);
        let f0_1 = vec![220.0f32; w1.f0_input_16k.len() / 256];
        let s1 = vtsp
            .commit_and_slice_rvc(
                &unit1,
                &f0_1,
                w1.f0_input_16k.len(),
                F0Grid::SwiftF0,
                &w1.frame_stats_new,
                df1,
                120,
                25,
                0,
                12,
                0.0,
                0.33,
                true,
            )
            .unwrap();
        assert_eq!(s1.feats.shape(), &[1, 30, 768]);
        assert!((s1.mean_f0_hz - 220.0).abs() < 1.0);

        let df2 = vtsp.push_audio_16k(&vec![0.1f32; 1920]);
        assert_eq!(df2, 12);
        let w2 = vtsp.build_front_windows(640, 120, df2, F0Grid::SwiftF0, false);
        let t2 = w2.cv_input_16k.len() / 320;
        let unit2 = Array3::<f32>::from_elem((1, t2, 768), 0.5);
        let f0_2 = vec![220.0f32; w2.f0_input_16k.len() / 256];
        let s2 = vtsp
            .commit_and_slice_rvc(
                &unit2,
                &f0_2,
                w2.f0_input_16k.len(),
                F0Grid::SwiftF0,
                &w2.frame_stats_new,
                df2,
                120,
                25,
                0,
                12,
                12.0,
                0.33,
                true,
            )
            .unwrap();
        assert_eq!(s2.feats.shape(), &[1, 30, 768]);
        assert!((s2.mean_f0_hz - 220.0).abs() < 1.0);
        assert!((s2.f0_hz[20] - 440.0).abs() < 2.0);
    }

    #[test]
    fn vtsp_agc_boosts_quiet_whisper_without_clipping() {
        let mut quiet = vec![0.0f32; 3200]; // ~ -39.5 dBFS RMS level
        for (i, x) in quiet.iter_mut().enumerate() {
            *x = 0.015 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin();
        }
        normalize_analysis_window(&mut quiet, 3000, 2.5);
        let rms = (quiet[..3000].iter().map(|x| x * x).sum::<f32>() / 3000.0).sqrt();
        let peak = quiet[..3000].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(rms > 0.022 && rms < 0.045 && peak <= 0.86, "rms={rms} peak={peak}");
    }

    #[test]
    fn vtsp_agc_does_not_explode_silence_padded_onset() {
        // 640 ms zero padding + 100 ms -25 dBFS speech onset (0.08 amplitude)
        let mut buf = vec![0.0f32; 16 * 640];
        for i in 0..1600 {
            buf.push(0.08 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin());
        }
        let len = buf.len();
        normalize_analysis_window(&mut buf, len, 2.5);
        let peak = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak <= 0.25, "onset exploded on zero-padded window: peak={peak}");
    }

    #[test]
    fn vtsp_retroactive_refresh_updates_context_cleanly() {
        let mut vtsp = VtspSession::new();
        let df1 = vtsp.push_audio_16k(&vec![0.05f32; 4800]); // 30 frames
        let w1 = vtsp.build_front_windows(320, 120, df1, F0Grid::Rmvpe, false);
        let t1 = w1.cv_input_16k.len() / 320;
        let unit1 = Array3::<f32>::from_elem((1, t1, 768), 0.2);
        let f0_1 = vec![200.0f32; 32];
        let _ = vtsp
            .commit_and_slice_rvc(
                &unit1,
                &f0_1,
                w1.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w1.frame_stats_new,
                df1,
                120,
                25,
                0,
                12,
                0.0,
                0.33,
                true,
            )
            .unwrap();

        // Next chunk brings updated future-aware features (0.8) for overlapping context frames
        let df2 = vtsp.push_audio_16k(&vec![0.05f32; 1920]);
        let w2 = vtsp.build_front_windows(320, 120, df2, F0Grid::Rmvpe, false);
        let t2 = w2.cv_input_16k.len() / 320;
        let unit2 = Array3::<f32>::from_elem((1, t2, 768), 0.8);
        let s2 = vtsp
            .commit_and_slice_rvc(
                &unit2,
                &f0_1,
                w2.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w2.frame_stats_new,
                df2,
                120,
                25,
                0,
                12,
                0.0,
                0.33,
                true,
            )
            .unwrap();
        // Recently refreshed context frames should match ~0.8 rather than old 0.2!
        assert!(
            s2.feats[[0, 10, 0]] > 0.70,
            "retroactive refresh did not update context: {}",
            s2.feats[[0, 10, 0]]
        );
    }

    #[test]
    fn vtsp_smart_consonant_shield_preserves_bright_vowels() {
        let mut vtsp = VtspSession::new();
        // Pure sibilant (alternating +- gives ZCR~1.0 and tiny low-frequency energy ratio)
        let sib: Vec<f32> = (0..1920).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
        let df = vtsp.push_audio_16k(&sib);
        let w = vtsp.build_front_windows(320, 120, df, F0Grid::Rmvpe, false);
        assert!(w.frame_stats_new.iter().all(|s| s.zcr > 0.5 && s.low_ratio < 0.2));
        let t = w.cv_input_16k.len() / 320;
        let unit = Array3::<f32>::from_elem((1, t, 768), 0.1);
        let f0_raw = vec![200.0f32; 32];
        let slice_sib = vtsp
            .commit_and_slice_rvc(
                &unit,
                &f0_raw,
                w.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w.frame_stats_new,
                df,
                120,
                25,
                0,
                12,
                0.0,
                0.33,
                true,
            )
            .unwrap();
        assert_eq!(slice_sib.mean_f0_hz, 0.0);

        // Bright voiced vowel (300 Hz fundamental + 3.5 kHz formant -> strong low_ratio)
        vtsp.reset();
        let vowel: Vec<f32> = (0..1920)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.15 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                    + 0.08 * (2.0 * std::f32::consts::PI * 3500.0 * t).sin()
            })
            .collect();
        let df_v = vtsp.push_audio_16k(&vowel);
        let w_v = vtsp.build_front_windows(320, 120, df_v, F0Grid::Rmvpe, false);
        assert!(w_v.frame_stats_new.iter().all(|s| s.low_ratio > 0.35));
        let tv = w_v.cv_input_16k.len() / 320;
        let uv = Array3::<f32>::from_elem((1, tv, 768), 0.1);
        let slice_v = vtsp
            .commit_and_slice_rvc(
                &uv,
                &f0_raw,
                w_v.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w_v.frame_stats_new,
                df_v,
                120,
                25,
                0,
                12,
                0.0,
                0.33,
                true,
            )
            .unwrap();
        assert!((slice_v.mean_f0_hz - 200.0).abs() < 1.0);
    }

    #[test]
    fn vtsp_silence_pause_does_not_desync_delta_frames() {
        let mut vtsp = VtspSession::new();
        let d_sil = vtsp.push_audio_16k(&vec![0.0f32; 32000]); // 2.0s silence
        assert_eq!(d_sil, 200);
        vtsp.advance_silence(d_sil);

        // Next real 120 ms speech chunk must report exact delta_frames = 12, NOT 212!
        let d_speech = vtsp.push_audio_16k(&vec![0.1f32; 1920]);
        assert_eq!(d_speech, 12);
    }

    #[test]
    fn vtsp_retroactive_refresh_preserves_consonant_shield_and_unvoicing() {
        let mut vtsp = VtspSession::new();
        // Chunk 1: voiced vowel (240 ms)
        let vowel: Vec<f32> = (0..3840)
            .map(|i| 0.15 * (2.0 * std::f32::consts::PI * 180.0 * i as f32 / 16000.0).sin())
            .collect();
        let df1 = vtsp.push_audio_16k(&vowel);
        let w1 = vtsp.build_front_windows(320, 120, df1, F0Grid::Rmvpe, false);
        let t1 = w1.cv_input_16k.len() / 320;
        let unit1 = Array3::<f32>::from_elem((1, t1, 768), 0.2);
        let f0_voiced = vec![180.0f32; 32];
        let _ = vtsp
            .commit_and_slice_rvc(
                &unit1,
                &f0_voiced,
                w1.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w1.frame_stats_new,
                df1,
                120,
                25,
                0,
                12,
                0.0,
                0.35,
                true,
            )
            .unwrap();

        // Chunk 2: strong sibilant fricative (120 ms) where F0 detector hallucinates 300 Hz,
        // so shield_zero must suppress both fresh and refreshed overlap frames.
        let sib: Vec<f32> = (0..1920).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
        let df2 = vtsp.push_audio_16k(&sib);
        let w2 = vtsp.build_front_windows(320, 120, df2, F0Grid::Rmvpe, false);
        let t2 = w2.cv_input_16k.len() / 320;
        let unit2 = Array3::<f32>::from_elem((1, t2, 768), 0.3);
        let s2 = vtsp
            .commit_and_slice_rvc(
                &unit2,
                &f0_voiced,
                w2.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w2.frame_stats_new,
                df2,
                120,
                25,
                0,
                12,
                0.0,
                0.35,
                true,
            )
            .unwrap();
        assert_eq!(s2.mean_f0_hz, 0.0, "shielded sibilant leaked F0: {}", s2.mean_f0_hz);

        // Chunk 3: silence/unvoiced where F0 detector reports 0.0 Hz across refresh window;
        // previously voiced frames in the refresh window should update cleanly to 0.0.
        let mut f0_unvoiced = vec![0.0f32; 32];
        f0_unvoiced[0..4].fill(180.0);
        let df3 = vtsp.push_audio_16k(&sib);
        let w3 = vtsp.build_front_windows(320, 120, df3, F0Grid::Rmvpe, false);
        let t3 = w3.cv_input_16k.len() / 320;
        let unit3 = Array3::<f32>::from_elem((1, t3, 768), 0.3);
        let s3 = vtsp
            .commit_and_slice_rvc(
                &unit3,
                &f0_unvoiced,
                w3.f0_input_16k.len(),
                F0Grid::Rmvpe,
                &w3.frame_stats_new,
                df3,
                120,
                25,
                0,
                12,
                0.0,
                0.35,
                true,
            )
            .unwrap();
        assert_eq!(s3.mean_f0_hz, 0.0);
        assert!(s3.f0_hz.iter().skip(10).all(|&f| f <= 1.0));
    }

    #[test]
    fn cv_layernorm_anchor_stabilizes_whisper_window_rms() {
        let mut buf: Vec<f32> = (0..16000)
            .map(|i| 0.01 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin())
            .collect();
        let speech_copy = buf[320..].to_vec();
        apply_cv_layernorm_anchor(&mut buf, 0.085);
        let total_rms = (buf.iter().map(|x| x * x).sum::<f32>() / buf.len() as f32).sqrt();
        assert!(
            (total_rms - 0.085).abs() < 0.01,
            "anchored RMS drifted: total_rms={total_rms}"
        );
        assert_eq!(&buf[320..], &speech_copy[..], "speech tail was modified");
    }
}
