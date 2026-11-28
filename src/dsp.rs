use nnnoiseless::DenoiseState;
use std::collections::VecDeque;
use std::f32::consts::PI;

#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

#[inline]
pub fn linear_to_db(lin: f32) -> f32 {
    20.0 * lin.max(1e-6).log10()
}

pub fn rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let sum_sq: f32 = samples.iter().map(|&x| x * x).sum();
    let rms = (sum_sq / samples.len() as f32).sqrt();
    linear_to_db(rms).max(-120.0)
}

pub struct BiquadHighPass {
    sample_rate: f32,
    cutoff_hz: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadHighPass {
    pub fn new(sample_rate: u32, cutoff_hz: f32) -> Self {
        let mut f = Self {
            sample_rate: sample_rate.max(1) as f32,
            cutoff_hz: -1.0,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        f.set_cutoff(sample_rate, cutoff_hz);
        f
    }

    pub fn set_cutoff(&mut self, sample_rate: u32, cutoff_hz: f32) {
        let sr = sample_rate.max(1) as f32;
        if (self.sample_rate - sr).abs() < 0.5 && (self.cutoff_hz - cutoff_hz).abs() < 0.1 {
            return;
        }
        self.sample_rate = sr;
        self.cutoff_hz = cutoff_hz;
        if cutoff_hz <= 0.0 || cutoff_hz >= sr * 0.45 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let w0 = 2.0 * PI * cutoff_hz / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f32::consts::FRAC_1_SQRT_2; // Butterworth Q
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 + cos_w0) * 0.5) / a0;
        self.b1 = -(1.0 + cos_w0) / a0;
        self.b2 = ((1.0 + cos_w0) * 0.5) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    #[inline]
    pub fn process_sample(&mut self, input: f32) -> f32 {
        if self.cutoff_hz <= 0.0 {
            return input;
        }
        let y = self.b0 * input + self.z1;
        self.z1 = self.b1 * input - self.a1 * y + self.z2;
        self.z2 = self.b2 * input - self.a2 * y;
        y
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        if self.cutoff_hz <= 0.0 {
            return;
        }
        for x in samples.iter_mut() {
            *x = self.process_sample(*x);
        }
    }
}

pub struct NoiseGate {
    sample_rate: f32,
    threshold_db: f32,
    is_open: bool,
    hold_samples_left: usize,
    gain: f32,
    env: f32,
}

impl NoiseGate {
    pub fn new(sample_rate: u32, threshold_db: f32) -> Self {
        Self {
            sample_rate: sample_rate.max(1) as f32,
            threshold_db,
            is_open: false,
            hold_samples_left: 0,
            gain: 0.0,
            env: 0.0,
        }
    }

    pub fn set_params(&mut self, sample_rate: u32, threshold_db: f32) {
        self.sample_rate = sample_rate.max(1) as f32;
        self.threshold_db = threshold_db;
    }

    /// Processes buffer in place and returns `true` if the gate was active at any point in the chunk.
    pub fn process_in_place(&mut self, samples: &mut [f32]) -> bool {
        if samples.is_empty() {
            return self.gain > 0.001 || self.is_open;
        }
        if self.threshold_db <= -99.5 {
            self.is_open = true;
            self.gain = 1.0;
            return true;
        }

        let open_lin = db_to_linear(self.threshold_db);
        let close_lin = db_to_linear(self.threshold_db - 3.0);
        let hold_total = (0.320 * self.sample_rate) as usize;
        let lookahead = (0.012 * self.sample_rate) as usize;
        let attack_step = 1.0 / (0.0015 * self.sample_rate).max(1.0);
        let release_step = 1.0 / (0.220 * self.sample_rate).max(1.0);
        let env_att = (-1.0 / (0.0015 * self.sample_rate).max(1.0)).exp();
        let env_rel = (-1.0 / (0.050 * self.sample_rate).max(1.0)).exp();

        // Zero-latency chunk-local lookahead so word-initial plosives trigger open slightly before peak arrival.
        let n = samples.len();
        let mut pre_open = vec![false; n];
        let mut samples_until_loud = usize::MAX;
        for i in (0..n).rev() {
            if samples[i].abs() >= open_lin {
                samples_until_loud = 0;
            } else {
                samples_until_loud = samples_until_loud.saturating_add(1);
            }
            if samples_until_loud <= lookahead {
                pre_open[i] = true;
            }
        }

        let mut any_active = false;
        for (i, x) in samples.iter_mut().enumerate() {
            let abs_x = x.abs();
            if abs_x > self.env {
                self.env = env_att * self.env + (1.0 - env_att) * abs_x;
            } else {
                self.env = env_rel * self.env + (1.0 - env_rel) * abs_x;
            }

            if self.env >= open_lin || pre_open[i] {
                self.is_open = true;
                self.hold_samples_left = hold_total;
            } else if self.is_open {
                if self.env >= close_lin {
                    self.hold_samples_left = hold_total;
                } else if self.hold_samples_left > 0 {
                    self.hold_samples_left -= 1;
                } else {
                    self.is_open = false;
                }
            }

            if self.is_open {
                self.gain = (self.gain + attack_step).min(1.0);
            } else {
                self.gain = (self.gain - release_step).max(0.0);
            }

            if self.gain > 0.001 {
                any_active = true;
            }
            *x *= self.gain;
        }
        any_active
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_open(&self) -> bool {
        self.is_open
    }
}

pub struct BiquadHighShelf {
    sample_rate: f32,
    freq_hz: f32,
    gain_db: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadHighShelf {
    pub fn new(sample_rate: u32, freq_hz: f32, gain_db: f32) -> Self {
        let mut s = Self {
            sample_rate: sample_rate.max(1) as f32,
            freq_hz: -1.0,
            gain_db: 0.0,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_params(sample_rate, freq_hz, gain_db);
        s
    }

    pub fn set_params(&mut self, sample_rate: u32, freq_hz: f32, gain_db: f32) {
        let sr = sample_rate.max(1) as f32;
        if (self.sample_rate - sr).abs() < 0.5
            && (self.freq_hz - freq_hz).abs() < 0.5
            && (self.gain_db - gain_db).abs() < 0.02
        {
            return;
        }
        self.sample_rate = sr;
        self.freq_hz = freq_hz;
        self.gain_db = gain_db;

        if gain_db.abs() < 0.05 || freq_hz <= 0.0 || freq_hz >= sr * 0.48 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }

        let sr64 = sr as f64;
        let a = 10.0_f64.powf(gain_db as f64 / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * (freq_hz as f64) / sr64;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 * std::f64::consts::FRAC_1_SQRT_2; // slope S = 1.0
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        self.b0 = (b0 / a0) as f32;
        self.b1 = (b1 / a0) as f32;
        self.b2 = (b2 / a0) as f32;
        self.a1 = (a1 / a0) as f32;
        self.a2 = (a2 / a0) as f32;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        if self.gain_db.abs() < 0.05 {
            return;
        }
        for x in samples.iter_mut() {
            let input = *x;
            let y = self.b0 * input + self.z1;
            self.z1 = self.b1 * input - self.a1 * y + self.z2;
            self.z2 = self.b2 * input - self.a2 * y;
            *x = y;
        }
    }
}

/// First-order 20 Hz DC blocker to remove HiFi-GAN bias drift before SOLA correlation.
pub struct DcBlocker {
    r: f32,
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    pub fn new(sample_rate: u32) -> Self {
        let mut s = Self {
            r: 0.997,
            prev_x: 0.0,
            prev_y: 0.0,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(1) as f32;
        self.r = (1.0 - (2.0 * PI * 20.0) / sr).clamp(0.95, 0.9995);
    }

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let r = self.r;
        let mut px = self.prev_x;
        let mut py = self.prev_y;
        for x in samples.iter_mut() {
            let cur = *x;
            let y = cur - px + r * py;
            px = cur;
            py = y;
            *x = y;
        }
        self.prev_x = px;
        self.prev_y = py;
    }
}

/// Transparent soft-knee 2.5:1 vocal compressor (-14 dBFS threshold, 6 dB knee).
pub struct VocalCompressor {
    sample_rate: f32,
    env: f32,
    att_coeff: f32,
    rel_coeff: f32,
}

impl VocalCompressor {
    pub fn new(sample_rate: u32) -> Self {
        let mut s = Self {
            sample_rate: 0.0,
            env: 0.0,
            att_coeff: 0.9,
            rel_coeff: 0.99,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(1) as f32;
        if (self.sample_rate - sr).abs() < 0.5 {
            return;
        }
        self.sample_rate = sr;
        self.att_coeff = (-1.0 / (0.008 * sr).max(1.0)).exp();
        self.rel_coeff = (-1.0 / (0.080 * sr).max(1.0)).exp();
    }

    pub fn reset(&mut self) {
        self.env = 0.0;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        const THRESH_DB: f32 = -14.0;
        const RATIO: f32 = 2.5;
        const KNEE_DB: f32 = 6.0;
        let half_knee = KNEE_DB * 0.5;
        let slope = 1.0 - 1.0 / RATIO;

        for x in samples.iter_mut() {
            let level = x.abs().max(1e-6);
            if level > self.env {
                self.env = self.att_coeff * self.env + (1.0 - self.att_coeff) * level;
            } else {
                self.env = self.rel_coeff * self.env + (1.0 - self.rel_coeff) * level;
            }

            let env_db = 20.0 * self.env.max(1e-6).log10();
            let over = env_db - THRESH_DB;
            let reduction_db = if over <= -half_knee {
                0.0
            } else if over < half_knee {
                let t = over + half_knee;
                -slope * (t * t) / (2.0 * KNEE_DB)
            } else {
                -slope * over
            };

            if reduction_db < -0.001 {
                *x *= db_to_linear(reduction_db);
            }
        }
    }
}

pub fn apply_gain_ramped(samples: &mut [f32], prev_gain: &mut f32, target_gain: f32) {
    if samples.is_empty() {
        *prev_gain = target_gain;
        return;
    }
    if (*prev_gain - target_gain).abs() > 1e-4 {
        let start = *prev_gain;
        let n = samples.len() as f32;
        for (i, x) in samples.iter_mut().enumerate() {
            let t = (i as f32 + 1.0) / n;
            *x *= start + (target_gain - start) * t;
        }
    } else if (target_gain - 1.0).abs() > 1e-3 {
        for x in samples.iter_mut() {
            *x *= target_gain;
        }
    }
    *prev_gain = target_gain;
}

/// Pure-Rust adaptive Wet/Dry RNNoise neural denoiser + VAD (35% blend on active speech,
/// 30% on consonant bursts/tails, 92% in steady pause).
pub struct NeuralDenoiser {
    state: Box<DenoiseState<'static>>,
    in_sr: u32,
    to_48k: StreamingSincResampler,
    from_48k: StreamingSincResampler,
    in_fifo: VecDeque<f32>,
    out_fifo: VecDeque<f32>,
    wet_mix: f32,
    last_vad: f32,
    noise_floor_rms: f32,
    speech_hold_frames: u8,
    prev_frame_raw: [f32; DenoiseState::FRAME_SIZE],
}

impl NeuralDenoiser {
    pub fn new(in_sr: u32) -> Self {
        let sr = in_sr.max(8000);
        Self {
            state: DenoiseState::new(),
            in_sr: sr,
            to_48k: StreamingSincResampler::new(sr, 48000),
            from_48k: StreamingSincResampler::new(48000, sr),
            in_fifo: VecDeque::with_capacity(4096),
            out_fifo: VecDeque::with_capacity(4096),
            wet_mix: 0.92,
            last_vad: 0.0,
            noise_floor_rms: 0.008,
            speech_hold_frames: 0,
            prev_frame_raw: [0.0; DenoiseState::FRAME_SIZE],
        }
    }

    pub fn set_sample_rate(&mut self, in_sr: u32) {
        let sr = in_sr.max(8000);
        if self.in_sr == sr {
            return;
        }
        self.in_sr = sr;
        self.to_48k = StreamingSincResampler::new(sr, 48000);
        self.from_48k = StreamingSincResampler::new(48000, sr);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.state = DenoiseState::new();
        self.to_48k.reset();
        self.from_48k.reset();
        self.in_fifo.clear();
        self.out_fifo.clear();
        self.wet_mix = 0.92;
        self.last_vad = 0.0;
        self.noise_floor_rms = 0.008;
        self.speech_hold_frames = 0;
        self.prev_frame_raw.fill(0.0);
    }

    /// Denoises `samples` in place with adaptive speech transparency, returning max VAD `0.0..=1.0`.
    pub fn process(&mut self, samples: &mut [f32]) -> f32 {
        if samples.is_empty() {
            return self.last_vad;
        }
        let target_len = samples.len();

        if self.in_sr == 48000 {
            for &s in samples.iter() {
                self.in_fifo.push_back(s);
            }
        } else {
            let res_48k = self.to_48k.process(samples);
            for s in res_48k {
                self.in_fifo.push_back(s);
            }
        }

        let mut frame_in = [0.0f32; DenoiseState::FRAME_SIZE];
        let mut frame_raw = [0.0f32; DenoiseState::FRAME_SIZE];
        let mut frame_out = [0.0f32; DenoiseState::FRAME_SIZE];
        let mut batch_48k_out = if self.in_sr != 48000 {
            Vec::with_capacity(DenoiseState::FRAME_SIZE * 4)
        } else {
            Vec::new()
        };
        let mut max_vad = 0.0f32;
        let mut processed_any = false;

        while self.in_fifo.len() >= DenoiseState::FRAME_SIZE {
            processed_any = true;
            for i in 0..DenoiseState::FRAME_SIZE {
                let s = self.in_fifo.pop_front().unwrap_or(0.0);
                frame_raw[i] = s;
                frame_in[i] = (s * 32768.0).clamp(-32768.0, 32767.0);
            }
            let frame_rms = (frame_raw.iter().map(|&x| x * x).sum::<f32>()
                / DenoiseState::FRAME_SIZE as f32)
                .sqrt();
            let vad = self.state.process_frame(&mut frame_out, &frame_in);
            max_vad = max_vad.max(vad);

            if vad < 0.15 {
                let alpha = if frame_rms < self.noise_floor_rms {
                    0.15
                } else {
                    0.008
                };
                self.noise_floor_rms = (self.noise_floor_rms * (1.0 - alpha) + frame_rms * alpha)
                    .clamp(0.0002, 0.05);
            }

            let consonant_burst = frame_rms > 0.005 && frame_rms > self.noise_floor_rms * 2.8;
            let target_wet = if vad >= 0.20 {
                self.speech_hold_frames = 18; // 180 ms consonant/tail protection
                0.35
            } else if self.speech_hold_frames > 0 || consonant_burst {
                self.speech_hold_frames = self.speech_hold_frames.saturating_sub(1);
                0.30
            } else {
                0.92
            };
            let slew = if target_wet < self.wet_mix { 0.85 } else { 0.10 };
            self.wet_mix += (target_wet - self.wet_mix) * slew;
            let wet = self.wet_mix;
            let dry = 1.0 - wet;

            if self.in_sr == 48000 {
                for i in 0..DenoiseState::FRAME_SIZE {
                    let v = frame_out[i];
                    let dn = if v.is_finite() {
                        (v * (1.0 / 32768.0)).clamp(-1.5, 1.5)
                    } else {
                        0.0
                    };
                    self.out_fifo.push_back(self.prev_frame_raw[i] * dry + dn * wet);
                }
            } else {
                for i in 0..DenoiseState::FRAME_SIZE {
                    let v = frame_out[i];
                    let dn = if v.is_finite() {
                        (v * (1.0 / 32768.0)).clamp(-1.5, 1.5)
                    } else {
                        0.0
                    };
                    batch_48k_out.push(self.prev_frame_raw[i] * dry + dn * wet);
                }
            }
            self.prev_frame_raw = frame_raw;
        }

        if self.in_sr != 48000 && !batch_48k_out.is_empty() {
            let res_back = self.from_48k.process(&batch_48k_out);
            for s in res_back {
                self.out_fifo.push_back(s);
            }
        }

        if processed_any {
            self.last_vad = max_vad;
        }

        let avail = self.out_fifo.len();
        if avail >= target_len {
            for x in samples.iter_mut() {
                *x = self.out_fifo.pop_front().unwrap_or(0.0);
            }
        } else {
            let pad = target_len - avail;
            for i in 0..pad {
                samples[i] = 0.0;
            }
            for i in pad..target_len {
                samples[i] = self.out_fifo.pop_front().unwrap_or(0.0);
            }
        }

        self.last_vad
    }
}

/// Transparent dynamic de-esser using phase-linear 5 kHz crossover (tames harsh sibilance while keeping body intact).
pub struct DynamicDeEsser {
    sample_rate: f32,
    lp_state: f32,
    lp_alpha: f32,
    env: f32,
    att_coeff: f32,
    rel_coeff: f32,
}

impl DynamicDeEsser {
    pub fn new(sample_rate: u32) -> Self {
        let mut s = Self {
            sample_rate: 0.0,
            lp_state: 0.0,
            lp_alpha: 0.4,
            env: 0.0,
            att_coeff: 0.9,
            rel_coeff: 0.99,
        };
        s.set_sample_rate(sample_rate);
        s
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(8000) as f32;
        if (self.sample_rate - sr).abs() < 0.5 {
            return;
        }
        self.sample_rate = sr;
        let rc_dt = (2.0 * PI * 5000.0) / sr;
        self.lp_alpha = (rc_dt / (1.0 + rc_dt)).clamp(0.05, 0.90);
        self.att_coeff = (-1.0 / (0.002 * sr).max(1.0)).exp();
        self.rel_coeff = (-1.0 / (0.040 * sr).max(1.0)).exp();
    }

    pub fn reset(&mut self) {
        self.lp_state = 0.0;
        self.env = 0.0;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        const THRESH_DB: f32 = -20.0;
        for x in samples.iter_mut() {
            let input = *x;
            self.lp_state += self.lp_alpha * (input - self.lp_state);
            let lo = self.lp_state;
            let hi = input - lo;
            let level = hi.abs().max(1e-6);
            if level > self.env {
                self.env = self.att_coeff * self.env + (1.0 - self.att_coeff) * level;
            } else {
                self.env = self.rel_coeff * self.env + (1.0 - self.rel_coeff) * level;
            }
            let hi_db = 20.0 * self.env.max(1e-6).log10();
            if hi_db > THRESH_DB {
                let red_db = -((hi_db - THRESH_DB) * 0.65).min(7.5);
                let hi_gain = db_to_linear(red_db);
                *x = lo + hi * hi_gain;
            }
        }
    }
}

const SINC_TAPS: usize = 64;
const SINC_PHASES: usize = 256;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = x * 0.5;
    for k in 1..20 {
        let fk = k as f64;
        term *= (half_x / fk) * (half_x / fk);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

fn build_sinc_table(src_sr: u32, dst_sr: u32) -> Vec<[f32; SINC_TAPS]> {
    let mut table = vec![[0.0f32; SINC_TAPS]; SINC_PHASES + 1];
    if src_sr != dst_sr && src_sr > 0 && dst_sr > 0 {
        let ratio = dst_sr as f64 / src_sr as f64;
        let cutoff = if ratio < 1.0 { 0.94 * ratio } else { 0.94 };
        let half = (SINC_TAPS / 2) as isize;
        let beta = 7.0;
        let i0_beta = bessel_i0(beta);

        for p in 0..=SINC_PHASES {
            let frac = p as f64 / SINC_PHASES as f64;
            let mut sum = 0.0;
            for t in 0..SINC_TAPS {
                let offset = (t as isize - half + 1) as f64 - frac;
                let x = offset * cutoff;
                let sinc = if x.abs() < 1e-8 {
                    cutoff
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * offset)
                };
                let norm_pos = (offset / half as f64).clamp(-1.0, 1.0);
                let win = bessel_i0(beta * (1.0 - norm_pos * norm_pos).max(0.0).sqrt()) / i0_beta;
                let val = sinc * win;
                table[p][t] = val as f32;
                sum += val;
            }
            if sum.abs() > 1e-9 {
                let inv = (1.0 / sum) as f32;
                for t in 0..SINC_TAPS {
                    table[p][t] *= inv;
                }
            }
        }
    }
    table
}

#[inline]
fn eval_sinc_at(buf: &[f32], pos: f64, table: &[[f32; SINC_TAPS]], clamp_edges: bool) -> f32 {
    let half = (SINC_TAPS / 2) as isize;
    let in_len = buf.len() as isize;
    let base = pos.floor() as isize;
    let frac = pos - base as f64;
    let phase_f = frac * SINC_PHASES as f64;
    let p0 = (phase_f.floor() as usize).min(SINC_PHASES - 1);
    let alpha = (phase_f - p0 as f64) as f32;

    let k0 = &table[p0];
    let k1 = &table[p0 + 1];
    let mut acc = 0.0f32;
    for t in 0..SINC_TAPS {
        let idx = base + t as isize - half + 1;
        let s = if clamp_edges {
            buf[idx.clamp(0, in_len - 1) as usize]
        } else if idx >= 0 && idx < in_len {
            buf[idx as usize]
        } else {
            0.0
        };
        let w = k0[t] + alpha * (k1[t] - k0[t]);
        acc += s * w;
    }
    acc
}

pub struct SincResampler {
    src_sr: u32,
    dst_sr: u32,
    table: Vec<[f32; SINC_TAPS]>,
}

impl SincResampler {
    pub fn new(src_sr: u32, dst_sr: u32) -> Self {
        Self {
            src_sr,
            dst_sr,
            table: build_sinc_table(src_sr, dst_sr),
        }
    }

    pub fn matches(&self, src_sr: u32, dst_sr: u32) -> bool {
        self.src_sr == src_sr && self.dst_sr == dst_sr
    }

    pub fn resample(&self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.src_sr == self.dst_sr {
            return input.to_vec();
        }

        let out_len = ((input.len() as f64 * self.dst_sr as f64) / self.src_sr as f64).round() as usize;
        if out_len == 0 {
            return Vec::new();
        }

        let step = self.src_sr as f64 / self.dst_sr as f64;
        let mut out = Vec::with_capacity(out_len);
        for o in 0..out_len {
            out.push(eval_sinc_at(input, o as f64 * step, &self.table, true));
        }
        out
    }
}

pub struct StreamingSincResampler {
    src_sr: u32,
    dst_sr: u32,
    table: Vec<[f32; SINC_TAPS]>,
    buf: Vec<f32>,
    pos: f64,
    initialized: bool,
}

impl StreamingSincResampler {
    pub fn new(src_sr: u32, dst_sr: u32) -> Self {
        let half = (SINC_TAPS / 2) as isize;
        Self {
            src_sr,
            dst_sr,
            table: build_sinc_table(src_sr, dst_sr),
            buf: Vec::with_capacity(4096),
            pos: (half - 1) as f64,
            initialized: false,
        }
    }

    pub fn matches(&self, src_sr: u32, dst_sr: u32) -> bool {
        self.src_sr == src_sr && self.dst_sr == dst_sr
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.pos = (SINC_TAPS / 2 - 1) as f64;
        self.initialized = false;
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if self.src_sr == self.dst_sr {
            return input.to_vec();
        }

        let half = (SINC_TAPS / 2) as isize;
        if !self.initialized {
            let left_pad = (half - 1) as usize;
            self.buf.clear();
            self.buf.resize(left_pad, input[0]);
            self.pos = left_pad as f64;
            self.initialized = true;
        }
        self.buf.extend_from_slice(input);

        let step = self.src_sr as f64 / self.dst_sr as f64;
        let buf_len = self.buf.len() as isize;
        let est_out = (((input.len() as f64 * self.dst_sr as f64) / self.src_sr as f64).ceil() as usize) + 8;
        let mut out = Vec::with_capacity(est_out);

        while (self.pos.floor() as isize + half) < buf_len {
            out.push(eval_sinc_at(&self.buf, self.pos, &self.table, false));
            self.pos += step;
        }

        let keep_from = (self.pos.floor() as isize - half + 1).max(0) as usize;
        if keep_from > 0 && keep_from <= self.buf.len() {
            self.buf.drain(0..keep_from);
            self.pos -= keep_from as f64;
        }

        out
    }
}

pub struct SolaCrossfader {
    prev_tail: Vec<f32>,
    fade_len: usize,
    search_len: usize,
}

impl SolaCrossfader {
    pub fn new(fade_len: usize, search_len: usize) -> Self {
        let fade = fade_len.max(1);
        Self {
            prev_tail: vec![0.0; fade],
            fade_len: fade,
            search_len,
        }
    }

    pub fn reconfigure(&mut self, fade_len: usize, search_len: usize) {
        let fade = fade_len.max(1);
        if self.fade_len != fade {
            self.fade_len = fade;
            self.prev_tail.resize(fade, 0.0);
        }
        self.search_len = search_len;
    }

    pub fn reset(&mut self) {
        self.prev_tail.fill(0.0);
    }

    /// Crossfades `candidate` (slice covering `[search + chunk + fade]`) to emit `chunk_len` click-free samples.
    pub fn process(&mut self, candidate: &[f32], chunk_len: usize) -> Vec<f32> {
        if chunk_len == 0 {
            return Vec::new();
        }
        let fade = self.fade_len.min(chunk_len);
        if candidate.len() < chunk_len {
            let mut out = vec![0.0; chunk_len];
            let copy_len = candidate.len();
            out[..copy_len].copy_from_slice(candidate);
            self.prev_tail.fill(0.0);
            return out;
        }

        let max_search = candidate
            .len()
            .saturating_sub(chunk_len + fade)
            .min(self.search_len);
        let center = max_search / 2;

        let prev_mean: f32 = self.prev_tail[..fade].iter().sum::<f32>() / fade as f32;
        let mut prev_var = 0.0f32;
        for i in 0..fade {
            let d = self.prev_tail[i] - prev_mean;
            prev_var += d * d;
        }

        let from_silence = prev_var < 1e-7;
        let (best_offset, best_zncc) = if from_silence || max_search == 0 {
            (center, 0.0f32)
        } else {
            let mut best_idx = center;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_raw_zncc = 0.0f32;
            let prev_norm = prev_var.sqrt();
            let half_span = (center.max(1)) as f32;

            for off in 0..=max_search {
                let slice = &candidate[off..off + fade];
                let cand_mean: f32 = slice.iter().sum::<f32>() / fade as f32;
                let mut dot = 0.0f32;
                let mut cand_var = 0.0f32;
                for i in 0..fade {
                    let dp = self.prev_tail[i] - prev_mean;
                    let dc = slice[i] - cand_mean;
                    dot += dp * dc;
                    cand_var += dc * dc;
                }
                let denom = prev_norm * cand_var.sqrt() + 1e-8;
                let zncc = dot / denom;
                let dist = (off as f32 - center as f32) / half_span;
                let score = zncc * (1.0 - 0.015 * dist * dist);
                if score > best_score {
                    best_score = score;
                    best_raw_zncc = zncc;
                    best_idx = off;
                }
            }
            (best_idx, best_raw_zncc)
        };

        let eff_fade = if from_silence { fade.min(144) } else { fade };
        let mut out = Vec::with_capacity(chunk_len);
        if from_silence {
            for i in 0..eff_fade {
                let theta = 0.5 * PI * (i as f32 + 0.5) / eff_fade as f32;
                let w_in = theta.sin().powi(2);
                out.push(candidate[best_offset + i] * w_in);
            }
        } else {
            let rho = best_zncc.clamp(0.0, 1.0);
            for i in 0..eff_fade {
                let t = (i as f32 + 0.5) / eff_fade as f32;
                let b = 0.5 - 0.5 * (PI * t).cos();
                let a = 1.0 - b;
                let norm = (a * a + b * b + 2.0 * rho * a * b).sqrt().max(1e-4);
                out.push(self.prev_tail[i] * (a / norm) + candidate[best_offset + i] * (b / norm));
            }
        }
        if chunk_len > eff_fade {
            out.extend_from_slice(&candidate[best_offset + eff_fade..best_offset + chunk_len]);
        }

        // Store next overlap tail
        let tail_start = best_offset + chunk_len;
        for i in 0..self.fade_len {
            self.prev_tail[i] = candidate.get(tail_start + i).copied().unwrap_or(0.0);
        }

        out
    }

    /// Emits a click-free raised-cosine fade-out from `prev_tail` to silence when NoiseGate closes.
    pub fn drain_fade_out(&mut self, chunk_len: usize) -> Vec<f32> {
        if chunk_len == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; chunk_len];
        let fade = self.fade_len.min(chunk_len);
        let energy: f32 = self.prev_tail[..fade].iter().map(|&x| x * x).sum();
        if energy > 1e-8 {
            for i in 0..fade {
                let theta = 0.5 * PI * (i as f32 + 0.5) / fade as f32;
                let w_out = theta.cos().powi(2);
                out[i] = self.prev_tail[i] * w_out;
            }
        }
        self.prev_tail.fill(0.0);
        out
    }
}

pub fn apply_rms_envelope_match(
    input_ref: &[f32],
    output: &mut [f32],
    rms_mix_rate: f32,
    prev_scale: &mut f32,
) {
    if input_ref.is_empty() || output.is_empty() || rms_mix_rate <= 0.001 {
        *prev_scale = 1.0;
        return;
    }
    const BLOCKS: usize = 16;
    let rate = rms_mix_rate.clamp(0.0, 1.0);
    let out_len = output.len();
    let in_len = input_ref.len();
    let pad = (in_len / BLOCKS).min(480);
    let mut cur_scale = prev_scale.clamp(0.06, 2.2);

    for b in 0..BLOCKS {
        let out_start = (b * out_len) / BLOCKS;
        let out_end = ((b + 1) * out_len) / BLOCKS;
        let in_start = (b * in_len) / BLOCKS;
        let in_end = ((b + 1) * in_len) / BLOCKS;
        if out_end <= out_start || in_end <= in_start {
            continue;
        }

        // Dilate reference window slightly (±10 ms max) so plosive onsets under SOLA jitter are never missed
        let d_start = in_start.saturating_sub(pad);
        let d_end = (in_end + pad).min(in_len);
        let in_slice = &input_ref[d_start..d_end];
        let out_slice = &mut output[out_start..out_end];

        let rms_in =
            (in_slice.iter().map(|&x| x * x).sum::<f32>() / in_slice.len() as f32).sqrt();
        let rms_out =
            (out_slice.iter().map(|&x| x * x).sum::<f32>() / out_slice.len() as f32).sqrt();

        let target_scale = if rms_out > 1e-5 {
            let rms_in_eff = rms_in.max(0.0015);
            (rms_in_eff / rms_out).powf(rate).clamp(0.06, 2.2)
        } else {
            1.0
        };

        let ramp_len = if target_scale > cur_scale {
            out_slice.len().min(96).max(1)
        } else {
            out_slice.len().max(1)
        };
        let ramp_f = ramp_len as f32;
        for (i, sample) in out_slice.iter_mut().enumerate() {
            let t = ((i + 1) as f32 / ramp_f).min(1.0);
            let gain = cur_scale + (target_scale - cur_scale) * t;
            *sample *= gain;
        }
        cur_scale = target_scale;
    }

    *prev_scale = cur_scale;
}

pub fn soft_limit_in_place(samples: &mut [f32]) {
    const THRESH: f32 = 0.891_250_9; // -1 dBFS
    const CEIL: f32 = 0.995; // -0.04 dBFS true-peak ceiling
    const HEADROOM: f32 = CEIL - THRESH;
    for x in samples.iter_mut() {
        let v = *x;
        let abs_v = v.abs();
        if abs_v > THRESH {
            let excess = (abs_v - THRESH) / HEADROOM;
            *x = v.signum() * (THRESH + HEADROOM * excess.tanh());
        }
    }
}

pub fn clean_f0_contour(f0: &mut [f32], apply_median: bool) {
    let n = f0.len();
    if n < 3 {
        return;
    }

    // Step A: remove isolated single-frame voiced spikes ([unvoiced, voiced, unvoiced]) BEFORE bridging
    let step_a = f0.to_vec();
    for i in 0..n {
        if step_a[i] > 0.0 {
            let prev_v = i > 0 && step_a[i - 1] > 0.0;
            let next_v = i + 1 < n && step_a[i + 1] > 0.0;
            if !prev_v && !next_v {
                f0[i] = 0.0;
            }
        }
    }

    // Step B: bridge micro-dropouts in log2(Hz) without smearing crisp 20ms voiceless stops on RMVPE
    let pre = f0.to_vec();
    let mut i = 0;
    while i < n {
        if apply_median {
            if i + 2 < n && pre[i] > 1.0 && pre[i + 1] <= 0.0 && pre[i + 2] > 1.0 {
                let ratio = pre[i + 2] / pre[i];
                if (0.81..=1.23).contains(&ratio) {
                    f0[i + 1] = 2.0_f32.powf(0.5 * (pre[i].log2() + pre[i + 2].log2()));
                }
            } else if i + 3 < n
                && pre[i] > 1.0
                && pre[i + 1] <= 0.0
                && pre[i + 2] <= 0.0
                && pre[i + 3] > 1.0
            {
                let ratio = pre[i + 3] / pre[i];
                if (0.81..=1.23).contains(&ratio) {
                    let l0 = pre[i].log2();
                    let l3 = pre[i + 3].log2();
                    f0[i + 1] = 2.0_f32.powf(l0 * (2.0 / 3.0) + l3 * (1.0 / 3.0));
                    f0[i + 2] = 2.0_f32.powf(l0 * (1.0 / 3.0) + l3 * (2.0 / 3.0));
                }
            }
        } else if i + 2 < n && pre[i] > 1.0 && pre[i + 1] <= 0.0 && pre[i + 2] > 1.0 {
            let ratio = pre[i + 2] / pre[i];
            if (0.88..=1.14).contains(&ratio) {
                f0[i + 1] = 2.0_f32.powf(0.5 * (pre[i].log2() + pre[i + 2].log2()));
            }
        }
        i += 1;
    }

    // Step C + D: 5-point voiced median filter + gentle 3-tap log2 smoothing only when enabled
    // (disabled on high-quality RMVPE paths so natural vocal vibrato stays intact).
    if apply_median {
        let orig = f0.to_vec();
        let mut window = Vec::with_capacity(5);
        for i in 0..n {
            if orig[i] <= 0.0 {
                continue;
            }
            window.clear();
            let lo = i.saturating_sub(2);
            let hi = (i + 2).min(n - 1);
            for &v in &orig[lo..=hi] {
                if v > 0.0 {
                    window.push(v);
                }
            }
            if window.len() >= 3 {
                window.sort_by(|x, y| x.total_cmp(y));
                f0[i] = window[window.len() / 2];
            }
        }

        let post_med = f0.to_vec();
        for i in 1..n - 1 {
            let a = post_med[i - 1];
            let b = post_med[i];
            let c = post_med[i + 1];
            if a > 0.0 && b > 0.0 && c > 0.0 {
                let ra = a / b;
                let rc = c / b;
                if (0.86..=1.16).contains(&ra) && (0.86..=1.16).contains(&rc) {
                    f0[i] = 2.0_f32.powf(0.2 * a.log2() + 0.6 * b.log2() + 0.2 * c.log2());
                }
            }
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn median_filter_f0(f0: &mut [f32]) {
    clean_f0_contour(f0, true);
}

pub fn quantize_f0_rvc(f0_hz: &[f32]) -> Vec<i64> {
    const F0_MIN: f32 = 50.0;
    const F0_MAX: f32 = 1100.0;
    let mel_min = 1127.0 * (1.0 + F0_MIN / 700.0).ln();
    let mel_max = 1127.0 * (1.0 + F0_MAX / 700.0).ln();
    let span = mel_max - mel_min;

    f0_hz
        .iter()
        .map(|&f| {
            if f <= 0.0 {
                1
            } else {
                let mel = 1127.0 * (1.0 + f / 700.0).ln();
                let q = ((mel - mel_min) * 254.0 / span + 1.0).round();
                q.clamp(1.0, 255.0) as i64
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpf_attenuates_dc_and_low_rumble() {
        let mut hpf = BiquadHighPass::new(16000, 100.0);
        let mut dc = vec![0.5f32; 4000];
        hpf.process_in_place(&mut dc);
        assert!(dc[3999].abs() < 0.01);

        // Pass 1 kHz tone cleanly
        let mut hpf2 = BiquadHighPass::new(16000, 100.0);
        let mut tone: Vec<f32> = (0..1600)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / 16000.0).sin())
            .collect();
        hpf2.process_in_place(&mut tone);
        let rms = (tone[800..].iter().map(|x| x * x).sum::<f32>() / 800.0).sqrt();
        assert!(rms > 0.65);
    }

    #[test]
    fn noise_gate_skips_silence_and_opens_on_signal() {
        let mut gate = NoiseGate::new(16000, -40.0);
        let mut silence = vec![0.0001f32; 1600];
        assert!(!gate.process_in_place(&mut silence));
        assert!(!gate.is_open());

        let mut loud = vec![0.25f32; 1600];
        assert!(gate.process_in_place(&mut loud));
        assert!(gate.is_open());
        assert!(loud[1599] > 0.20);
    }

    #[test]
    fn sinc_resampler_preserves_sine_frequency() {
        let resampler = SincResampler::new(48000, 16000);
        let input: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 48000.0).sin())
            .collect();
        let out = resampler.resample(&input);
        assert_eq!(out.len(), 1600);
        let max_err = out[100..1500]
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let i = k + 100;
                let expected = (2.0 * PI * 440.0 * i as f32 / 16000.0).sin();
                (v - expected).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "max_err={max_err}");
    }

    #[test]
    fn sola_aligns_phase_without_discontinuity() {
        let sr = 48000.0;
        let freq = 200.0;
        let fade = 480;
        let search = 240;
        let chunk = 2400;

        let mut sola = SolaCrossfader::new(fade, search);
        let block1: Vec<f32> = (0..chunk + fade + search)
            .map(|i| (2.0 * PI * freq * i as f32 / sr).sin())
            .collect();
        let _out1 = sola.process(&block1, chunk);

        // Shift phase by 70 samples in block2 so SOLA must align back onto continuous phase
        let phase_shift = 70;
        let block2: Vec<f32> = (0..chunk + fade + search)
            .map(|i| (2.0 * PI * freq * (chunk + i - phase_shift) as f32 / sr).sin())
            .collect();
        let out2 = sola.process(&block2, chunk);
        assert_eq!(out2.len(), chunk);

        // Check sample-to-sample jump across crossfade is small (no click)
        let max_step = out2
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.05, "unexpected click step={max_step}");
    }

    #[test]
    fn soft_limiter_stays_under_one() {
        let mut buf = vec![-5.0, -1.5, 0.5, 1.5, 10.0];
        soft_limit_in_place(&mut buf);
        for &v in &buf {
            assert!(v.abs() < 1.0);
        }
    }

    #[test]
    fn median_filter_and_rvc_f0_quantization() {
        let mut f0 = vec![200.0, 400.0, 202.0, 203.0, 204.0];
        median_filter_f0(&mut f0);
        assert!(f0[1] >= 200.0 && f0[1] <= 205.0, "octave spike not removed: {}", f0[1]);

        let q = quantize_f0_rvc(&[0.0, 50.0, 220.0, 1100.0]);
        assert_eq!(q[0], 1);
        assert_eq!(q[1], 1);
        assert!(q[2] > 50 && q[2] < 200);
        assert_eq!(q[3], 255);
    }

    #[test]
    fn streaming_resampler_has_no_chunk_boundary_click() {
        let mut rs = StreamingSincResampler::new(48000, 16000);
        let chunk_len = 5760; // 120 ms at 48 kHz
        let freq = 330.0f32;
        let c1: Vec<f32> = (0..chunk_len)
            .map(|i| (2.0 * PI * freq * i as f32 / 48000.0).sin())
            .collect();
        let c2: Vec<f32> = (chunk_len..chunk_len * 2)
            .map(|i| (2.0 * PI * freq * i as f32 / 48000.0).sin())
            .collect();

        let o1 = rs.process(&c1);
        let o2 = rs.process(&c2);
        let boundary_jump = (o2[0] - *o1.last().unwrap()).abs();
        let expected_step = 2.0 * PI * freq / 16000.0;
        assert!(
            boundary_jump < expected_step * 1.35,
            "boundary_jump={boundary_jump} expected_step={expected_step}"
        );
    }

    #[test]
    fn sola_drain_fade_out_eliminates_gate_click() {
        let mut sola = SolaCrossfader::new(240, 120);
        let block: Vec<f32> = vec![0.4; 2400 + 240 + 120];
        let _ = sola.process(&block, 2400);

        let faded = sola.drain_fade_out(2400);
        assert_eq!(faded.len(), 2400);
        assert!(faded[0] > 0.35);
        assert_eq!(faded[2399], 0.0);
        let max_step = faded
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.01, "click on gate fade-out max_step={max_step}");
    }

    #[test]
    fn high_shelf_clarity_boosts_high_frequencies() {
        let mut shelf_low = BiquadHighShelf::new(48000, 3800.0, 4.0);
        let mut low: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 200.0 * i as f32 / 48000.0).sin())
            .collect();
        shelf_low.process_in_place(&mut low);
        let rms_low = (low[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();

        let mut shelf_hi = BiquadHighShelf::new(48000, 3800.0, 4.0);
        let mut hi: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 8000.0 * i as f32 / 48000.0).sin())
            .collect();
        shelf_hi.process_in_place(&mut hi);
        let rms_hi = (hi[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();

        assert!(rms_hi > rms_low * 1.35, "rms_hi={rms_hi} rms_low={rms_low}");
    }

    #[test]
    fn clean_f0_removes_isolated_spike_and_octave_jump() {
        let mut f0 = vec![0.0, 220.0, 0.0, 200.0, 202.0, 405.0, 203.0, 204.0, 0.0];
        clean_f0_contour(&mut f0, true);
        assert_eq!(f0[1], 0.0); // isolated chirp zeroed
        assert!(f0[5] < 220.0, "octave jump should be fixed: {}", f0[5]);
    }

    #[test]
    fn rms_envelope_match_tracks_dynamics_smoothly() {
        let input_ref = vec![0.2f32; 800];
        let mut out = vec![0.1f32; 800];
        let mut prev_scale = 1.0f32;
        apply_rms_envelope_match(&input_ref, &mut out, 1.0, &mut prev_scale);
        assert!((prev_scale - 2.0).abs() < 0.05);
        assert!((out[799] - 0.2).abs() < 0.02);
    }

    #[test]
    fn dc_blocker_removes_offset_and_passes_voice() {
        let mut dc = DcBlocker::new(48000);
        let mut sig = vec![0.35f32; 4800];
        dc.process_in_place(&mut sig);
        assert!(sig[4799].abs() < 0.01, "DC not removed: {}", sig[4799]);

        let mut dc2 = DcBlocker::new(48000);
        let mut voice: Vec<f32> = (0..4800)
            .map(|i| 0.2 * (2.0 * PI * 220.0 * i as f32 / 48000.0).sin())
            .collect();
        dc2.process_in_place(&mut voice);
        let rms = (voice[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();
        assert!(rms > 0.13, "voice attenuated too much: {rms}");
    }

    #[test]
    fn vocal_compressor_tames_peaks_smoothly() {
        let mut comp = VocalCompressor::new(48000);
        let mut loud: Vec<f32> = (0..4800)
            .map(|i| 0.8 * (2.0 * PI * 220.0 * i as f32 / 48000.0).sin())
            .collect();
        comp.process_in_place(&mut loud);
        let peak = loud[2400..].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak < 0.65 && peak > 0.25, "unexpected peak={peak}");
    }

    #[test]
    fn centered_zncc_sola_locks_both_directions() {
        let sr = 48000.0;
        let freq = 200.0;
        let fade = 480;
        let search = 320;
        let chunk = 2400;

        for shift in [-50isize, 50isize] {
            let mut sola = SolaCrossfader::new(fade, search);
            let b1: Vec<f32> = (0..chunk + fade + search)
                .map(|i| (2.0 * PI * freq * i as f32 / sr).sin())
                .collect();
            let _ = sola.process(&b1, chunk);

            let b2: Vec<f32> = (0..chunk + fade + search)
                .map(|i| {
                    let t = chunk as isize + i as isize - (search as isize / 2) + shift;
                    (2.0 * PI * freq * t as f32 / sr).sin()
                })
                .collect();
            let o2 = sola.process(&b2, chunk);
            let max_step = o2.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
            assert!(max_step < 0.05, "shift={shift} click step={max_step}");
        }
    }

    #[test]
    fn log_f0_smoothing_preserves_pitch_ratios() {
        // Without median filter, natural human vibrato is left completely untouched
        let mut vib = vec![200.0, 212.0, 200.0];
        clean_f0_contour(&mut vib, false);
        assert!((vib[1] - 212.0).abs() < 1e-4);

        // With median filter enabled, Step D smooths gently in log2 semitone space
        let mut f0 = vec![100.0, 200.0, 400.0];
        clean_f0_contour(&mut f0, true);
        assert!((f0[1] - 200.0).abs() < 1e-4);

        let mut oct = vec![200.0, 200.0, 200.0, 220.0, 240.0, 240.0, 240.0];
        clean_f0_contour(&mut oct, true);
        let expected = 2.0_f32.powf(0.2 * 200.0f32.log2() + 0.6 * 220.0f32.log2() + 0.2 * 240.0f32.log2());
        assert!((oct[3] - expected).abs() < 1e-3);
    }

    #[test]
    fn gain_ramp_is_click_free() {
        let mut buf = vec![0.5f32; 480];
        let mut prev = 1.0f32;
        apply_gain_ramped(&mut buf, &mut prev, 1.5);
        assert!((prev - 1.5).abs() < 1e-6);
        assert!((buf[0] - 0.50052).abs() < 0.002);
        assert!((buf[479] - 0.75).abs() < 0.002);
    }

    #[test]
    fn neural_denoiser_suppresses_noise_and_preserves_length() {
        let mut denoiser = NeuralDenoiser::new(48000);
        let mut noise: Vec<f32> = (0..5760)
            .map(|i| {
                // Pseudo-random stationary broadband hiss
                let x = ((i as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 16) as f32
                    / 65535.0;
                (x - 0.5) * 0.04
            })
            .collect();
        let in_rms = (noise.iter().map(|x| x * x).sum::<f32>() / noise.len() as f32).sqrt();
        let vad = denoiser.process(&mut noise);
        assert_eq!(noise.len(), 5760);
        assert!(noise.iter().all(|x| x.is_finite()));
        let out_rms = (noise[2880..].iter().map(|x| x * x).sum::<f32>() / 2880.0).sqrt();
        assert!(out_rms < in_rms * 0.65, "denoiser didn't attenuate noise: in={in_rms} out={out_rms} vad={vad}");
    }

    #[test]
    fn adaptive_denoiser_preserves_voice_clarity() {
        let mut denoiser = NeuralDenoiser::new(48000);
        let mut voice: Vec<f32> = (0..5760)
            .map(|i| {
                let t = i as f32 / 48000.0;
                0.22 * (2.0 * PI * 220.0 * t).sin() + 0.08 * (2.0 * PI * 880.0 * t).sin()
            })
            .collect();
        let in_rms = (voice[2880..].iter().map(|x| x * x).sum::<f32>() / 2880.0).sqrt();
        let _vad = denoiser.process(&mut voice);
        let out_rms = (voice[2880..].iter().map(|x| x * x).sum::<f32>() / 2880.0).sqrt();
        assert!(out_rms > in_rms * 0.70, "denoiser crushed clean voice: in={in_rms} out={out_rms}");
    }

    #[test]
    fn deesser_tames_sibilants_and_preserves_vowels() {
        let mut ds = DynamicDeEsser::new(48000);
        let mut vowel: Vec<f32> = (0..4800)
            .map(|i| 0.35 * (2.0 * PI * 250.0 * i as f32 / 48000.0).sin())
            .collect();
        ds.process_in_place(&mut vowel);
        let vowel_rms = (vowel[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();
        assert!(vowel_rms > 0.23, "deesser attenuated low vowel: {vowel_rms}");

        let mut ds2 = DynamicDeEsser::new(48000);
        let mut sibilant: Vec<f32> = (0..4800)
            .map(|i| 0.40 * (2.0 * PI * 8000.0 * i as f32 / 48000.0).sin())
            .collect();
        let raw_rms = (sibilant[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();
        ds2.process_in_place(&mut sibilant);
        let sib_rms = (sibilant[2400..].iter().map(|x| x * x).sum::<f32>() / 2400.0).sqrt();
        assert!(sib_rms < raw_rms * 0.85, "deesser didn't tame 8kHz sibilant: raw={raw_rms} sib={sib_rms}");
    }

    #[test]
    fn clean_f0_bridges_micro_dropouts_and_kills_3frame_octave_flip() {
        let mut f0 = vec![200.0, 200.0, 0.0, 0.0, 204.0, 405.0, 408.0, 205.0, 205.0];
        clean_f0_contour(&mut f0, true);
        assert!(f0[2] > 195.0 && f0[3] > 195.0, "2-frame gap not bridged: {:?}", f0);
        assert!(f0[5] < 220.0 && f0[6] < 220.0, "octave jump survived: {:?}", f0);
    }

    #[test]
    fn noise_gate_holds_word_tails_smoothly() {
        let mut gate = NoiseGate::new(16000, -40.0);
        let mut loud = vec![0.25f32; 1600]; // 100 ms speech
        assert!(gate.process_in_place(&mut loud));
        // 150 ms of quiet tail should still be held open (hold = 220 ms)
        let mut tail = vec![0.0005f32; 2400];
        assert!(gate.process_in_place(&mut tail));
        assert!(gate.is_open());
    }

    #[test]
    fn adaptive_denoiser_protects_voiceless_consonant_burst_above_floor() {
        let mut denoiser = NeuralDenoiser::new(48000);
        // Settle noise floor at quiet room level (~0.0002)
        let mut silence: Vec<f32> = (0..19200)
            .map(|i| if i % 2 == 0 { 0.0002 } else { -0.0002 })
            .collect();
        let _ = denoiser.process(&mut silence);

        // Unvoiced high-frequency sibilant/plosive burst (-26 dBFS = 0.05 rms) that triggers low VAD
        let mut burst: Vec<f32> = (0..2880)
            .map(|i| 0.07 * (2.0 * PI * 7500.0 * i as f32 / 48000.0).sin())
            .collect();
        let raw_rms = (burst[960..].iter().map(|x| x * x).sum::<f32>() / 1920.0).sqrt();
        let _ = denoiser.process(&mut burst);
        let out_rms = (burst[960..].iter().map(|x| x * x).sum::<f32>() / 1920.0).sqrt();
        assert!(
            out_rms > raw_rms * 0.65,
            "denoiser crushed voiceless consonant burst: raw={raw_rms} out={out_rms}"
        );
    }

    #[test]
    fn rms_envelope_match_attenuates_quiet_whisper_geometrically() {
        let input_ref = vec![0.006f32; 800]; // ~ -44 dBFS whisper
        let mut out = vec![0.20f32; 800]; // ~ -14 dBFS RVC output
        let mut prev_scale = 1.0f32;
        apply_rms_envelope_match(&input_ref, &mut out, 0.5, &mut prev_scale);
        assert!(
            prev_scale < 0.22,
            "whisper was not attenuated geometrically: prev_scale={prev_scale}"
        );
    }

    #[test]
    fn noise_gate_preroll_preserves_word_onset_plosive() {
        let mut gate = NoiseGate::new(48000, -50.0);
        // 50 ms silence followed immediately by 15 ms -20 dBFS plosive burst
        let sil_len = 2400;
        let mut buf = vec![0.0f32; sil_len];
        buf.extend(vec![0.10f32; 720]);
        assert!(gate.process_in_place(&mut buf));
        assert!(
            buf[sil_len] >= 0.09,
            "plosive onset sample was clipped by gate: {}",
            buf[sil_len]
        );
    }

    #[test]
    fn sola_from_silence_does_not_fade_away_54ms_onset() {
        let fade = 2592; // 54 ms @ 48 kHz
        let search = 768;
        let chunk = 7680; // 160 ms
        let mut sola = SolaCrossfader::new(fade, search);
        let cand = vec![0.5f32; chunk + fade + search];
        let out = sola.process(&cand, chunk);
        assert!(
            out[144] >= 0.49,
            "onset was overly faded out after silence: out[144]={}",
            out[144]
        );
    }

    #[test]
    fn neural_denoiser_wet_dry_has_no_10ms_comb_echo() {
        // Impulse at sample 960 undergoes 480-sample RNNoise overlap-add delay -> both wet and
        // delayed dry paths land cleanly at sample ~1440 (no early dry peak at 960, no echo at 1920).
        let mut denoiser = NeuralDenoiser::new(48000);
        let mut sig = vec![0.0f32; 2880];
        sig[960] = 0.25;
        let _ = denoiser.process(&mut sig);
        let early_dry = sig[920..1000].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let aligned_peak = sig[1400..1500].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let late_echo = sig[1880..1960].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(
            aligned_peak > 0.05 && early_dry < aligned_peak * 0.15 && late_echo < aligned_peak * 0.25,
            "comb offset detected: early_dry={early_dry} aligned={aligned_peak} late_echo={late_echo}"
        );
    }

    #[test]
    fn sola_energy_preserving_on_uncorrelated_whisper() {
        let fade = 480;
        let search = 240;
        let chunk = 1920;
        let mut sola = SolaCrossfader::new(fade, search);
        // Chunk 1: +0.20, Chunk 2: orthogonal-ish / inverted -0.20 -> energy-preserving blend
        let c1 = vec![0.20f32; chunk + fade + search];
        let _ = sola.process(&c1, chunk);
        let mut c2 = vec![0.20f32; chunk + fade + search];
        for (i, x) in c2.iter_mut().enumerate() {
            *x = 0.20 * ((i as f32) * 0.73).sin();
        }
        let o2 = sola.process(&c2, chunk);
        let mid_rms = (o2[fade / 2 - 40..fade / 2 + 40]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            / 80.0)
            .sqrt();
        assert!(mid_rms > 0.14, "whisper crossfade dipped in energy: mid_rms={mid_rms}");
    }

    #[test]
    fn rms_envelope_match_does_not_crush_slightly_misaligned_onset() {
        // 160 ms @ 48 kHz = 7680 samples (16 blocks of 480 samples = 10ms per block).
        // Simulate SOLA alignment shifted ~6ms early: output onset starts in block 2 (sample 960),
        // while input_ref onset arrives in block 3 (sample 1440).
        let n = 7680;
        let mut input_ref = vec![0.0f32; n];
        for s in input_ref[1440..].iter_mut() {
            *s = 0.15;
        }
        let mut out = vec![0.0f32; n];
        for s in out[960..].iter_mut() {
            *s = 0.15;
        }
        let mut prev_scale = 0.2f32;
        apply_rms_envelope_match(&input_ref, &mut out, 0.5, &mut prev_scale);
        let block2_rms = (out[960..1440].iter().map(|x| x * x).sum::<f32>() / 480.0).sqrt();
        assert!(
            block2_rms > 0.08,
            "misaligned onset in block 2 was crushed: block2_rms={block2_rms}"
        );
    }
}
