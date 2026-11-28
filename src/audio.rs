use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct AudioDeviceList {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub default_input: Option<String>,
    pub default_output: Option<String>,
}

pub fn enumerate_devices() -> Result<AudioDeviceList, String> {
    let host = cpal::default_host();
    let default_input = host
        .default_input_device()
        .and_then(|d| d.name().ok());
    let default_output = host
        .default_output_device()
        .and_then(|d| d.name().ok());

    let inputs = host
        .input_devices()
        .map_err(|e| format!("Failed to list input devices: {e}"))?
        .filter_map(|d| d.name().ok())
        .collect();

    let outputs = host
        .output_devices()
        .map_err(|e| format!("Failed to list output devices: {e}"))?
        .filter_map(|d| d.name().ok())
        .collect();

    Ok(AudioDeviceList {
        inputs,
        outputs,
        default_input,
        default_output,
    })
}

fn find_input_device(name: Option<&str>) -> Result<(Device, String), String> {
    let host = cpal::default_host();
    if let Some(target) = name {
        if let Ok(devs) = host.input_devices() {
            for dev in devs {
                if let Ok(n) = dev.name() {
                    if n == target {
                        return Ok((dev, n));
                    }
                }
            }
        }
    }
    let dev = host
        .default_input_device()
        .ok_or_else(|| "No WASAPI input device available".to_string())?;
    let resolved = dev.name().unwrap_or_else(|_| "Default Input".to_string());
    Ok((dev, resolved))
}

fn find_output_device(name: Option<&str>) -> Result<(Device, String), String> {
    let host = cpal::default_host();
    if let Some(target) = name {
        if let Ok(devs) = host.output_devices() {
            for dev in devs {
                if let Ok(n) = dev.name() {
                    if n == target {
                        return Ok((dev, n));
                    }
                }
            }
        }
    }
    let dev = host
        .default_output_device()
        .ok_or_else(|| "No WASAPI output device available".to_string())?;
    let resolved = dev.name().unwrap_or_else(|_| "Default Output".to_string());
    Ok((dev, resolved))
}

fn build_typed_input<T>(
    device: &Device,
    config: &StreamConfig,
    mut prod: HeapProd<f32>,
) -> Result<Stream, String>
where
    T: SizedSample + Sample,
    f32: FromSample<T>,
{
    let channels = config.channels.max(1) as usize;
    device
        .build_input_stream(
            config,
            move |data: &[T], _| {
                for frame in data.chunks_exact(channels) {
                    let mut sum = 0.0f32;
                    for &s in frame {
                        sum += f32::from_sample_(s);
                    }
                    let mono = sum / channels as f32;
                    let _ = prod.try_push(mono);
                }
            },
            |err| eprintln!("WASAPI input stream error: {err}"),
            None,
        )
        .map_err(|e| format!("Failed to build WASAPI input stream: {e}"))
}

fn build_typed_output<T>(
    device: &Device,
    config: &StreamConfig,
    mut cons: HeapCons<f32>,
    underruns: Arc<AtomicU64>,
) -> Result<Stream, String>
where
    T: SizedSample + Sample + FromSample<f32>,
{
    let channels = config.channels.max(1) as usize;
    let mut last_sample = 0.0f32;
    let mut in_underrun = false;
    device
        .build_output_stream(
            config,
            move |data: &mut [T], _| {
                for frame in data.chunks_exact_mut(channels) {
                    let sample_f32 = match cons.try_pop() {
                        Some(v) => {
                            in_underrun = false;
                            last_sample = v;
                            v
                        }
                        None => {
                            if last_sample.abs() > 1e-5 {
                                last_sample *= 0.992;
                            } else {
                                last_sample = 0.0;
                            }
                            if !in_underrun {
                                underruns.fetch_add(1, Ordering::Relaxed);
                                in_underrun = true;
                            }
                            last_sample
                        }
                    };
                    let converted = <T as FromSample<f32>>::from_sample_(sample_f32);
                    for out in frame.iter_mut() {
                        *out = converted;
                    }
                }
            },
            |err| eprintln!("WASAPI output stream error: {err}"),
            None,
        )
        .map_err(|e| format!("Failed to build WASAPI output stream: {e}"))
}

pub struct ActiveAudioStreams {
    pub in_cons: HeapCons<f32>,
    pub out_prod: HeapProd<f32>,
    pub mon_prod: Option<HeapProd<f32>>,
    pub in_sr: u32,
    pub out_sr: u32,
    pub mon_sr: u32,
    pub _in_stream: Stream,
    pub _out_stream: Stream,
    pub _mon_stream: Option<Stream>,
    pub underruns: Arc<AtomicU64>,
}

pub fn open_streams(
    input_name: Option<&str>,
    output_name: Option<&str>,
    monitor_name: Option<&str>,
    monitor_enabled: bool,
) -> Result<ActiveAudioStreams, String> {
    let (in_dev, _in_resolved) = find_input_device(input_name)?;
    let (out_dev, out_resolved) = find_output_device(output_name)?;

    let in_supported = in_dev
        .default_input_config()
        .map_err(|e| format!("Failed to query input config: {e}"))?;
    let in_sr = in_supported.sample_rate().0;
    let in_fmt = in_supported.sample_format();
    let in_cfg: StreamConfig = in_supported.into();

    let out_supported = out_dev
        .default_output_config()
        .map_err(|e| format!("Failed to query output config: {e}"))?;
    let out_sr = out_supported.sample_rate().0;
    let out_fmt = out_supported.sample_format();
    let out_cfg: StreamConfig = out_supported.into();

    let underruns = Arc::new(AtomicU64::new(0));

    // Lock-free ring buffers (~1.5 seconds headroom)
    let in_rb = HeapRb::<f32>::new((in_sr as usize).max(16000) * 2);
    let (in_prod, in_cons) = in_rb.split();

    let out_rb = HeapRb::<f32>::new((out_sr as usize).max(48000) * 2);
    let (mut out_prod, out_cons) = out_rb.split();
    // Pre-seed 20ms silence to prevent initial startup underrun tick
    for _ in 0..(out_sr as usize / 50) {
        let _ = out_prod.try_push(0.0);
    }

    let in_stream = match in_fmt {
        SampleFormat::F32 => build_typed_input::<f32>(&in_dev, &in_cfg, in_prod)?,
        SampleFormat::I16 => build_typed_input::<i16>(&in_dev, &in_cfg, in_prod)?,
        SampleFormat::U16 => build_typed_input::<u16>(&in_dev, &in_cfg, in_prod)?,
        SampleFormat::I32 => build_typed_input::<i32>(&in_dev, &in_cfg, in_prod)?,
        other => return Err(format!("Unsupported input sample format: {other:?}")),
    };

    let out_stream = match out_fmt {
        SampleFormat::F32 => {
            build_typed_output::<f32>(&out_dev, &out_cfg, out_cons, Arc::clone(&underruns))?
        }
        SampleFormat::I16 => {
            build_typed_output::<i16>(&out_dev, &out_cfg, out_cons, Arc::clone(&underruns))?
        }
        SampleFormat::U16 => {
            build_typed_output::<u16>(&out_dev, &out_cfg, out_cons, Arc::clone(&underruns))?
        }
        SampleFormat::I32 => {
            build_typed_output::<i32>(&out_dev, &out_cfg, out_cons, Arc::clone(&underruns))?
        }
        other => return Err(format!("Unsupported output sample format: {other:?}")),
    };

    let (mon_stream, mon_prod, mon_sr) = if monitor_enabled {
        let (mon_dev, mon_resolved) = find_output_device(monitor_name)?;
        if mon_resolved == out_resolved {
            (None, None, out_sr)
        } else {
            let mon_supported = mon_dev
                .default_output_config()
                .map_err(|e| format!("Failed to query monitor config: {e}"))?;
            let m_sr = mon_supported.sample_rate().0;
            let m_fmt = mon_supported.sample_format();
            let m_cfg: StreamConfig = mon_supported.into();
            let mon_rb = HeapRb::<f32>::new((m_sr as usize).max(48000) * 2);
            let (mut m_prod, m_cons) = mon_rb.split();
            for _ in 0..(m_sr as usize / 50) {
                let _ = m_prod.try_push(0.0);
            }
            let mon_dummy_underruns = Arc::new(AtomicU64::new(0));
            let stream = match m_fmt {
                SampleFormat::F32 => {
                    build_typed_output::<f32>(&mon_dev, &m_cfg, m_cons, mon_dummy_underruns)?
                }
                SampleFormat::I16 => {
                    build_typed_output::<i16>(&mon_dev, &m_cfg, m_cons, mon_dummy_underruns)?
                }
                SampleFormat::U16 => {
                    build_typed_output::<u16>(&mon_dev, &m_cfg, m_cons, mon_dummy_underruns)?
                }
                SampleFormat::I32 => {
                    build_typed_output::<i32>(&mon_dev, &m_cfg, m_cons, mon_dummy_underruns)?
                }
                other => return Err(format!("Unsupported monitor sample format: {other:?}")),
            };
            stream
                .play()
                .map_err(|e| format!("Failed to start monitor stream: {e}"))?;
            (Some(stream), Some(m_prod), m_sr)
        }
    } else {
        (None, None, out_sr)
    };

    in_stream
        .play()
        .map_err(|e| format!("Failed to start input stream: {e}"))?;
    out_stream
        .play()
        .map_err(|e| format!("Failed to start output stream: {e}"))?;

    Ok(ActiveAudioStreams {
        in_cons,
        out_prod,
        mon_prod,
        in_sr,
        out_sr,
        mon_sr,
        _in_stream: in_stream,
        _out_stream: out_stream,
        _mon_stream: mon_stream,
        underruns,
    })
}
