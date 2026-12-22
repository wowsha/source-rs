//! cpal output backend. `start_output` opens the default output device and
//! streams the shared [`Mixer`]; any failure is returned as an error string
//! so callers can fall back to the null backend (silent, events still logged)
//! instead of aborting.

use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

use crate::mixer::Mixer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Device,
    Null,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackendStatus {
    pub kind: BackendKind,
    pub device_name: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
    pub warning: Option<String>,
}

impl BackendStatus {
    pub fn null(warning: Option<String>) -> Self {
        Self {
            kind: BackendKind::Null,
            device_name: None,
            sample_rate: crate::decode::DEFAULT_SAMPLE_RATE,
            channels: 2,
            warning,
        }
    }

    pub fn summary(&self) -> String {
        match self.kind {
            BackendKind::Device => format!(
                "device \"{}\" {} Hz {} ch",
                self.device_name.as_deref().unwrap_or("?"),
                self.sample_rate,
                self.channels
            ),
            BackendKind::Null => match &self.warning {
                Some(w) => format!("null backend (silent: {w})"),
                None => "null backend (silent)".to_string(),
            },
        }
    }
}

/// Live cpal output stream. Dropping it stops playback.
pub struct AudioOutput {
    _stream: Stream,
    pub status: BackendStatus,
}

/// Fixed scratch block (frames) used by the output callback. The callback
/// loops over blocks and never allocates; all DSP/delay state lives in the
/// mixer and is sized before the stream starts.
const CALLBACK_SCRATCH_FRAMES: usize = 1024;

fn build_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mixer: Arc<Mutex<Mixer>>,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels.max(1));
    let mut scratch: Vec<f32> = vec![0.0; CALLBACK_SCRATCH_FRAMES * channels];
    let mut reported_error = false;
    let err_fn = move |err: cpal::StreamError| {
        if !reported_error {
            reported_error = true;
            eprintln!("[audio] output stream error (further errors suppressed): {err}");
        }
    };
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
                let mut offset = 0usize;
                while offset < data.len() {
                    let max_samples = scratch.len();
                    let samples = (data.len() - offset).min(max_samples);
                    let frames = samples / channels;
                    if frames == 0 {
                        break;
                    }
                    let count = frames * channels;
                    {
                        let mut guard = match mixer.lock() {
                            Ok(guard) => guard,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        guard.mix(&mut scratch[..count], channels);
                    }
                    for (dst, src) in data[offset..offset + count]
                        .iter_mut()
                        .zip(scratch[..count].iter())
                    {
                        *dst = T::from_sample(*src);
                    }
                    offset += count;
                }
            },
            err_fn,
            None,
        )
        .map_err(|e| format!("build output stream failed: {e}"))?;
    stream
        .play()
        .map_err(|e| format!("starting output stream failed: {e}"))?;
    Ok(stream)
}

/// Open the default output device and start streaming `mixer`.
///
/// On success the mixer's sample rate is updated to the device rate (callers
/// must have no cached/active voices at a different rate; `AudioSystem`
/// keeps the cache keyed by rate and stops voices on restart).
pub fn start_output(mixer: Arc<Mutex<Mixer>>) -> Result<AudioOutput, String> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output device".to_string())?;
    let device_name = device.name().ok();
    let supported = device
        .default_output_config()
        .map_err(|e| format!("querying default output config failed: {e}"))?;
    let sample_format = supported.sample_format();
    let default_config: StreamConfig = supported.into();
    if let Ok(mut guard) = mixer.lock() {
        guard.set_sample_rate(default_config.sample_rate.0);
    }
    // Request a short fixed callback buffer (~5 ms, bounded) so gameplay
    // event -> audible sound latency stays low; not every host/device
    // accepts a fixed size (e.g. WASAPI shared-mode minimum period), so fall
    // back to the device default config on failure.
    let mut config = default_config.clone();
    let low_latency_frames = (config.sample_rate.0 / 200).clamp(128, 1024);
    config.buffer_size = cpal::BufferSize::Fixed(low_latency_frames);
    let build = |cfg: &StreamConfig| match sample_format {
        SampleFormat::F32 => build_stream::<f32>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::F64 => build_stream::<f64>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::I16 => build_stream::<i16>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::U16 => build_stream::<u16>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::I8 => build_stream::<i8>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::U8 => build_stream::<u8>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::I32 => build_stream::<i32>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::U32 => build_stream::<u32>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::I64 => build_stream::<i64>(&device, cfg, Arc::clone(&mixer)),
        SampleFormat::U64 => build_stream::<u64>(&device, cfg, Arc::clone(&mixer)),
        other => Err(format!("unsupported output sample format {other}")),
    };
    let stream = match build(&config) {
        Ok(stream) => stream,
        Err(low_latency_error) => {
            config = default_config;
            match build(&config) {
                Ok(stream) => stream,
                Err(default_error) => {
                    return Err(format!(
                        "low-latency output ({low_latency_error}); default output ({default_error})"
                    ));
                }
            }
        }
    };
    let status = BackendStatus {
        kind: BackendKind::Device,
        device_name,
        sample_rate: config.sample_rate.0,
        channels: config.channels,
        warning: None,
    };
    Ok(AudioOutput {
        _stream: stream,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_status_and_summary_are_silent_and_descriptive() {
        let status = BackendStatus::null(None);
        assert_eq!(status.kind, BackendKind::Null);
        assert!(status.summary().contains("null backend"));
        let warned = BackendStatus::null(Some("no device".to_string()));
        assert!(warned.summary().contains("no device"));
        let device = BackendStatus {
            kind: BackendKind::Device,
            device_name: Some("Speakers".to_string()),
            sample_rate: 48_000,
            channels: 2,
            warning: None,
        };
        assert!(device.summary().contains("Speakers"));
        assert!(device.summary().contains("48000"));
    }
}
