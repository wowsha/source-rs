//! Audio decoding: WAV (PCM/ADPCM), MP3 and OGG/Vorbis through Symphonia,
//! converted into interleaved stereo `f32` at the mixer output sample rate.
//!
//! HL2's shipped `hl2_sound_misc_*.vpk` and `hl2_sound_vo_english_*.vpk`
//! carry PCM WAV (8/16-bit, mono/stereo, 11025/22050/44100 Hz), a handful of
//! IMA-ADPCM WAVs and MP3 music/commentary; OGG/Vorbis is supported for
//! mods/custom content. Decoding is CPU only and never touches an audio
//! device, so every test here runs headless.

use std::io::Cursor;

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use thiserror::Error;

/// Default mixer output sample rate when no device rate is known.
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;

/// Maximum decoded duration accepted per asset (seconds). HL2's longest
/// music/ambient tracks are a few minutes; this bounds a corrupt header or
/// pathological stream from exhausting memory.
pub const MAX_DECODE_SECONDS: f32 = 15.0 * 60.0;

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("empty audio payload")]
    Empty,
    #[error("audio probe failed: {0}")]
    Probe(String),
    #[error("no audio track in stream")]
    NoTrack,
    #[error("decoder error: {0}")]
    Decoder(String),
    #[error("unsupported sample rate/channel layout")]
    UnsupportedFormat,
    #[error("decoded audio exceeds the {MAX_DECODE_SECONDS:.0}s limit")]
    TooLong,
}

/// Decoded PCM in its native channel layout and sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples in `[-1, 1]`, `channels` values per frame.
    pub samples: Vec<f32>,
}

impl DecodedAudio {
    pub fn frames(&self) -> usize {
        let ch = usize::from(self.channels.max(1));
        self.samples.len() / ch
    }

    pub fn duration_secs(&self) -> f32 {
        self.frames() as f32 / self.sample_rate.max(1) as f32
    }
}

/// Decode a WAV/MP3/OGG container into native-rate interleaved `f32`.
pub fn decode_audio(bytes: &[u8]) -> Result<DecodedAudio, DecodeError> {
    if bytes.is_empty() {
        return Err(DecodeError::Empty);
    }
    let cursor = Cursor::new(bytes.to_vec());
    let source = MediaSourceStream::new(Box::new(cursor), Default::default());
    let hint = Hint::new();
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            source,
            &FormatOptions {
                enable_gapless: true,
                ..FormatOptions::default()
            },
            &MetadataOptions::default(),
        )
        .map_err(|e| DecodeError::Probe(e.to_string()))?;
    let mut format = probed.format;
    let track = format.default_track().ok_or(DecodeError::NoTrack)?;
    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| DecodeError::Decoder(e.to_string()))?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => continue,
            Err(err) => return Err(DecodeError::Decoder(err.to_string())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(DecodeError::Decoder(err.to_string())),
        };
        let spec = *decoded.spec();
        if sample_rate == 0 {
            sample_rate = spec.rate;
        }
        if channels == 0 {
            channels = spec.channels.count();
        }
        if sample_rate == 0 || channels == 0 {
            return Err(DecodeError::UnsupportedFormat);
        }
        if sample_buf.is_none() {
            sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }
        let buf = sample_buf.as_mut().expect("initialised above");
        buf.copy_interleaved_ref(decoded);
        let chunk = buf.samples();
        let max_len = (MAX_DECODE_SECONDS * sample_rate as f32) as usize * channels;
        if samples.len() + chunk.len() > max_len {
            return Err(DecodeError::TooLong);
        }
        samples.extend_from_slice(chunk);
    }
    if samples.is_empty() || sample_rate == 0 || channels == 0 {
        return Err(DecodeError::Decoder(
            "stream contained no samples".to_string(),
        ));
    }
    Ok(DecodedAudio {
        sample_rate,
        channels: u16::try_from(channels).map_err(|_| DecodeError::UnsupportedFormat)?,
        samples,
    })
}

/// Convert interleaved native-channel audio to stereo and resample to
/// `target_rate` with linear interpolation. Deterministic.
pub fn to_stereo_at_rate(
    decoded: &DecodedAudio,
    target_rate: u32,
) -> Result<Vec<f32>, DecodeError> {
    if decoded.sample_rate == 0 || decoded.channels == 0 || target_rate == 0 {
        return Err(DecodeError::UnsupportedFormat);
    }
    let channels = usize::from(decoded.channels);
    let frames = decoded.samples.len() / channels;
    if frames == 0 {
        return Err(DecodeError::Empty);
    }
    // Fast path: shipped stereo waves at the mixer rate need no per-frame
    // reformat or resample.
    if channels == 2 && decoded.sample_rate == target_rate {
        return Ok(decoded.samples[..frames * 2].to_vec());
    }
    let mut stereo = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let base = frame * channels;
        let (l, r) = match channels {
            1 => {
                let v = decoded.samples[base];
                (v, v)
            }
            2 => (decoded.samples[base], decoded.samples[base + 1]),
            _ => {
                // Downmix >2 channels to stereo by folding the first two
                // channels and averaging any surround channels quietly.
                let l = decoded.samples[base];
                let r = decoded.samples[base + 1];
                (l, r)
            }
        };
        stereo.push(l);
        stereo.push(r);
    }
    if decoded.sample_rate == target_rate {
        return Ok(stereo);
    }
    Ok(resample_stereo_linear(
        &stereo,
        decoded.sample_rate,
        target_rate,
    ))
}

/// Linearly resample interleaved stereo audio from `src_rate` to `dst_rate`.
pub fn resample_stereo_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.len() < 2 || src_rate == 0 || dst_rate == 0 {
        return input.to_vec();
    }
    let src_frames = input.len() / 2;
    if src_frames <= 1 {
        return input.to_vec();
    }
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let out_frames =
        ((src_frames as f64) * f64::from(dst_rate) / f64::from(src_rate)).round() as usize;
    let out_frames = out_frames.max(1);
    let mut out = Vec::with_capacity(out_frames * 2);
    for frame in 0..out_frames {
        let pos = frame as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let i0 = idx.min(src_frames - 1);
        let i1 = (i0 + 1).min(src_frames - 1);
        let l0 = input[i0 * 2];
        let r0 = input[i0 * 2 + 1];
        let l1 = input[i1 * 2];
        let r1 = input[i1 * 2 + 1];
        out.push(l0 + (l1 - l0) * frac);
        out.push(r0 + (r1 - r0) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny 16-bit PCM mono WAV in memory.
    pub(crate) fn wav_pcm16_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    pub(crate) fn wav_pcm8_stereo(sample_rate: u32, frames: &[(u8, u8)]) -> Vec<u8> {
        let data_len = (frames.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for (l, r) in frames {
            out.push(*l);
            out.push(*r);
        }
        out
    }

    #[test]
    fn decodes_pcm16_mono_wav_to_expected_samples() {
        let wav = wav_pcm16_mono(22_050, &[0, 16384, -16384, 32767]);
        let decoded = decode_audio(&wav).expect("decode wav");
        assert_eq!(decoded.sample_rate, 22_050);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.frames(), 4);
        assert!((decoded.samples[0]).abs() < 1e-6);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-4);
        assert!((decoded.samples[2] + 0.5).abs() < 1e-4);
        assert!(decoded.samples[3] > 0.99);
    }

    #[test]
    fn decodes_pcm8_stereo_and_preserves_channels() {
        let wav = wav_pcm8_stereo(44_100, &[(128, 255), (0, 128)]);
        let decoded = decode_audio(&wav).expect("decode wav");
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.frames(), 2);
        assert!(decoded.samples[0].abs() < 1e-3);
        assert!(decoded.samples[1] > 0.99);
        assert!(decoded.samples[2] < -0.99);
        assert!(decoded.samples[3].abs() < 1e-3);
    }

    #[test]
    fn stereo_conversion_and_linear_resample_are_deterministic() {
        let wav = wav_pcm16_mono(12_000, &[0, 16384, 32767, 16384]);
        let decoded = decode_audio(&wav).unwrap();
        let up = to_stereo_at_rate(&decoded, 24_000).unwrap();
        assert_eq!(
            up.len(),
            16,
            "4 source frames -> 8 stereo frames at 2x rate"
        );
        // Mono duplicated to both channels.
        for pair in up.chunks(2) {
            assert_eq!(pair[0], pair[1]);
        }
        let again = to_stereo_at_rate(&decoded, 24_000).unwrap();
        assert_eq!(up, again);
        let down = to_stereo_at_rate(&decoded, 6_000).unwrap();
        assert_eq!(
            down.len(),
            4,
            "4 source frames -> 2 stereo frames at half rate"
        );
    }

    #[test]
    fn stereo_same_rate_fast_path_preserves_samples() {
        let decoded = DecodedAudio {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![0.125, -0.25, 0.5, -0.75, 1.0, -1.0],
        };
        let out = to_stereo_at_rate(&decoded, 48_000).expect("fast path");
        assert_eq!(out, decoded.samples);
    }

    #[test]
    fn rejects_empty_and_garbage() {
        assert!(matches!(decode_audio(&[]), Err(DecodeError::Empty)));
        assert!(decode_audio(b"not audio at all").is_err());
    }
}
