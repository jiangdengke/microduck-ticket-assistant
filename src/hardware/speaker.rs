//! HAT ALSA speaker playback with pure-Rust Symphonia MP3 decoding (+ GStreamer/ffmpeg fallback).

use std::io::Cursor;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use async_trait::async_trait;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Mutex;
use tracing::warn;

use crate::config::AudioConfig;
use crate::hardware::microphone::resolve_hat_device;
use crate::tts::AudioFormat;

#[derive(Debug, Error)]
pub enum SpeakerError {
    #[error("{0}")]
    Failed(String),
}

/// Build a gentle, short (~125ms) soft chime in S16_LE PCM16 for voice capture feedback.
pub fn build_soft_ack_tone_pcm16(sample_rate: u32, volume: f64) -> Vec<u8> {
    let amp = volume.clamp(0.0, 0.5);
    let sr = sample_rate as f64;
    let pad_samples = ((sr * 0.015) as usize).max(1);
    let tone_samples = ((sr * 0.095) as usize).max(1);
    let fade_in = ((sr * 0.010) as usize).max(1);

    let mut samples: Vec<i16> = Vec::with_capacity(pad_samples * 2 + tone_samples);
    samples.resize(pad_samples, 0);
    for i in 0..tone_samples {
        let t = i as f64 / sr;
        let env = if i < fade_in {
            (0.5 * std::f64::consts::PI * i as f64 / fade_in as f64).sin()
        } else {
            (-32.0 * (i - fade_in) as f64 / sr).exp()
        };
        let wave_val = 0.80 * (2.0 * std::f64::consts::PI * 880.0 * t).sin()
            + 0.20 * (2.0 * std::f64::consts::PI * 1320.0 * t).sin();
        let val = (32767.0 * amp * env * wave_val).round() as i32;
        samples.push(val.clamp(-32768, 32767) as i16);
    }
    samples.resize(samples.len() + pad_samples, 0);

    let mut out = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[async_trait]
pub trait SpeakerBackend: Send + Sync {
    async fn play_audio(
        &self,
        data: &[u8],
        format: AudioFormat,
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> Result<(), SpeakerError>;

    async fn stop_current(&self);
}

pub fn find_in_path(bin: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Unpack a 16-bit PCM WAV container into `(pcm16_bytes, sample_rate, channels)`.
pub fn unpack_wav_pcm16(wav: &[u8]) -> Result<(Vec<u8>, u32, u16), SpeakerError> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(SpeakerError::Failed("无效的 WAV 头".into()));
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut data: Option<Vec<u8>> = None;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]])
            as usize;
        pos += 8;
        let end = (pos + size).min(wav.len());
        if id == b"fmt " && end >= pos + 16 {
            channels = u16::from_le_bytes([wav[pos + 2], wav[pos + 3]]);
            sample_rate =
                u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]);
            bits_per_sample = u16::from_le_bytes([wav[pos + 14], wav[pos + 15]]);
        } else if id == b"data" {
            data = Some(wav[pos..end].to_vec());
        }
        pos = end + (size % 2);
    }

    if bits_per_sample != 16 {
        return Err(SpeakerError::Failed(format!(
            "仅支持 16-bit WAV，收到 {bits_per_sample}-bit"
        )));
    }
    let pcm = data.ok_or_else(|| SpeakerError::Failed("WAV 缺少 data 块".into()))?;
    if sample_rate == 0 || channels == 0 {
        return Err(SpeakerError::Failed("WAV 采样率或声道数无效".into()));
    }
    Ok((pcm, sample_rate, channels))
}

/// Pure-Rust MP3 -> S16_LE PCM decoding via `symphonia`.
/// Returns `(pcm16_bytes, actual_sample_rate, actual_channels)`.
pub fn decode_mp3_symphonia(mp3_bytes: &[u8]) -> Result<(Vec<u8>, u32, u16), SpeakerError> {
    if mp3_bytes.is_empty() {
        return Ok((Vec::new(), 24000, 1));
    }
    let cursor = Cursor::new(mp3_bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    hint.with_extension("mp3");

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| SpeakerError::Failed(format!("Symphonia 探测 MP3 失败: {e}")))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| SpeakerError::Failed("MP3 中未找到音频轨道".into()))?;
    let track_id = track.id;
    let mut out_rate = track.codec_params.sample_rate.unwrap_or(24000);
    let mut out_ch = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| SpeakerError::Failed(format!("Symphonia 创建 MP3 解码器失败: {e}")))?;

    let mut pcm_bytes = Vec::with_capacity(mp3_bytes.len() * 6);
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(SpeakerError::Failed(format!("读取 MP3 包失败: {e}"))),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                out_rate = spec.rate;
                out_ch = spec.channels.count().max(1) as u16;
                let mut sample_buf = SampleBuffer::<i16>::new(decoded.capacity() as u64, spec);
                sample_buf.copy_interleaved_ref(decoded);
                for &s in sample_buf.samples() {
                    pcm_bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(SpeakerError::Failed(format!("解码 MP3 帧失败: {e}"))),
        }
    }

    if pcm_bytes.is_empty() {
        return Err(SpeakerError::Failed("MP3 解码后无有效音频数据".into()));
    }
    Ok((pcm_bytes, out_rate, out_ch))
}

async fn decode_mp3_external_fallback(
    mp3_bytes: &[u8],
    sample_rate: u32,
    channels: u16,
) -> Result<(Vec<u8>, u32, u16), SpeakerError> {
    if let Some(gst) = find_in_path("gst-launch-1.0") {
        let caps = format!("audio/x-raw,format=S16LE,channels={channels},rate={sample_rate}");
        let mut child = Command::new(gst)
            .args([
                "-q",
                "fdsrc",
                "!",
                "mpegaudioparse",
                "!",
                "mpg123audiodec",
                "!",
                "audioconvert",
                "!",
                "audioresample",
                "!",
                &caps,
                "!",
                "fdsink",
                "fd=1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| SpeakerError::Failed(format!("启动 gst-launch-1.0 失败: {e}")))?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(mp3_bytes).await;
            let _ = stdin.shutdown().await;
        }
        let out = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
            .await
            .map_err(|_| SpeakerError::Failed("gst-launch-1.0 解码超时".into()))?
            .map_err(|e| SpeakerError::Failed(format!("gst-launch-1.0 异常: {e}")))?;
        if out.status.success() && !out.stdout.is_empty() {
            return Ok((out.stdout, sample_rate, channels));
        }
    }
    Err(SpeakerError::Failed(
        "MP3 解码失败（Symphonia 及 gst-launch-1.0 均不可用）".into(),
    ))
}

pub struct SpeakerPlayer {
    config: AudioConfig,
    pub device: String,
    play_lock: Mutex<()>,
    active_pid: Arc<StdMutex<Option<u32>>>,
    cancelled: Arc<AtomicBool>,
}

impl SpeakerPlayer {
    pub fn new(config: AudioConfig) -> Result<Self, SpeakerError> {
        let device = resolve_hat_device(&config.voice_device_json, &config.alsa_device)
            .map_err(|e| SpeakerError::Failed(e.to_string()))?;
        Ok(Self {
            config,
            device,
            play_lock: Mutex::new(()),
            active_pid: Arc::new(StdMutex::new(None)),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    pub async fn play_pcm16(
        &self,
        pcm16: &[u8],
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> Result<(), SpeakerError> {
        if pcm16.is_empty() {
            return Ok(());
        }
        let usable = pcm16.len() - (pcm16.len() % 2);
        let pcm = &pcm16[..usable];

        let aplay = find_in_path("aplay").ok_or_else(|| {
            SpeakerError::Failed("系统缺少 aplay 命令，无法通过 HAT 扬声器播报".into())
        })?;

        let rate = sample_rate.unwrap_or(self.config.speaker_sample_rate);
        let ch = channels.unwrap_or(self.config.speaker_channels);
        let duration_s = pcm.len() as f64 / (rate as f64 * ch as f64 * 2.0);
        let timeout = Duration::from_secs_f64((duration_s + 8.0).max(10.0));

        let _guard = self.play_lock.lock().await;
        self.cancelled.store(false, Ordering::SeqCst);

        let mut child = Command::new(aplay)
            .args([
                "-q",
                "-D",
                &self.device,
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-c",
                &ch.to_string(),
                "-r",
                &rate.to_string(),
                "--buffer-time=120000",
                "--period-time=20000",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| SpeakerError::Failed(format!("启动 aplay 失败: {e}")))?;

        if let Some(pid) = child.id()
            && let Ok(mut slot) = self.active_pid.lock()
        {
            *slot = Some(pid);
        }

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(pcm).await;
            let _ = stdin.shutdown().await;
        }

        let wait_res = tokio::time::timeout(timeout, child.wait_with_output()).await;
        if let Ok(mut slot) = self.active_pid.lock() {
            *slot = None;
        }

        match wait_res {
            Ok(Ok(output)) => {
                if !output.status.success() && !self.cancelled.load(Ordering::SeqCst) {
                    let msg = String::from_utf8_lossy(&output.stderr).trim().to_owned();
                    return Err(SpeakerError::Failed(format!(
                        "HAT 扬声器播放失败 (rc={:?}): {msg}",
                        output.status.code()
                    )));
                }
                Ok(())
            }
            Ok(Err(e)) => Err(SpeakerError::Failed(format!("HAT 扬声器播放异常: {e}"))),
            Err(_) => Err(SpeakerError::Failed("HAT 扬声器播放超时".into())),
        }
    }
}

#[async_trait]
impl SpeakerBackend for SpeakerPlayer {
    async fn play_audio(
        &self,
        data: &[u8],
        format: AudioFormat,
        sample_rate: Option<u32>,
        channels: Option<u16>,
    ) -> Result<(), SpeakerError> {
        match format {
            AudioFormat::Mp3 => {
                let target_rate = sample_rate.unwrap_or(self.config.speaker_sample_rate);
                let target_ch = channels.unwrap_or(self.config.speaker_channels);
                let mp3_owned = data.to_vec();
                let decoded = tokio::task::spawn_blocking(move || decode_mp3_symphonia(&mp3_owned))
                    .await
                    .map_err(|e| SpeakerError::Failed(format!("MP3 解码任务异常: {e}")))?;
                let (pcm, rate, ch) = match decoded {
                    Ok(v) => v,
                    Err(e) => {
                        warn!("Symphonia 解码 MP3 失败，回退外部解码器: {e}");
                        decode_mp3_external_fallback(data, target_rate, target_ch).await?
                    }
                };
                self.play_pcm16(&pcm, Some(rate), Some(ch)).await
            }
            AudioFormat::Wav => {
                let (pcm, rate, ch) = unpack_wav_pcm16(data)?;
                self.play_pcm16(&pcm, Some(rate), Some(ch)).await
            }
            AudioFormat::Pcm => self.play_pcm16(data, sample_rate, channels).await,
        }
    }

    async fn stop_current(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        let pid = self.active_pid.lock().ok().and_then(|g| *g);
        if let Some(pid) = pid {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::microphone::{measure_pcm16, pcm16_to_wav};

    #[test]
    fn test_soft_ack_tone_and_wav_roundtrip() {
        let tone = build_soft_ack_tone_pcm16(24000, 0.12);
        assert!(tone.len() > 4000);
        let (rms, peak, _) = measure_pcm16(&tone);
        assert!(rms > 0.01);
        assert!(peak <= 0.14);

        let wav = pcm16_to_wav(&tone, 24000, 1);
        let (pcm, rate, ch) = unpack_wav_pcm16(&wav).unwrap();
        assert_eq!(rate, 24000);
        assert_eq!(ch, 1);
        assert_eq!(pcm, tone);
    }
}
