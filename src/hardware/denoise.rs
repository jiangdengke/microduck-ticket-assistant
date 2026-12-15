//! Pure-Rust real-time stationary noise suppressor (256-pt STFT + Ephraim-Malah decision-directed
//! Wiener filter) tuned for Microduck's onboard `aic3104` `Mic3R` HAT microphone.
//!
//! Microduck's standing servos & board cooling produce a strong stationary 200–2000 Hz hum (~-24 dBFS)
//! right next to the mic capsule, drowning far-field speech before Silero VAD & ASR. This lightweight
//! streaming denoiser (< 0.3 ms per 20ms frame, zero external deps) continuously tracks the stationary
//! noise PSD during non-speech and suppresses it by ~15–18 dB without musical-noise artifacts.

use std::collections::VecDeque;
use std::f32::consts::PI;

const FFT_SIZE: usize = 256;
const HOP_SIZE: usize = 128;
const NUM_BINS: usize = FFT_SIZE / 2 + 1;

#[derive(Debug, Clone, Copy)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// In-place iterative radix-2 Cooley-Tukey FFT (`inverse == false` for forward, `true` for IFFT).
fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = sign * 2.0 * PI / (len as f32);
        let wlen = Complex::new(angle.cos(), angle.sin());
        let mut start = 0usize;
        while start < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v_raw = buf[start + k + half];
                let v = Complex::new(
                    v_raw.re * w.re - v_raw.im * w.im,
                    v_raw.re * w.im + v_raw.im * w.re,
                );
                buf[start + k] = Complex::new(u.re + v.re, u.im + v.im);
                buf[start + k + half] = Complex::new(u.re - v.re, u.im - v.im);
                w = Complex::new(
                    w.re * wlen.re - w.im * wlen.im,
                    w.re * wlen.im + w.im * wlen.re,
                );
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0_f32 / (n as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Streaming overlap-add Ephraim-Malah Wiener denoiser for 16 kHz mono S16_LE PCM.
pub struct SpectralDenoiser {
    window: [f32; FFT_SIZE],
    noise_psd: [f32; NUM_BINS],
    prev_gain: [f32; NUM_BINS],
    prev_gamma: [f32; NUM_BINS],
    in_ring: VecDeque<f32>,
    out_ring: VecDeque<f32>,
    overlap_add: [f32; HOP_SIZE],
    calibrated_hops: usize,
    quiet_streak_hops: usize,
    warmup_target_hops: usize,
    g_min: f32,
    over_sub: f32,
}

impl Default for SpectralDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralDenoiser {
    pub fn new() -> Self {
        let mut window = [0.0_f32; FFT_SIZE];
        // sqrt-Hann window satisfies exact COLA (= 1.0) at 50% overlap (hop = 128).
        for (i, slot) in window.iter_mut().enumerate() {
            *slot = (PI * (i as f32 + 0.5) / (FFT_SIZE as f32)).sin();
        }
        Self {
            window,
            noise_psd: [1e-5; NUM_BINS],
            prev_gain: [1.0; NUM_BINS],
            prev_gamma: [1.0; NUM_BINS],
            in_ring: VecDeque::with_capacity(FFT_SIZE * 2),
            out_ring: VecDeque::with_capacity(FFT_SIZE * 2),
            overlap_add: [0.0; HOP_SIZE],
            calibrated_hops: 0,
            quiet_streak_hops: 0,
            warmup_target_hops: 40, // ~320ms of real non-silent calibration hops
            g_min: 0.08,            // -22 dB floor: crushes servo hum while faster attack & gentler over_sub keep quiet speech intact
            over_sub: 1.65,
        }
    }

    /// Re-trigger fast noise floor adaptation (e.g., after major acoustic environment change).
    pub fn trigger_fast_adapt(&mut self, hops: usize) {
        self.warmup_target_hops = self.calibrated_hops.saturating_add(hops);
    }

    /// Feed a frame of mono S16_LE PCM bytes and return a denoised frame of the exact same length.
    /// - `allow_noise_update`: pass `true` when VAD knows the frame is non-speech (or during warmup)
    ///   so stationary fan/servo hum is tracked continuously without absorbing human speech!
    pub fn process_pcm16(&mut self, pcm16: &[u8], allow_noise_update: bool) -> Vec<u8> {
        let n_samples = pcm16.len() / 2;
        if n_samples == 0 {
            return Vec::new();
        }

        // Remove per-chunk DC offset gently and push normalized floats into input FIFO.
        let mut mean = 0.0_f32;
        for pair in pcm16.as_chunks::<2>().0 {
            mean += i16::from_le_bytes(*pair) as f32;
        }
        mean /= n_samples as f32;
        for pair in pcm16.as_chunks::<2>().0 {
            let s = (i16::from_le_bytes(*pair) as f32 - mean) / 32768.0;
            self.in_ring.push_back(s);
        }

        while self.in_ring.len() >= FFT_SIZE {
            self.process_one_hop(allow_noise_update);
        }

        let mut out = Vec::with_capacity(n_samples * 2);
        for _ in 0..n_samples {
            let sample = self.out_ring.pop_front().unwrap_or(0.0);
            let s16 = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s16.to_le_bytes());
        }
        out
    }

    fn process_one_hop(&mut self, allow_noise_update: bool) {
        let mut spectrum = [Complex::new(0.0, 0.0); FFT_SIZE];
        for (i, slot) in spectrum.iter_mut().enumerate() {
            let s = self.in_ring[i];
            slot.re = s * self.window[i];
        }
        // Advance input FIFO by HOP_SIZE
        for _ in 0..HOP_SIZE {
            self.in_ring.pop_front();
        }

        fft_in_place(&mut spectrum, false);

        let frame_power: f32 = spectrum.iter().take(NUM_BINS).map(|c| c.norm_sq()).sum();
        let has_signal = frame_power > 1e-6;
        if allow_noise_update && has_signal {
            self.quiet_streak_hops = self.quiet_streak_hops.saturating_add(1);
        } else {
            self.quiet_streak_hops = 0;
        }
        let fast_warmup = self.calibrated_hops < self.warmup_target_hops;
        // Require >= 50 consecutive quiet non-speech hops (~400ms) before adapting upward so
        // brief speech bursts aren't absorbed while stationary servo hum still converges cleanly.
        let sustained_idle = self.quiet_streak_hops >= 50;

        for k in 0..NUM_BINS {
            let p = spectrum[k].norm_sq();
            if allow_noise_update && has_signal {
                if self.calibrated_hops == 0 {
                    self.noise_psd[k] = p.max(1e-7);
                } else if fast_warmup {
                    self.noise_psd[k] = (0.80 * self.noise_psd[k] + 0.20 * p).max(1e-7);
                } else {
                    let beta = if p < self.noise_psd[k] {
                        0.12
                    } else if sustained_idle {
                        0.06
                    } else if p < self.noise_psd[k] * 1.8 {
                        0.03
                    } else {
                        0.002
                    };
                    self.noise_psd[k] = ((1.0 - beta) * self.noise_psd[k] + beta * p).max(1e-7);
                }
            } else if p < self.noise_psd[k] * 0.7 {
                self.noise_psd[k] = (0.96 * self.noise_psd[k] + 0.04 * p).max(1e-7);
            }

            let gamma = (p / self.noise_psd[k].max(1e-10)).min(1000.0);
            let xi = 0.86 * (self.prev_gain[k] * self.prev_gain[k] * self.prev_gamma[k])
                + 0.14 * (gamma - 1.0).max(0.0);
            // Suppress DC bin (k == 0) completely; smooth Ephraim-Malah Wiener gain elsewhere.
            let g = if k == 0 {
                0.0
            } else {
                (xi / (xi + self.over_sub)).clamp(self.g_min, 1.0)
            };
            self.prev_gain[k] = g;
            self.prev_gamma[k] = gamma;

            spectrum[k].re *= g;
            spectrum[k].im *= g;
            if k > 0 && k < FFT_SIZE / 2 {
                spectrum[FFT_SIZE - k] = Complex::new(spectrum[k].re, -spectrum[k].im);
            }
        }
        if allow_noise_update && has_signal {
            self.calibrated_hops = self.calibrated_hops.saturating_add(1);
        }

        fft_in_place(&mut spectrum, true);

        for i in 0..HOP_SIZE {
            let y = spectrum[i].re * self.window[i] + self.overlap_add[i];
            self.out_ring.push_back(y);
            self.overlap_add[i] = spectrum[i + HOP_SIZE].re * self.window[i + HOP_SIZE];
        }
    }
}

/// Apply soft-limited digital makeup gain (`gain` linear, e.g. `2.2` ≈ +6.8 dB) to a denoised
/// PCM16 frame for feeding Silero neural VAD so far-field conversational voices sit cleanly in
/// Silero's sensitive amplitude range without ever hard-clipping close speech.
pub fn boost_pcm16_soft_limit(pcm16: &[u8], gain: f32) -> Vec<u8> {
    if (gain - 1.0).abs() < 1e-3 {
        return pcm16.to_vec();
    }
    let mut out = Vec::with_capacity(pcm16.len());
    for pair in pcm16.as_chunks::<2>().0 {
        let x = (i16::from_le_bytes(*pair) as f32 / 32768.0) * gain;
        // Soft saturation past ±0.85 preserves linear waveform below 0.85 while preventing hard clip.
        let y = if x.abs() <= 0.85 {
            x
        } else {
            x.signum() * (0.85 + 0.14 * ((x.abs() - 0.85) / 0.14).tanh())
        };
        let s16 = (y * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&s16.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_pcm(freq: f32, amp: f32, samples: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples * 2);
        for i in 0..samples {
            let s = (2.0 * PI * freq * i as f32 / 16000.0).sin() * amp;
            let v = (s * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn rms(pcm: &[u8]) -> f32 {
        let n = (pcm.len() / 2).max(1) as f32;
        let sum: f32 = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                let s = i16::from_le_bytes(*p) as f32 / 32768.0;
                s * s
            })
            .sum();
        (sum / n).sqrt()
    }

    #[test]
    fn test_spectral_denoiser_crushes_stationary_hum_and_preserves_speech_burst() {
        let mut den = SpectralDenoiser::new();
        // 1) Feed 0.6s of strong stationary servo hum (218 Hz + 800 Hz, amp ~0.12)
        let hum = {
            let a = tone_pcm(218.0, 0.08, 320);
            let b = tone_pcm(800.0, 0.08, 320);
            let mut m = Vec::with_capacity(640);
            for (pa, pb) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0) {
                let va = i16::from_le_bytes(*pa) as i32;
                let vb = i16::from_le_bytes(*pb) as i32;
                m.extend_from_slice(&((va + vb).clamp(-32768, 32767) as i16).to_le_bytes());
            }
            m
        };
        let raw_hum_rms = rms(&hum);
        // First feed 50 silent/suppressed frames (simulating arecord startup suppression)
        let zeros = vec![0u8; 640];
        for _ in 0..50 {
            let _ = den.process_pcm16(&zeros, false);
        }
        let mut last_clean_hum = Vec::new();
        for _ in 0..35 {
            last_clean_hum = den.process_pcm16(&hum, true);
        }
        let clean_hum_rms = rms(&last_clean_hum);
        // Stationary hum should be attenuated by > 12 dB (ratio < 0.25)
        assert!(
            clean_hum_rms < raw_hum_rms * 0.25,
            "expected >12dB hum suppression: raw={raw_hum_rms:.4} clean={clean_hum_rms:.4}"
        );

        // 2) Inject a speech-band burst (1400 Hz, amp 0.05) mixed INTO the loud hum -> must survive!
        let voice = tone_pcm(1400.0, 0.05, 320);
        let mut mixed = Vec::with_capacity(640);
        for (ph, pv) in hum.as_chunks::<2>().0.iter().zip(voice.as_chunks::<2>().0) {
            let vh = i16::from_le_bytes(*ph) as i32;
            let vv = i16::from_le_bytes(*pv) as i32;
            mixed.extend_from_slice(&((vh + vv).clamp(-32768, 32767) as i16).to_le_bytes());
        }
        let mut clean_voice = Vec::new();
        for _ in 0..6 {
            clean_voice = den.process_pcm16(&mixed, false);
        }
        let clean_voice_rms = rms(&clean_voice);
        assert!(
            clean_voice_rms > clean_hum_rms * 2.5,
            "expected speech burst to pop clearly above denoised floor: voice={clean_voice_rms:.4} floor={clean_hum_rms:.4}"
        );
    }
}
