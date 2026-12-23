//! Energy-based voice activity detection for hands-free mode.

const FRAME: usize = 480; // 30 ms at 16 kHz
const PRE_ROLL: usize = 10; // frames kept from before speech starts
const END_SILENCE: usize = 27; // ~800 ms of quiet ends an utterance
const MIN_VOICED: usize = 8; // ~240 ms, filters out clicks and coughs
const MAX_FRAMES: usize = 1000; // 30 s

/// Splits a continuous 16 kHz stream into spoken utterances.
pub struct Segmenter {
    pending: Vec<f32>,
    frames: Vec<Vec<f32>>,
    noise: f32,
    speaking: bool,
    voiced: usize,
    quiet: usize,
}

impl Default for Segmenter {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            frames: Vec::new(),
            noise: 0.005,
            speaking: false,
            voiced: 0,
            quiet: 0,
        }
    }
}

impl Segmenter {
    pub fn reset(&mut self) {
        *self = Self {
            noise: self.noise,
            ..Self::default()
        };
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.pending.len() >= FRAME {
            let frame: Vec<f32> = self.pending.drain(..FRAME).collect();
            let rms = (frame.iter().map(|s| s * s).sum::<f32>() / FRAME as f32).sqrt();
            let loud = rms > (self.noise * 3.0).max(0.012);
            self.frames.push(frame);

            if !self.speaking {
                if loud {
                    self.speaking = true;
                    self.voiced = 1;
                    self.quiet = 0;
                } else {
                    self.noise = self.noise * 0.95 + rms * 0.05;
                    if self.frames.len() > PRE_ROLL {
                        self.frames.remove(0);
                    }
                }
                continue;
            }
            if loud {
                self.voiced += 1;
                self.quiet = 0;
            } else {
                self.quiet += 1;
            }
            if self.quiet >= END_SILENCE || self.frames.len() >= MAX_FRAMES {
                if self.voiced >= MIN_VOICED {
                    out.push(self.frames.concat());
                }
                self.frames.clear();
                self.speaking = false;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(secs: f32, amp: f32) -> Vec<f32> {
        (0..(secs * 16_000.0) as usize)
            .map(|i| if i % 2 == 0 { amp } else { -amp })
            .collect()
    }

    #[test]
    fn finds_speech_between_silences_and_ignores_clicks() {
        let mut s = Segmenter::default();
        assert!(s.push(&tone(1.0, 0.001)).is_empty());
        assert!(s.push(&tone(0.06, 0.3)).is_empty());
        assert!(
            s.push(&tone(1.5, 0.001)).is_empty(),
            "a click is not speech"
        );
        s.push(&tone(1.0, 0.3));
        let got = s.push(&tone(1.5, 0.001));
        assert_eq!(got.len(), 1);
        assert!(got[0].len() > 16_000);
    }
}
