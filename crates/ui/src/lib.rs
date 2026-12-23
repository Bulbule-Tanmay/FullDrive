//! Shared state types for the FullDive floating overlay (Phase 2).

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AssistantState {
    Idle,
    Listening,
    Thinking,
    Speaking,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OverlaySnapshot {
    pub state: AssistantState,
    pub transcript: String,
    pub reply: String,
    pub muted: bool,
    pub latency_ms: Option<u128>,
    pub hotkey: String,
}

impl OverlaySnapshot {
    pub fn new(hotkey: impl Into<String>) -> Self {
        Self {
            state: AssistantState::Idle,
            transcript: String::new(),
            reply: String::new(),
            muted: false,
            latency_ms: None,
            hotkey: hotkey.into(),
        }
    }

    pub fn set_state(&mut self, state: AssistantState) {
        self.state = state;
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted && self.state == AssistantState::Speaking {
            self.state = AssistantState::Idle;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_defaults_to_idle_and_unmuted() {
        let s = OverlaySnapshot::new("RCTRL");
        assert_eq!(s.state, AssistantState::Idle);
        assert!(!s.muted);
        assert_eq!(s.hotkey, "RCTRL");
    }

    #[test]
    fn muting_while_speaking_returns_to_idle() {
        let mut s = OverlaySnapshot::new("RCTRL");
        s.set_state(AssistantState::Speaking);
        s.set_muted(true);
        assert!(s.muted);
        assert_eq!(s.state, AssistantState::Idle);
    }
}
