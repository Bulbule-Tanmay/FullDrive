use super::*;
use std::collections::VecDeque;

fn obs(title: &str) -> Observation {
    Observation {
        window_title: title.into(),
        screen: Rect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        },
        elements: vec![
            Element {
                id: 1,
                kind: "Button".into(),
                name: "Save".into(),
                rect: Rect {
                    left: 10,
                    top: 10,
                    right: 110,
                    bottom: 50,
                },
                is_password: false,
            },
            Element {
                id: 2,
                kind: "Button".into(),
                name: "Send".into(),
                rect: Rect {
                    left: 200,
                    top: 10,
                    right: 300,
                    bottom: 50,
                },
                is_password: false,
            },
        ],
        image_data_url: None,
    }
}

#[derive(Default)]
struct Fake {
    replies: VecDeque<&'static str>,
    executed: Vec<Action>,
    asked: Vec<String>,
    allow: bool,
    steering: VecDeque<Vec<String>>,
    contexts: Vec<String>,
}

impl Host for Fake {
    fn observe(&mut self) -> Result<Observation> {
        Ok(obs("Untitled - Notepad"))
    }
    fn plan(&mut self, context: &str, _: Option<&str>) -> Result<String> {
        self.contexts.push(context.to_string());
        Ok(self
            .replies
            .pop_front()
            .unwrap_or(r#"{"action":"wait"}"#)
            .to_string())
    }
    fn execute(&mut self, action: &Action) -> Result<String> {
        self.executed.push(action.clone());
        Ok("ok".into())
    }
    fn confirm(&mut self, description: &str, _: &str) -> bool {
        self.asked.push(description.to_string());
        self.allow
    }
    fn take_steering(&mut self) -> Vec<String> {
        self.steering.pop_front().unwrap_or_default()
    }
}

fn run(host: &mut Fake) -> Outcome {
    run_task("do it", Limits::default(), &AtomicBool::new(false), host)
}

#[test]
fn runs_steps_then_finishes() {
    let mut h = Fake::default();
    h.replies = [
        r#"{"action":"open_app","app":"notepad"}"#,
        r#"{"action":"type","text":"hello"}"#,
        r#"{"action":"done","text":"Typed hello."}"#,
    ]
    .into();
    assert_eq!(run(&mut h), Outcome::Finished("Typed hello.".into()));
    assert_eq!(h.executed.len(), 2);
    assert!(h.contexts[2].contains("Open notepad: ok"));
}

#[test]
fn resolves_elements_and_grid_points() {
    let o = obs("x");
    let click = |raw| match parse_decision(raw, &o).unwrap() {
        Decision::Act {
            action: Action::Click { x, y, .. },
            ..
        } => (x, y),
        other => panic!("{other:?}"),
    };
    assert_eq!(click(r#"{"action":"click","element":1}"#), (60, 30));
    assert_eq!(
        click(r#"{"action":"click","x":1000,"y":1000}"#),
        (1919, 1079)
    );
    assert_eq!(
        click("```json\n{\"action\":\"click\",\"x\":0,\"y\":0}\n```"),
        (0, 0)
    );
}

#[test]
fn rejects_bad_replies() {
    let o = obs("x");
    for raw in [
        "Sure, I will open it",
        r#"{"action":"click","element":99}"#,
        r#"{"action":"click","x":5000,"y":1}"#,
        r#"{"action":"open_url","url":"file:///c:/windows/system32/calc.exe"}"#,
        r#"{"action":"format_disk"}"#,
        r#"{"action":"type"}"#,
    ] {
        assert!(parse_decision(raw, &o).is_err(), "{raw}");
    }
}

#[test]
fn risky_steps_need_approval() {
    let mut h = Fake::default();
    h.replies = [r#"{"action":"click","element":2}"#].into();
    assert!(matches!(run(&mut h), Outcome::Finished(_)));
    assert_eq!(h.asked, ["Click \"Send\""]);
    assert!(h.executed.is_empty(), "denied action must not run");

    let o = obs("Windows PowerShell");
    assert!(risk(
        &Action::Type {
            text: "dir".into(),
            at: None,
            submit: false
        },
        &o
    )
    .is_some());
    let o = obs("general - Discord");
    assert!(risk(
        &Action::Keys {
            keys: vec!["enter".into()]
        },
        &o
    )
    .is_some());
    let o = obs("Untitled - Notepad");
    assert!(risk(
        &Action::OpenApp {
            app: "cmd.exe".into()
        },
        &o
    )
    .is_some());
    assert!(risk(
        &Action::OpenApp {
            app: "Spotify".into()
        },
        &o
    )
    .is_none());
    assert!(risk(
        &Action::Click {
            x: 60,
            y: 30,
            button: Button::Left,
            double: false
        },
        &o
    )
    .is_none());
}

#[test]
fn new_instructions_replace_the_pending_step() {
    let mut h = Fake::default();
    h.replies = [
        r#"{"action":"open_app","app":"notepad"}"#,
        r#"{"action":"done","text":"ok"}"#,
    ]
    .into();
    // Nothing before planning, then the user speaks while the model is thinking.
    h.steering = [vec![], vec!["use WordPad instead".to_string()]].into();
    run(&mut h);
    assert!(h.executed.is_empty());
    assert!(h.contexts[1].contains("use WordPad instead"));
}

#[test]
fn stops_when_stuck_or_cancelled() {
    let mut h = Fake::default();
    assert!(matches!(run(&mut h), Outcome::Failed(m) if m.contains("stuck")));
    assert_eq!(h.executed.len(), 3);
    let out = run_task(
        "x",
        Limits::default(),
        &AtomicBool::new(true),
        &mut Fake::default(),
    );
    assert_eq!(out, Outcome::Cancelled);
}
