//! Custom choreographies tuned for Microduck's actual ONNX command limits (`deployment-runtime.json`):
//! - Walk `body_pose` is clamped by the uniform velstand model to ±5mm / ±0.05 rad (~2.8°),
//!   so expressive lower-body motion uses `ground_pick` (true whole-body bow) and rhythmic
//!   `robot.move` (`vx` / `vy` / `vyaw` stepping & hip-twist) combined with full-range 4-axis
//!   `robot.head` (`neck/head_pitch` ±1.1 rad, `head_yaw` ±1.4 rad, `head_roll` ±0.31 rad) + `robot.mouth`.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Default)]
pub struct MotionFrame {
    pub neck_pitch: f64,
    pub head_pitch: f64,
    pub head_yaw: f64,
    pub head_roll: f64,
    pub pose_z: f64,
    pub pose_pitch: f64,
    pub pose_roll: f64,
    pub move_vx: f64,
    pub move_vy: f64,
    pub move_vyaw: f64,
    pub mouth_open: f64,
}

impl MotionFrame {
    pub fn lerp(a: Self, b: Self, t: f64) -> Self {
        // Smooth cosine ease-in-out so servos glide cleanly without jerky step jumps.
        let u = 0.5 * (1.0 - (std::f64::consts::PI * t.clamp(0.0, 1.0)).cos());
        let mix = |x: f64, y: f64| x + (y - x) * u;
        Self {
            neck_pitch: mix(a.neck_pitch, b.neck_pitch),
            head_pitch: mix(a.head_pitch, b.head_pitch),
            head_yaw: mix(a.head_yaw, b.head_yaw),
            head_roll: mix(a.head_roll, b.head_roll),
            pose_z: mix(a.pose_z, b.pose_z),
            pose_pitch: mix(a.pose_pitch, b.pose_pitch),
            pose_roll: mix(a.pose_roll, b.pose_roll),
            move_vx: mix(a.move_vx, b.move_vx),
            move_vy: mix(a.move_vy, b.move_vy),
            move_vyaw: mix(a.move_vyaw, b.move_vyaw),
            mouth_open: mix(a.mouth_open, b.mouth_open),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Keyframe {
    pub at_s: f64,
    pub frame: MotionFrame,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SyncSpeechSpec {
    pub text: &'static str,
    pub delay_ms: u64,
    pub voice: Option<&'static str>,
    pub rate: Option<&'static str>,
    pub pitch: Option<&'static str>,
    pub volume: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CustomActionSpec {
    pub name: &'static str,
    pub label: &'static str,
    pub meaning: &'static str,
    pub duration_s: f64,
    pub requires_standing: bool,
    pub uses_pose: bool,
    pub uses_move: bool,
    /// Optional built-in ONNX skill executed first to involve the whole lower body (e.g. `ground_pick`).
    pub lead_skill: Option<&'static str>,
    /// Optional short Chinese greeting spoken with lip-sync right after the motion completes.
    pub epilogue_speech: Option<&'static str>,
    /// Optional dramatic line spoken with real-time lip-sync *during* the choreography.
    pub sync_speech: Option<SyncSpeechSpec>,
}

pub const CUSTOM_ACTIONS: &[CustomActionSpec] = &[
    CustomActionSpec {
        name: "bow_welcome",
        label: "鞠躬欢迎",
        meaning: "全身弯腰深鞠躬（调用下肢俯身动作+大角度低头），起身抬头微笑并播报「欢迎光临」",
        duration_s: 1.45,
        requires_standing: true,
        uses_pose: true,
        uses_move: false,
        lead_skill: Some("ground_pick"),
        epilogue_speech: Some("欢迎光临！"),
        sync_speech: None,
    },
    CustomActionSpec {
        name: "look_around",
        label: "左右张望",
        meaning: "伸脖大角度向左观察，再大幅扫视右侧并微微转身张望，最后好奇回看前方",
        duration_s: 3.45,
        requires_standing: true,
        uses_pose: false,
        uses_move: true,
        lead_skill: None,
        epilogue_speech: None,
        sync_speech: None,
    },
    CustomActionSpec {
        name: "shy",
        label: "害羞",
        meaning: "害羞轻退半步、深低头歪头左右躲闪视线后偷偷抬头看一眼再回正",
        duration_s: 3.2,
        requires_standing: true,
        uses_pose: false,
        uses_move: true,
        lead_skill: None,
        epilogue_speech: None,
        sync_speech: None,
    },
    CustomActionSpec {
        name: "dance_wiggle",
        label: "跳舞扭屁股",
        meaning: "双脚原地左右快步扭转+左右横移踩点，同步大幅摇头晃脑和张嘴欢唱",
        duration_s: 3.8,
        requires_standing: true,
        uses_pose: false,
        uses_move: true,
        lead_skill: None,
        epilogue_speech: None,
        sync_speech: None,
    },
    CustomActionSpec {
        name: "taunt_come_here",
        label: "嘲讽·你过来啊",
        meaning: "沈腾经典「你过来啊」原地嘲讽挑衅：傲娇抬下巴歪头，慢速大角度三连勾头招手，同步浑厚嘲讽男声慢速喊出「哼……来呀！你，过，来，啊！」并实时张嘴对口型",
        duration_s: 5.20,
        requires_standing: true,
        uses_pose: false,
        uses_move: false,
        lead_skill: None,
        epilogue_speech: None,
        sync_speech: Some(SyncSpeechSpec {
            text: "哼……来呀！你，过，来，啊！",
            delay_ms: 250,
            voice: Some("zh-CN-YunjianNeural"),
            rate: Some("-30%"),
            pitch: Some("+6Hz"),
            volume: Some("+15%"),
        }),
    },
];

pub fn find_custom_action(name: &str) -> Option<&'static CustomActionSpec> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    CUSTOM_ACTIONS.iter().find(|spec| spec.name == key)
}

fn keyframes_for(name: &str) -> Option<&'static [Keyframe]> {
    const ZERO: MotionFrame = MotionFrame {
        neck_pitch: 0.0,
        head_pitch: 0.0,
        head_yaw: 0.0,
        head_roll: 0.0,
        pose_z: 0.0,
        pose_pitch: 0.0,
        pose_roll: 0.0,
        move_vx: 0.0,
        move_vy: 0.0,
        move_vyaw: 0.0,
        mouth_open: 0.0,
    };

    // Axis sign convention verified from `robotd/src/expressions.rs`:
    //   neck_pitch < 0 => neck leans FORWARD/DOWN;  neck_pitch > 0 => neck leans BACKWARD/UP
    //   head_pitch > 0 => beak tilts DOWN;          head_pitch < 0 => beak tilts UP
    //   head_yaw   > 0 => look LEFT;                head_yaw   < 0 => look RIGHT
    //   head_roll  > 0 => tilt RIGHT;               head_roll  < 0 => tilt LEFT
    //
    // Executed right after `ground_pick` whole-body bow (or standalone deep neck+head bow fallback):
    // graceful forward neck+head bow -> cheerful lift & welcome smile -> neutral.
    const BOW_WELCOME: &[Keyframe] = &[
        Keyframe { at_s: 0.0, frame: ZERO },
        Keyframe {
            at_s: 0.35,
            frame: MotionFrame {
                neck_pitch: -0.75,
                head_pitch: 0.85,
                pose_pitch: 0.05,
                mouth_open: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 0.75,
            frame: MotionFrame {
                neck_pitch: -0.75,
                head_pitch: 0.85,
                pose_pitch: 0.05,
                mouth_open: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.15,
            frame: MotionFrame {
                neck_pitch: 0.15,
                head_pitch: -0.45,
                mouth_open: 0.70,
                ..ZERO
            },
        },
        Keyframe { at_s: 1.45, frame: ZERO },
    ];

    // Full-range ±1.35 rad (~77°) head pan + held body yaw turns (net yaw ≈ 0 returns forward)!
    const LOOK_AROUND: &[Keyframe] = &[
        Keyframe { at_s: 0.0, frame: ZERO },
        Keyframe {
            at_s: 0.20,
            frame: MotionFrame {
                neck_pitch: -0.25,
                head_pitch: -0.15,
                head_yaw: 0.75,
                head_roll: -0.15,
                move_vyaw: 0.95,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 0.75,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.22,
                head_yaw: 1.35,
                head_roll: -0.26,
                move_vyaw: 0.95,
                mouth_open: 0.25,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.15,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.22,
                head_yaw: 1.35,
                head_roll: -0.26,
                move_vyaw: 0.0,
                mouth_open: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.35,
            frame: MotionFrame {
                neck_pitch: -0.25,
                head_pitch: -0.15,
                head_yaw: -0.40,
                head_roll: 0.10,
                move_vyaw: -1.05,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.15,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.22,
                head_yaw: -1.35,
                head_roll: 0.26,
                move_vyaw: -1.05,
                mouth_open: 0.25,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.50,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.22,
                head_yaw: -1.35,
                head_roll: 0.26,
                move_vyaw: 0.0,
                mouth_open: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.65,
            frame: MotionFrame {
                neck_pitch: -0.20,
                head_pitch: -0.28,
                head_yaw: -0.45,
                head_roll: -0.20,
                move_vyaw: 0.90,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 3.10,
            frame: MotionFrame {
                neck_pitch: -0.15,
                head_pitch: -0.28,
                head_yaw: 0.0,
                head_roll: -0.28,
                move_vyaw: 0.90,
                ..ZERO
            },
        },
        Keyframe { at_s: 3.45, frame: ZERO },
    ];

    // Shy little step back (`move_vx: -0.18` held) + deep forward neck/head tuck + shy peeking!
    const SHY: &[Keyframe] = &[
        Keyframe { at_s: 0.0, frame: ZERO },
        Keyframe {
            at_s: 0.20,
            frame: MotionFrame {
                neck_pitch: -0.45,
                head_pitch: 0.55,
                head_yaw: 0.50,
                head_roll: -0.22,
                move_vx: -0.18,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 0.80,
            frame: MotionFrame {
                neck_pitch: -0.68,
                head_pitch: 0.85,
                head_yaw: 0.95,
                head_roll: -0.31,
                move_vx: -0.18,
                mouth_open: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.00,
            frame: MotionFrame {
                neck_pitch: -0.68,
                head_pitch: 0.85,
                head_yaw: 0.85,
                head_roll: -0.28,
                move_vx: 0.0,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.65,
            frame: MotionFrame {
                neck_pitch: -0.65,
                head_pitch: 0.80,
                head_yaw: -0.90,
                head_roll: 0.31,
                move_vx: 0.0,
                mouth_open: 0.18,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.25,
            frame: MotionFrame {
                neck_pitch: -0.45,
                head_pitch: 0.45,
                head_yaw: 0.65,
                head_roll: -0.28,
                mouth_open: 0.28,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.75,
            frame: MotionFrame {
                neck_pitch: -0.15,
                head_pitch: 0.10,
                head_yaw: 0.20,
                head_roll: -0.22,
                mouth_open: 0.18,
                ..ZERO
            },
        },
        Keyframe { at_s: 3.20, frame: ZERO },
    ];

    // Rhythmic lower-body hip-twist & side-step with held plateaus (`vyaw` ±1.35 + `vy` ±0.16)
    // so the Walk RL gait takes 2-3 energetic alternating steps per beat (symmetric -> stays in place!)
    // synchronized with big head groove + beak bobbing.
    const DANCE_WIGGLE: &[Keyframe] = &[
        Keyframe { at_s: 0.0, frame: ZERO },
        // Beat 1: twist & step LEFT (held 0.15..0.75s)
        Keyframe {
            at_s: 0.15,
            frame: MotionFrame {
                neck_pitch: -0.30,
                head_pitch: -0.45,
                head_yaw: -0.95,
                head_roll: 0.31,
                move_vy: 0.16,
                move_vyaw: 1.35,
                mouth_open: 0.75,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 0.75,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.50,
                head_yaw: -1.05,
                head_roll: 0.31,
                move_vy: 0.16,
                move_vyaw: 1.35,
                mouth_open: 0.85,
                ..ZERO
            },
        },
        // Beat 2: twist & step RIGHT (held 0.90..1.50s)
        Keyframe {
            at_s: 0.90,
            frame: MotionFrame {
                neck_pitch: 0.15,
                head_pitch: 0.35,
                head_yaw: 0.95,
                head_roll: -0.31,
                move_vy: -0.16,
                move_vyaw: -1.35,
                mouth_open: 0.15,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.50,
            frame: MotionFrame {
                neck_pitch: 0.20,
                head_pitch: 0.40,
                head_yaw: 1.05,
                head_roll: -0.31,
                move_vy: -0.16,
                move_vyaw: -1.35,
                mouth_open: 0.20,
                ..ZERO
            },
        },
        // Beat 3: twist & step LEFT (held 1.65..2.25s)
        Keyframe {
            at_s: 1.65,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.50,
                head_yaw: -1.00,
                head_roll: 0.31,
                move_vy: 0.16,
                move_vyaw: 1.35,
                mouth_open: 0.85,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.25,
            frame: MotionFrame {
                neck_pitch: -0.35,
                head_pitch: -0.50,
                head_yaw: -1.05,
                head_roll: 0.31,
                move_vy: 0.16,
                move_vyaw: 1.35,
                mouth_open: 0.85,
                ..ZERO
            },
        },
        // Beat 4: twist & step RIGHT (held 2.40..3.00s)
        Keyframe {
            at_s: 2.40,
            frame: MotionFrame {
                neck_pitch: 0.15,
                head_pitch: 0.35,
                head_yaw: 0.95,
                head_roll: -0.31,
                move_vy: -0.16,
                move_vyaw: -1.35,
                mouth_open: 0.15,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 3.00,
            frame: MotionFrame {
                neck_pitch: 0.20,
                head_pitch: 0.40,
                head_yaw: 1.05,
                head_roll: -0.31,
                move_vy: -0.16,
                move_vyaw: -1.35,
                mouth_open: 0.25,
                ..ZERO
            },
        },
        // Finale: stop legs, joyful head lift + open beak smile -> neutral
        Keyframe {
            at_s: 3.35,
            frame: MotionFrame {
                neck_pitch: -0.25,
                head_pitch: -0.55,
                head_yaw: 0.0,
                head_roll: 0.28,
                move_vy: 0.0,
                move_vyaw: 0.0,
                mouth_open: 0.90,
                ..ZERO
            },
        },
        Keyframe { at_s: 3.80, frame: ZERO },
    ];

    // Shen Teng "你过来啊！" taunt (planted firmly in place, NO backward walking!):
    // Slow, exaggerated 3x chin-flick beckons with ~0.45s ramps + 0.30s–0.55s holds so the RL
    // head/neck servos reach full deflection, paired with real-time lip-synced mocking male speech
    // ("哼……来呀！你，过，来，啊！" via `zh-CN-YunjianNeural` @ -30% rate, +6Hz pitch).
    const TAUNT_COME_HERE: &[Keyframe] = &[
        Keyframe { at_s: 0.0, frame: ZERO },
        // Beat 1 ("哼……"): smug chin-up lean-back + cocky head tilt & hold
        Keyframe {
            at_s: 0.50,
            frame: MotionFrame {
                neck_pitch: 0.55,
                head_pitch: -0.70,
                head_yaw: -0.25,
                head_roll: 0.31,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 0.90,
            frame: MotionFrame {
                neck_pitch: 0.55,
                head_pitch: -0.70,
                head_yaw: -0.25,
                head_roll: 0.31,
                ..ZERO
            },
        },
        // Beat 2a ("来呀！"): slow forward probe -> dramatic chin-up flick back + hold
        Keyframe {
            at_s: 1.35,
            frame: MotionFrame {
                neck_pitch: -0.65,
                head_pitch: 0.25,
                head_yaw: 0.0,
                head_roll: 0.18,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 1.75,
            frame: MotionFrame {
                neck_pitch: 0.92,
                head_pitch: -1.00,
                head_yaw: 0.0,
                head_roll: 0.31,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.05,
            frame: MotionFrame {
                neck_pitch: 0.92,
                head_pitch: -1.00,
                head_yaw: 0.0,
                head_roll: 0.31,
                ..ZERO
            },
        },
        // Beat 2b ("你，过……"): 2nd slow big beckon leaning slightly left
        Keyframe {
            at_s: 2.50,
            frame: MotionFrame {
                neck_pitch: -0.65,
                head_pitch: 0.25,
                head_yaw: 0.20,
                head_roll: -0.22,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 2.95,
            frame: MotionFrame {
                neck_pitch: 0.98,
                head_pitch: -1.08,
                head_yaw: 0.15,
                head_roll: -0.31,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 3.25,
            frame: MotionFrame {
                neck_pitch: 0.98,
                head_pitch: -1.08,
                head_yaw: 0.15,
                head_roll: -0.31,
                ..ZERO
            },
        },
        // Beat 2c ("来，啊——！"): 3rd max-amplitude beckon + long smug freeze staring straight ahead
        Keyframe {
            at_s: 3.70,
            frame: MotionFrame {
                neck_pitch: -0.70,
                head_pitch: 0.30,
                head_yaw: -0.18,
                head_roll: 0.20,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 4.15,
            frame: MotionFrame {
                neck_pitch: 1.00,
                head_pitch: -1.10,
                head_yaw: -0.10,
                head_roll: 0.31,
                ..ZERO
            },
        },
        Keyframe {
            at_s: 4.70,
            frame: MotionFrame {
                neck_pitch: 1.00,
                head_pitch: -1.10,
                head_yaw: -0.10,
                head_roll: 0.31,
                ..ZERO
            },
        },
        Keyframe { at_s: 5.20, frame: ZERO },
    ];

    match name {
        "bow_welcome" => Some(BOW_WELCOME),
        "look_around" => Some(LOOK_AROUND),
        "shy" => Some(SHY),
        "dance_wiggle" => Some(DANCE_WIGGLE),
        "taunt_come_here" => Some(TAUNT_COME_HERE),
        _ => None,
    }
}

/// Evaluate the interpolated `MotionFrame` at time `t` seconds for a custom action.
pub fn sample_custom_action(name: &str, t: f64) -> Option<MotionFrame> {
    let keys = keyframes_for(name)?;
    if keys.is_empty() {
        return None;
    }
    if t <= keys[0].at_s {
        return Some(keys[0].frame);
    }
    for win in keys.windows(2) {
        let (a, b) = (win[0], win[1]);
        if t <= b.at_s {
            let span = (b.at_s - a.at_s).max(1e-6);
            return Some(MotionFrame::lerp(a.frame, b.frame, (t - a.at_s) / span));
        }
    }
    Some(keys.last().unwrap().frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_custom_choreographies_stay_within_hardware_safety_bounds() {
        assert_eq!(CUSTOM_ACTIONS.len(), 5);
        for spec in CUSTOM_ACTIONS {
            assert!(find_custom_action(spec.name).is_some());
            let start = sample_custom_action(spec.name, 0.0).unwrap();
            let end = sample_custom_action(spec.name, spec.duration_s + 0.5).unwrap();
            assert_eq!(start.pose_pitch, 0.0);
            assert_eq!(end.pose_pitch, 0.0);
            assert_eq!(end.head_yaw, 0.0);
            assert_eq!(end.move_vx, 0.0);
            assert_eq!(end.move_vy, 0.0);
            assert_eq!(end.move_vyaw, 0.0);
            assert_eq!(end.mouth_open, 0.0);

            let steps = (spec.duration_s / 0.05).ceil() as usize;
            let mut max_motion = 0.0_f64;
            for i in 0..=steps {
                let f = sample_custom_action(spec.name, i as f64 * 0.05).unwrap();
                assert!((-1.57..=1.04).contains(&f.neck_pitch));
                assert!((-1.57..=1.57).contains(&f.head_pitch));
                assert!((-2.50..=2.50).contains(&f.head_yaw));
                assert!((-0.43..=0.43).contains(&f.head_roll));
                assert!((-0.025..=0.01).contains(&f.pose_z));
                assert!((-0.25..=0.25).contains(&f.pose_pitch));
                assert!((-0.25..=0.25).contains(&f.pose_roll));
                assert!((-0.30..=0.30).contains(&f.move_vx));
                assert!((-0.20..=0.20).contains(&f.move_vy));
                assert!((-1.50..=1.50).contains(&f.move_vyaw));
                assert!((0.0..=1.0).contains(&f.mouth_open));
                max_motion = max_motion
                    .max(f.head_pitch.abs())
                    .max(f.head_yaw.abs())
                    .max(f.move_vyaw.abs());
            }
            assert!(max_motion > 0.8, "choreography {} range too small", spec.name);
        }
    }
}
