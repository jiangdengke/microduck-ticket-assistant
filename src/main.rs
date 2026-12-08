//! CLI entrypoint for the on-device Microduck flight ticket assistant.

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use serde_json::json;
use tracing::{error, info};

use microduck_ticket_assistant::config::load_config;
use microduck_ticket_assistant::pipeline::TicketAssistantPipeline;
use microduck_ticket_assistant::server::ControlHTTPServer;

#[derive(Debug, Parser)]
#[command(
    name = "ticket-assistant",
    about = "Microduck 鸭子本机独立版：HAT 麦克风 Silero VAD -> 百炼 ASR/VL -> V17 测距 -> TTS 扬声器播报"
)]
struct Cli {
    /// 可选 JSON 配置文件路径
    #[arg(short = 'c', long = "config", global = true)]
    config: Option<PathBuf>,

    /// 输出调试日志
    #[arg(short = 'v', long = "verbose", global = true)]
    verbose: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// 启动完整常驻服务（麦克风 VAD 监听 + 相机流 + HTTP 控制接口）
    Run {
        /// 暂不启动麦克风 VAD，仅保留手动/HTTP 触发
        #[arg(long)]
        no_mic: bool,
        /// 关闭 HTTP 控制接口
        #[arg(long)]
        no_http: bool,
        /// 阿里云占位模式返回示例机票并播报完整航班信息
        #[arg(long)]
        demo: bool,
    },
    /// 手动执行一次：相机抓帧 -> 机票识别 -> TTS 扬声器播报
    Scan {
        /// 使用示例机票播报完整航班信息
        #[arg(long)]
        demo: bool,
        /// 抓拍前不播报提示语
        #[arg(long)]
        no_announce: bool,
        /// 保存抓拍图片到指定目录
        #[arg(long, default_value = "")]
        save_dir: String,
    },
    /// 测试 TTS 合成并通过鸭子扬声器播报
    Speak {
        /// 要播报的中文内容
        text: String,
        /// 临时覆盖 TTS 引擎 (edge | aliyun | mock)
        #[arg(long)]
        provider: Option<String>,
    },
    /// 测试接管 HAT 麦克风并录制一段 WAV
    TestMic {
        /// 录音时长（秒）
        #[arg(long, default_value_t = 3.0)]
        seconds: f64,
        /// 输出 WAV 路径
        #[arg(long, default_value = "/tmp/duck-mic-test.wav")]
        out: PathBuf,
    },
    /// 测试唤醒 mediad 相机并抓取一帧转正 PNG
    TestCamera {
        /// 输出 PNG 路径
        #[arg(long, default_value = "/tmp/duck-cam-test.png")]
        out: PathBuf,
    },
}

fn init_logging(verbose: bool) {
    let default_level = if verbose { "debug" } else { "info" };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .compact()
        .init();
}

async fn wait_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("收到 SIGINT，正在释放麦克风与相机…");
            }
            _ = sigterm.recv() => {
                info!("收到 SIGTERM，正在释放麦克风与相机…");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        info!("收到退出信号，正在释放麦克风与相机…");
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let cli = Cli::parse();
    init_logging(cli.verbose);

    let mut cfg = match load_config(cli.config.as_deref(), None) {
        Ok(c) => c,
        Err(e) => {
            error!("{e}");
            return ExitCode::from(2);
        }
    };

    match cli.command {
        Command::Speak { text, provider } => {
            if let Some(p) = provider {
                cfg.tts.provider = p;
            }
            let pipeline = match TicketAssistantPipeline::new(cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = pipeline.speak_text(&text).await {
                error!("{e}");
                return ExitCode::FAILURE;
            }
            println!(
                "{}",
                json!({
                    "ok": true,
                    "provider": pipeline.tts.name(),
                    "text": text,
                })
            );
            ExitCode::SUCCESS
        }

        Command::TestMic { seconds, out } => {
            let pipeline = match TicketAssistantPipeline::new(cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let seg = match pipeline.microphone.record_once(seconds).await {
                Ok(s) => s,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(parent) = out.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&out, &seg.wav_bytes) {
                error!("写入 WAV 失败: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "{}",
                json!({
                    "ok": true,
                    "device": pipeline.microphone.device(),
                    "out": out.display().to_string(),
                    "duration_s": seg.duration_s,
                    "rms_dbfs": seg.rms_dbfs,
                    "peak_dbfs": seg.peak_dbfs,
                    "bytes": seg.wav_bytes.len(),
                })
            );
            ExitCode::SUCCESS
        }

        Command::TestCamera { out } => {
            let pipeline = match TicketAssistantPipeline::new(cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            let frame = match pipeline.camera.capture_png().await {
                Ok(f) => f,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(parent) = out.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&out, &frame.png_bytes) {
                error!("写入 PNG 失败: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "{}",
                json!({
                    "ok": true,
                    "out": out.display().to_string(),
                    "width": frame.width,
                    "height": frame.height,
                    "bytes": frame.png_bytes.len(),
                })
            );
            ExitCode::SUCCESS
        }

        Command::Scan {
            demo,
            no_announce,
            save_dir,
        } => {
            if demo {
                cfg.agent.demo_mode = true;
            }
            if !save_dir.is_empty() {
                cfg.save_artifacts_dir = save_dir;
            }
            let pipeline = match TicketAssistantPipeline::new(cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = pipeline.start(false).await {
                error!("{e}");
                return ExitCode::FAILURE;
            }
            let res = pipeline
                .trigger_ticket_scan("cli", None, None, demo, Some(!no_announce))
                .await;
            pipeline.stop().await;
            match res {
                Ok(rec) => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&rec.to_json()).unwrap_or_default()
                    );
                    if rec.speak_error.is_empty() {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(e) => {
                    error!("{e}");
                    ExitCode::FAILURE
                }
            }
        }

        Command::Run {
            no_mic,
            no_http,
            demo,
        } => {
            if demo {
                cfg.agent.demo_mode = true;
            }
            let server_cfg = cfg.server.clone();
            let pipeline = match TicketAssistantPipeline::new(cfg) {
                Ok(p) => p,
                Err(e) => {
                    error!("{e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) = pipeline.start(!no_mic).await {
                error!("{e}");
                return ExitCode::FAILURE;
            }
            let mut server = if server_cfg.enabled && !no_http {
                match ControlHTTPServer::start(&server_cfg, pipeline.clone()).await {
                    Ok(s) => Some(s),
                    Err(e) => {
                        error!("启动 HTTP 控制接口失败: {e}");
                        pipeline.stop().await;
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                None
            };

            wait_shutdown_signal().await;

            if let Some(s) = server.as_mut() {
                s.stop().await;
            }
            pipeline.stop().await;
            ExitCode::SUCCESS
        }
    }
}
