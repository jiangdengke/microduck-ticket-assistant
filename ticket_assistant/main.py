"""CLI entrypoint for the on-device Microduck flight ticket assistant."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import signal
import sys
import threading

from .config import load_config
from .pipeline import TicketAssistantPipeline
from .server import ControlHTTPServer


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", "-c", default=argparse.SUPPRESS, help="可选 JSON 配置文件路径")
    common.add_argument("--verbose", "-v", action="store_true", default=argparse.SUPPRESS, help="输出调试日志")

    parser = argparse.ArgumentParser(
        prog="ticket_assistant",
        parents=[common],
        description="Microduck 鸭子本机独立版：接管麦克风与相机 -> 提取机票信息(阿里云Agent占位) -> TTS扬声器播报",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", parents=[common], help="启动完整常驻服务（麦克风 VAD 监听 + 相机流 + HTTP 控制接口）")
    p_run.add_argument("--no-mic", action="store_true", help="暂不启动麦克风 VAD，仅保留手动/HTTP 触发")
    p_run.add_argument("--no-http", action="store_true", help="关闭 HTTP 控制接口")
    p_run.add_argument("--demo", action="store_true", help="阿里云占位模式返回示例机票并播报完整航班信息")

    p_scan = sub.add_parser("scan", parents=[common], help="手动执行一次：相机抓帧 -> 机票识别 -> TTS 扬声器播报")
    p_scan.add_argument("--demo", action="store_true", help="使用示例机票播报完整航班信息")
    p_scan.add_argument("--no-announce", action="store_true", help="抓拍前不播报提示语")
    p_scan.add_argument("--save-dir", default="", help="保存抓拍图片到指定目录")

    p_speak = sub.add_parser("speak", parents=[common], help="测试 TTS 合成并通过鸭子扬声器播报")
    p_speak.add_argument("text", help="要播报的中文内容")
    p_speak.add_argument("--provider", choices=("edge", "aliyun", "mock"), help="临时覆盖 TTS 引擎")

    p_mic = sub.add_parser("test-mic", parents=[common], help="测试接管 HAT 麦克风并录制一段 WAV")
    p_mic.add_argument("--seconds", type=float, default=3.0, help="录音时长（秒）")
    p_mic.add_argument("--out", default="/tmp/duck-mic-test.wav", help="输出 WAV 路径")

    p_cam = sub.add_parser("test-camera", parents=[common], help="测试唤醒 mediad 相机并抓取一帧转正 PNG")
    p_cam.add_argument("--out", default="/tmp/duck-cam-test.png", help="输出 PNG 路径")

    args = parser.parse_args(argv)
    _configure_logging(bool(getattr(args, "verbose", False)))
    cfg = load_config(getattr(args, "config", None))

    if args.command == "speak":
        if args.provider:
            cfg.tts.provider = args.provider
        pipeline = TicketAssistantPipeline(cfg)
        pipeline.speak_text(args.text)
        print(json.dumps({"ok": True, "provider": pipeline.tts.name, "text": args.text}, ensure_ascii=False))
        return 0

    if args.command == "test-mic":
        pipeline = TicketAssistantPipeline(cfg)
        seg = pipeline.microphone.record_once(args.seconds)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(seg.wav_bytes)
        print(
            json.dumps(
                {
                    "ok": True,
                    "device": pipeline.microphone.device,
                    "out": str(out),
                    "duration_s": seg.duration_s,
                    "rms_dbfs": seg.rms_dbfs,
                    "peak_dbfs": seg.peak_dbfs,
                    "bytes": len(seg.wav_bytes),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "test-camera":
        pipeline = TicketAssistantPipeline(cfg)
        frame = pipeline.camera.capture_png()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(frame.png_bytes)
        print(
            json.dumps(
                {
                    "ok": True,
                    "out": str(out),
                    "width": frame.width,
                    "height": frame.height,
                    "bytes": len(frame.png_bytes),
                },
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "scan":
        if args.demo:
            cfg.agent.demo_mode = True
        if args.save_dir:
            cfg.save_artifacts_dir = args.save_dir
        pipeline = TicketAssistantPipeline(cfg)
        pipeline.start(enable_microphone=False)
        try:
            record = pipeline.trigger_ticket_scan(
                trigger_source="cli",
                demo=args.demo,
                announce=not args.no_announce,
            )
            print(json.dumps(record.to_dict(), ensure_ascii=False, indent=2))
            return 0 if not record.speak_error else 1
        finally:
            pipeline.stop()

    if args.command == "run":
        if args.demo:
            cfg.agent.demo_mode = True
        pipeline = TicketAssistantPipeline(cfg)
        server = ControlHTTPServer(cfg.server, pipeline) if (cfg.server.enabled and not args.no_http) else None
        stop_event = threading.Event()

        def _handle_signal(signum: int, _frame: object) -> None:
            logging.getLogger(__name__).info("收到退出信号 (%s)，正在释放麦克风与相机…", signum)
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        pipeline.start(enable_microphone=not args.no_mic)
        if server:
            server.start()
        try:
            while not stop_event.wait(0.5):
                pass
        finally:
            if server:
                server.stop()
            pipeline.stop()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
