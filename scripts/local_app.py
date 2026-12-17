"""本机问数启动入口：检查环境、选择历史配置或单Agent留出候选。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from app.local_runtime import preflight, run_local, serve_backend
from config.local_profile import build_local_launch, local_profile_names


def main() -> int:
    """按命令检查环境或启动本机服务，不自动提交任何问答请求。"""
    parser = argparse.ArgumentParser(description="本机研报／财报问数")
    parser.add_argument("action", choices=("check", "start", "backend"))
    parser.add_argument("--profile", choices=local_profile_names(), default="reliable")
    parser.add_argument("--smoke-seconds", type=float, default=None,
                        help="服务就绪后自动退出，仅检查启动接线，不提问或调用模型")
    arguments = parser.parse_args()
    if arguments.smoke_seconds is not None and arguments.smoke_seconds <= 0:
        parser.error("--smoke-seconds必须大于0")
    launch = build_local_launch(ROOT, arguments.profile)
    try:
        if arguments.action == "check":
            result = preflight(launch)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["ready"] else 1
        if arguments.action == "backend":
            os.environ.update(launch.environment)
            os.chdir(ROOT)
            serve_backend(launch)
            return 0
        return run_local(launch, arguments.smoke_seconds)
    except (OSError, RuntimeError, ValueError):
        print(f"本机启动未完成；请检查配置与日志：{launch.state_dir}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
