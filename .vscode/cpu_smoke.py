"""VS Code 的小规模 CPU 训练入口，每次启动使用独立输出目录。"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import platform
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
DOTNET = Path.home() / ".dotnet" / "dotnet"
GAME_VERSION = (REPO / "engine" / "game_version.txt").read_text().strip()
GAME_DIR = Path.home() / ".local" / "share" / "sls2" / "game" / GAME_VERSION
ENGINE_PROJECT = REPO / "engine" / "Sts2Headless" / "Sts2Headless.csproj"
ENGINE_DLL = ENGINE_PROJECT.parent / "bin" / "Release" / "net9.0" / "Sts2Headless.dll"


def check_environment():
    if sys.platform != "linux" or "microsoft" not in platform.release().lower():
        raise SystemExit("请在 VS Code 左下角连接 WSL Ubuntu，再打开这个项目。")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("请选择项目 .venv/bin/python 解释器，需要 Python 3.12。")
    try:
        import numpy  # noqa: F401
        import torch
    except ImportError as error:
        raise SystemExit(f"Python 依赖尚未准备好，请在 .venv 中安装 NumPy 和 CPU 版 PyTorch。\n{error}") from error
    if not DOTNET.is_file():
        raise SystemExit(f"还缺 .NET 9 SDK，项目需要的执行文件是 {DOTNET}。")
    required = [
        GAME_DIR / "sts2.dll",
        GAME_DIR / "GodotSharp.dll",
        GAME_DIR / "0Harmony.dll",
        GAME_DIR / "res" / "localization" / "completion.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    for language in ("eng", "zhs"):
        language_dir = GAME_DIR / "res" / "localization" / language
        if not any(language_dir.glob("*.json")):
            missing.append(f"{language_dir}/（游戏自带的 JSON 文件）")
    if missing:
        details = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            f"还缺游戏文件，当前项目要求游戏 {GAME_VERSION}。\n{details}\n\n"
            "请将同版本游戏的 data_sts2_windows_x86_64/ 完整内容复制到上述游戏目录，\n"
            "再按 README 用 tools/extract_pck.py 从 SlayTheSpire2.pck 提取\n"
            "localization/eng/、localization/zhs/ 和 localization/completion.json 到 res/。\n"
            "Steam 安装目录中的游戏版本也需要与项目要求一致。"
        )
    os.environ["DOTNET_ROOT"] = str(DOTNET.parent)
    os.environ["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    os.environ["STS2_GAME_DIR"] = str(GAME_DIR)
    print(f"环境检查通过，Python {platform.python_version()}，PyTorch {torch.__version__}，游戏 {GAME_VERSION}。", flush=True)


def prepare():
    print("正在编译无头游戏引擎，首次运行会下载 .NET 编译依赖。", flush=True)
    subprocess.run(
        [str(DOTNET), "build", str(ENGINE_PROJECT), "-c", "Release", f"-p:Sts2GameVersion={GAME_VERSION}"],
        cwd=REPO,
        check=True,
    )
    print("正在检查引擎与游戏版本是否兼容。", flush=True)
    subprocess.run([str(DOTNET), str(ENGINE_DLL), "selfcheck"], cwd=REPO, check=True)
    print("引擎准备完成，可以启动小规模 CPU 训练。", flush=True)


def train():
    if not ENGINE_DLL.is_file():
        raise SystemExit("请先通过 VS Code 的“运行任务”执行“AlphaDefect 准备 CPU 训练”。")
    run_dir = REPO / "out" / f"cpu-smoke-{datetime.now():%Y%m%d-%H%M%S-%f}"
    print("开始故障机器人的小规模 CPU 战斗训练，目标 128 个决策步。", flush=True)
    print(f"日志和模型将保存到 {run_dir}", flush=True)
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "python"))
    from sts2rl.train import main

    main([
        "--character", "DEFECT",
        "--actors", "1", "--envs-per-actor", "1",
        "--actor-device", "cpu", "--learner-device", "cpu",
        "--actor-threads", "1", "--learner-threads", "2",
        "--batch-steps", "64", "--minibatch", "32", "--epochs", "1",
        "--total-steps", "128",
        "--eval-runs", "0", "--eval-envs", "0",
        "--run-fraction", "0", "--boss-fraction", "0", "--mix-fraction", "0",
        "--model-d", "64", "--model-layers", "1",
        "--save-every", "1", "--run-dir", str(run_dir),
    ])
    print(f"训练结束，模型保存在 {run_dir / 'latest.pt'}。", flush=True)


def main():
    parser = argparse.ArgumentParser(description="AlphaDefect 小规模 CPU 训练")
    parser.add_argument("--prepare", action="store_true", help="检查依赖、编译并自检引擎")
    args = parser.parse_args()
    check_environment()
    if args.prepare:
        prepare()
    else:
        train()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"引擎准备失败，请查看上方输出，命令退出码为 {error.returncode}。") from error
