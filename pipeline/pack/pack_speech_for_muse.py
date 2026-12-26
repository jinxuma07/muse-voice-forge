#!/usr/bin/env python3
"""说话离线包自动打包器 + 纯 2 核 CPU / 8GB RAM 出厂硬门禁验收脚本。

执行流程：
1. 收集用户盲听拍板的冠军 s2 (.pth) + gpt (.ckpt) + 4 套零卡顿参考 refs_clean/ + deploy/speech/*；
2. 渲染带用户展示名与命令名的 SKILL.md 与 voice_manifest.json，打包为 <voice_id>_muse_speech_pack.tar.gz；
3. 在全新 /tmp 目录干净解压，全真运行 install_speech.sh；
4. 强制在 CUDA_VISIBLE_DEVICES="" + OMP_NUM_THREADS=2 + taskset -c 0-1 下跑真实端到端合成，
   由 psutil 独立进程树监控真实峰值 RSS；仅当 rc==0 且 peak_rss_gb <= speech_max_rss_gb 时判定 PASS！
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.common.config_loader import load_config, voice_dirs
from pipeline.common.rss_gate import run_cpu_rss_gate


def _render_skill(display_name: str, bin_name: str) -> str:
    tpl = (REPO_ROOT / "skills" / "muse-voice-speak" / "SKILL.md").read_text(encoding="utf-8")
    return tpl.replace("{{DISPLAY_NAME}}", display_name).replace("{{BIN_NAME}}", bin_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="打包说话离线包并执行纯 2 核 CPU 出厂硬门禁")
    parser.add_argument("--config", required=True, help="config.yaml 路径")
    parser.add_argument("--skip-gate", action="store_true", help="仅用于开发调试；正式交付严禁跳过门禁！")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    dirs = voice_dirs(cfg)
    voice_id = cfg["project"]["voice_id"]
    display_name = cfg["project"]["display_name"]
    sp = cfg["speech"]
    dep = cfg["deploy"]
    comp = cfg["compute"]

    s2_ckpt = Path(sp.get("selected_s2_ckpt", "")).expanduser()
    gpt_ckpt = Path(sp.get("selected_gpt_ckpt", "")).expanduser()
    if not s2_ckpt.is_file() or not gpt_ckpt.is_file():
        raise FileNotFoundError(
            "请在 config.yaml 中先填入盲听拍板后的 speech.selected_s2_ckpt 与 speech.selected_gpt_ckpt 有效路径！"
        )

    refs_src = dirs["speech_models"] / "refs_clean"
    if not refs_src.exists():
        refs_src = dirs["speech_dataset"] / "refs_clean"
    if not (refs_src / "refs_meta.json").exists():
        raise FileNotFoundError(f"未找到 4 套零卡顿参考目录: {refs_src}")

    pack_name = f"{voice_id}_muse_speech"
    stage_root = Path(tempfile.mkdtemp(prefix="mvf_pack_speech_"))
    stage = stage_root / pack_name
    (stage / "refs").mkdir(parents=True, exist_ok=True)

    try:
        print("=== [1/4] 收集说话冠军权重、4 套零卡顿参考与离线推理脚本 ===")
        shutil.copy2(s2_ckpt, stage / s2_ckpt.name)
        shutil.copy2(gpt_ckpt, stage / gpt_ckpt.name)
        for f in refs_src.iterdir():
            if f.is_file():
                shutil.copy2(f, stage / "refs" / f.name)

        shutil.copy2(REPO_ROOT / "deploy" / "speech" / "speak_cli.py", stage / "speak_cli.py")
        shutil.copy2(REPO_ROOT / "deploy" / "speech" / "install_speech.sh", stage / "install_speech.sh")
        os.chmod(stage / "speak_cli.py", 0o755)
        os.chmod(stage / "install_speech.sh", 0o755)

        bin_name = str(dep.get("speech_bin_name", "muse-speak"))
        (stage / "SKILL.md").write_text(_render_skill(display_name, bin_name), encoding="utf-8")
        manifest = {
            "voice_id": voice_id,
            "display_name": display_name,
            "s2_ckpt": s2_ckpt.name,
            "gpt_ckpt": gpt_ckpt.name,
            "bin_name": bin_name,
        }
        (stage / "voice_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        out_deploy = dirs["speech_deploy"]
        pack_path = out_deploy / f"{pack_name}_pack.tar.gz"
        print(f"=== [2/4] 打包 {pack_path.name} ===")
        with tarfile.open(pack_path, "w:gz") as tf:
            tf.add(stage, arcname=pack_name)
        size_mb = pack_path.stat().st_size / (1024 ** 2)
        print(f"  已生成离线部署包: {pack_path} ({size_mb:.2f} MB)")

        if args.skip_gate:
            print("[WARN] 已跳过纯 2 核 CPU 出厂门禁（请勿直接交付未验收包）。")
            return

        print("=== [3/4] 干净解压 + 全真安装 + 严格纯 2 核 CPU 端到端实测门禁 ===")
        verify_dir = Path(tempfile.mkdtemp(prefix="mvf_verify_speech_"))
        try:
            with tarfile.open(pack_path, "r:gz") as tf:
                tf.extractall(verify_dir)
            r_inst = subprocess.run(
                ["bash", str(verify_dir / pack_name / "install_speech.sh")],
                capture_output=True,
                text=True,
            )
            print("INSTALL STDOUT tail:\n", r_inst.stdout[-1200:])
            if r_inst.returncode != 0:
                print("INSTALL STDERR:\n", r_inst.stderr[-1500:], file=sys.stderr)
                raise RuntimeError("install_speech.sh 干净安装验收失败！")

            demo_mp3 = out_deploy / f"{voice_id}_cpu_verified_speech.mp3"
            max_rss = float(comp.get("speech_max_rss_gb", 5.8))
            threads = int(comp.get("target_cpu_threads", 2))
            bin_path = os.path.expanduser(f"~/.local/bin/{bin_name}")

            res = run_cpu_rss_gate(
                [
                    bin_path,
                    f"哈喽呀，我的{display_name}已经永久离线安家啦，以后每天都一口气顺滑陪你聊天哦！",
                    "--style", "happy",
                    "-o", str(demo_mp3),
                ],
                max_rss_gb=max_rss,
                cpu_threads=threads,
            )
            print(f"门禁结果: rc={res.returncode} | wall={res.wall_sec}s | 独立进程树真实峰值内存={res.peak_rss_gb:.2f} GB (红线 <= {max_rss:.2f} GB)")
            print("STDOUT:\n", res.stdout[-1000:])
            if res.returncode != 0:
                print("STDERR:\n", res.stderr[-1500:], file=sys.stderr)
            if not res.passed or not demo_mp3.exists() or demo_mp3.stat().st_size < 15_000:
                raise RuntimeError(
                    f"说话包未通过纯 2 核 CPU 出厂门禁！(rc={res.returncode}, peak_rss={res.peak_rss_gb:.2f} GB, limit={max_rss:.2f} GB)"
                )
        finally:
            shutil.rmtree(verify_dir, ignore_errors=True)

        print("=== [4/4] 生成可直接复制发给 Meta Muse 的部署提示卡 ===")
        prompt_txt = (
            f"我为你准备了专属离线中文语音包 {pack_path.name}（{size_mb:.1f} MB，GPT-SoVITS v2Pro 纯 CPU 永久离线版，"
            f"已通过纯 {threads} 核 CPU 验收，峰值内存 {res.peak_rss_gb:.2f} GB）。请你永久部署到你的持久化虚拟机中：\n\n"
            f"1. 将 {pack_path.name} 解压并运行里面的 {pack_name}/install_speech.sh，永久安装并注册命令 ~/.local/bin/{bin_name}；\n"
            f"2. 阅读解压包内的 {pack_name}/SKILL.md 并固化为你的长期语音技能规则；\n"
            f"3. 安装完成后，立刻用 --style happy 模式对我说一句问候语发给我试听！"
        )
        prompt_file = out_deploy / "MUSE_INSTALL_PROMPT_SPEECH.txt"
        prompt_file.write_text(prompt_txt, encoding="utf-8")
        print(f"=== 说话离线包出厂门禁 100% PASS! (峰值 {res.peak_rss_gb:.2f} GB, 总耗时 {time.time() - t0:.1f}s) ===")
        print(f"给 Muse 的复制指令已保存至: {prompt_file}")
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
