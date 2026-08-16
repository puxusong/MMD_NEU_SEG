#!/usr/bin/env python
"""MMDetection / MMEngine 训练入口。"""

from __future__ import annotations

import argparse
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.registry import RUNNERS
from mmengine.runner import Runner
from mmdet.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NEU-SEG with MMDetection")
    parser.add_argument("config", help="配置文件路径")
    parser.add_argument("--work-dir", help="工作目录，覆盖 config 中的 work_dir")
    parser.add_argument("--amp", action="store_true", help="开启混合精度训练")
    parser.add_argument("--resume", action="store_true", help="从 work_dir 最新 checkpoint 恢复")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="覆盖配置项，如 --cfg-options train_dataloader.batch_size=4",
    )
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm", "mpi"], default="none")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


def main() -> None:
    # 注册 mmdet 模块（DetLocalVisualizer / CocoDataset 等）
    register_all_modules(init_default_scope=False)

    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(args.config))[0])

    if args.amp:
        optim = cfg.optim_wrapper.get("type", "OptimWrapper")
        assert optim in ("OptimWrapper", "AmpOptimWrapper"), f"不支持的 optim_wrapper: {optim}"
        if optim == "OptimWrapper":
            cfg.optim_wrapper.type = "AmpOptimWrapper"
            cfg.optim_wrapper.loss_scale = "dynamic"

    if args.resume:
        cfg.resume = True

    if "runner_type" not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        runner = RUNNERS.build(cfg)

    runner.train()


if __name__ == "__main__":
    main()
