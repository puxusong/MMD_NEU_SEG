#!/usr/bin/env python
"""MMDetection 测试 / 评估入口。"""

from __future__ import annotations

import argparse
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.runner import Runner
from mmdet.utils import register_all_modules


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test NEU-SEG with MMDetection")
    parser.add_argument("config", help="配置文件路径")
    parser.add_argument("checkpoint", help="权重路径")
    parser.add_argument("--work-dir", help="评估结果输出目录")
    parser.add_argument("--show", action="store_true", help="可视化预测结果")
    parser.add_argument("--show-dir", type=str, default=None, help="可视化保存目录")
    parser.add_argument("--wait-time", type=float, default=2)
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="覆盖配置项",
    )
    parser.add_argument("--launcher", choices=["none", "pytorch", "slurm", "mpi"], default="none")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


def main() -> None:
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

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg.default_hooks.visualization.draw = True
        if args.show:
            cfg.default_hooks.visualization.show = True
            cfg.default_hooks.visualization.wait_time = args.wait_time
        if args.show_dir:
            cfg.default_hooks.visualization.show_dir = args.show_dir

    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == "__main__":
    main()
