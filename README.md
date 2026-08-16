# NEU-SEG 实例分割项目（MMDetection）

基于 [MMDetection](https://github.com/open-mmlab/mmdetection) 的 Mask R-CNN，在 NEU-SEG 上做**实例分割**（3 类缺陷）。

## 实验结果（v1）

| 项目 | 内容 |
|------|------|
| 模型 | Mask R-CNN + ResNet50-FPN |
| 预训练 | COCO `mask_rcnn_r50_fpn_1x_coco` |
| 输入尺寸 | 512×512（keep_ratio） |
| 训练设置 | 12 epoch（1x），batch_size=8，AMP，MultiStepLR @ 8/11 |
| 训练平台 | Kaggle GPU T4 |
| 最优权重 | `best_coco_segm_mAP_epoch_11_v1.pth`（验证集 segm_mAP 最优，第 11 epoch） |

### 验证集（Kaggle，Epoch 12 日志）

| 指标 | 数值 |
|------|------|
| bbox_mAP | 0.544 |
| segm_mAP | 0.472 |
| segm_mAP_50 | 0.830 |

### 测试集（本地复现，`best_coco_segm_mAP_epoch_11_v1.pth`）

| 指标 | 数值 |
|------|------|
| **bbox_mAP** | **0.561** |
| bbox_mAP_50 | 0.871 |
| bbox_mAP_75 | 0.618 |
| **segm_mAP** | **0.481** |
| segm_mAP_50 | 0.846 |
| segm_mAP_75 | 0.493 |
| segm_mAP_s / m / l | 0.396 / 0.594 / 0.664 |

```bash
python tools/test.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py best_coco_segm_mAP_epoch_11_v1.pth
```

## 实验结果（v2：R50 → R101）

相对 v1 主要改动：**backbone `depth=50` → `101`**，训练加长到 **30 epoch**（milestones `[20,27]`），Kaggle 上 batch_size 可提到 16/32。

| 项目 | 内容 |
|------|------|
| 模型 | Mask R-CNN + ResNet101-FPN |
| 预训练 | COCO `mask_rcnn_r101_fpn_1x_coco` |
| 输入尺寸 | 512×512（keep_ratio） |
| 训练设置 | 30 epoch，AMP，MultiStepLR @ 20/27 |
| 训练平台 | Kaggle GPU |
| 最优权重 | `best_coco_segm_mAP_epoch_21.pth`（验证集 segm_mAP 最优，第 21 epoch） |
| 配置 | `configs/neu_seg/mask-rcnn_r101_fpn_1x_neu_seg.py` / `..._kaggle.py` |

### 测试集（本地复现，`best_coco_segm_mAP_epoch_21.pth`）

| 指标 | 数值 |
|------|------|
| **bbox_mAP** | **0.560** |
| bbox_mAP_50 | 0.861 |
| bbox_mAP_75 | 0.625 |
| **segm_mAP** | **0.485** |
| segm_mAP_50 | 0.846 |
| segm_mAP_75 | 0.504 |
| segm_mAP_s / m / l | 0.385 / 0.618 / 0.712 |

```bash
python tools/test.py configs/neu_seg/mask-rcnn_r101_fpn_1x_neu_seg.py best_coco_segm_mAP_epoch_21.pth
```

### v1 vs v2 测试集对比

| 指标 | v1 R50<br>`epoch_11_v1` | v2 R101<br>`epoch_21` | 差值 |
|------|-------------------------|----------------------|------|
| **segm_mAP** | 0.481 | **0.485** | +0.004 |
| segm_mAP_50 | 0.846 | 0.846 | 0 |
| segm_mAP_75 | 0.493 | **0.504** | +0.011 |
| segm_mAP_s | **0.396** | 0.385 | −0.011 |
| segm_mAP_m | 0.594 | **0.618** | +0.024 |
| segm_mAP_l | 0.664 | **0.712** | +0.048 |
| **bbox_mAP** | **0.561** | 0.560 | −0.001 |
| bbox_mAP_50 | **0.871** | 0.861 | −0.010 |

**结论：** 仅加深 backbone 到 R101 并延长到 30 epoch，主指标几乎打平（segm_mAP +0.4 个点）；中大目标和更严 IoU（75）略好，小目标略差。后续提升更宜从增强/多尺度/检测头等入手。

```bash
# 下载 R101 COCO 预训练
python tools/download_checkpoints.py --proxy http://127.0.0.1:10809

# Kaggle 训练示例
python tools/train.py configs/neu_seg/mask-rcnn_r101_fpn_1x_neu_seg_kaggle.py --amp \
  --cfg-options train_dataloader.batch_size=16 max_epochs=30 train_cfg.max_epochs=30 \
  param_scheduler.1.end=30 param_scheduler.1.milestones="[20,27]"
```

## 实验结果（v3：R50 + DCN）

相对 v1：backbone 仍为 **ResNet-50**，在 **C3–C5** 的 3×3 卷积改为 **DCNv2**。

| 项目 | 内容 |
|------|------|
| 模型 | Mask R-CNN + ResNet50-FPN + DCNv2（C3–C5） |
| 相对 v1 改动 | `dcn=dict(type='DCNv2', ...)`，`stage_with_dcn=(False, True, True, True)` |
| 预训练 | R50 COCO Mask R-CNN；DCN 层重新初始化 |
| 训练设置 | 最多 100 epoch，EarlyStopping（`coco/segm_mAP`，patience=15），AMP |
| 训练平台 | Kaggle GPU |
| 最优权重 | `best_coco_segm_mAP_epoch_14.pth`（第 14 epoch） |
| 本地 / Kaggle 配置 | `mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg.py` / `..._kaggle.py` |

### 验证集（Kaggle 训练日志截图）

| 指标 | 数值 | 说明 |
|------|------|------|
| **segm_mAP（最优）** | **0.476** | Epoch 14，`save_best` 记录 |
| bbox_mAP（同期） | 0.532 | Epoch 14 验证日志 |
| 早停触发 | 约 Epoch 19 | 连续 15 个 epoch 未超过最优 |

### 与 v1 / v2 验证集对比（仅供参考）

| 版本 | 模型 | 验证 segm_mAP | 备注 |
|------|------|---------------|------|
| v1 | R50 | 0.472 | 12 epoch |
| v2 | R101 | — | README 主记录为测试集 0.485 |
| v3 | R50+DCN | **0.476** | 最优在 epoch 14 |

**结论（基于截图）：** DCN 验证集略高于 v1（0.476 vs 0.472），提升很小。

```bash
# Kaggle 开训示例
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg_kaggle.py --amp \
  --cfg-options train_dataloader.batch_size=24
```

> 需要 mmcv CUDA ops。batch 建议 24～32；过大（如 64）易 OOM。

## 实验结果（v4：R50 + 多尺度 + 强增强）

相对 v1：**backbone 不变**，只改训练增强与日程。测试仍固定 **512×512**，便于与 v1 对比。

| 项目 | 内容 |
|------|------|
| 模型 | Mask R-CNN + ResNet50-FPN（同 v1） |
| 相对 v1 改动 | `RandomChoiceResize`（短边约 384–768）+ 三向 `RandomFlip` + `PhotoMetricDistortion` |
| 训练设置 | 最多 50 epoch，MultiStepLR @ 33/45，EarlyStopping（`coco/segm_mAP`，patience=15），batch_size=32，AMP |
| 训练平台 | Kaggle GPU T4 |
| 最优权重 | `best_coco_segm_mAP_epoch_34_V4.pth`（验证集 segm_mAP 最优，第 34 epoch） |
| 预训练 | 同 v1 R50 COCO Mask R-CNN |
| 本地 / Kaggle 配置 | `mask-rcnn_r50_fpn_ms_aug_neu_seg.py` / `..._kaggle.py` |

### 验证集（Kaggle，Epoch 38 日志附近）

| 指标 | 数值 |
|------|------|
| bbox_mAP | 0.531 |
| segm_mAP | 0.514 |

### 测试集（本地复现，`best_coco_segm_mAP_epoch_34_V4.pth`）

| 指标 | 数值 |
|------|------|
| **bbox_mAP** | **0.594** |
| bbox_mAP_50 | 0.889 |
| bbox_mAP_75 | 0.661 |
| **segm_mAP** | **0.515** |
| segm_mAP_50 | 0.862 |
| segm_mAP_75 | 0.564 |
| segm_mAP_s / m / l | 0.430 / 0.637 / 0.775 |

```bash
python tools/test.py configs/neu_seg/mask-rcnn_r50_fpn_ms_aug_neu_seg.py best_coco_segm_mAP_epoch_34_V4.pth
```

### v1 / v2 / v4 测试集对比

| 指标 | v1 R50 | v2 R101 | v4 R50+MS+Aug | v4−v1 |
|------|--------|---------|---------------|-------|
| **segm_mAP** | 0.481 | 0.485 | **0.515** | **+0.034** |
| segm_mAP_50 | 0.846 | 0.846 | **0.862** | +0.016 |
| segm_mAP_75 | 0.493 | 0.504 | **0.564** | +0.071 |
| segm_mAP_s | 0.396 | 0.385 | **0.430** | +0.034 |
| segm_mAP_m | 0.594 | 0.618 | **0.637** | +0.043 |
| segm_mAP_l | 0.664 | 0.712 | **0.775** | +0.111 |
| **bbox_mAP** | 0.561 | 0.560 | **0.594** | **+0.033** |

**结论：** 多尺度 + 强增强相对 v1 提升明显（segm_mAP +3.4 个点），也明显优于仅加深 R101 / 加 DCN；小目标与更严 IoU（75）同步改善。

```bash
# 本地
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_ms_aug_neu_seg.py --amp

# Kaggle（多尺度更吃显存，OOM 时把 batch 降到 16/8）
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_ms_aug_neu_seg_kaggle.py --amp \
  --cfg-options train_dataloader.batch_size=32
```

## 数据说明

| 项目 | 内容 |
|------|------|
| 缺陷类别 | `inclusion` / `patches` / `scratches`（mask 像素值 1/2/3） |
| 原图尺寸 | 200×200 |
| 已有划分 | `Datesets/img_dir/{train,val,test}` + `ann_dir/...` |
| 数量 | train 3129 / val 894 / test 447 |

NEU-SEG 原始标注是语义分割 mask。本项目用连通域拆成实例后转成 COCO 格式，供 Mask R-CNN 训练。

## 目录结构

```text
MMD_NEU-SEG/
├── Datesets/
│   ├── img_dir/{train,val,test}/
│   ├── ann_dir/{train,val,test}/
│   ├── data/{imgs,masks}/          # 全量原始数据
│   └── annotations/               # 转换后的 COCO json（运行脚本生成）
├── configs/neu_seg/
│   ├── mask-rcnn_r50_fpn_1x_neu_seg.py
│   ├── mask-rcnn_r50_fpn_1x_neu_seg_kaggle.py
│   ├── mask-rcnn_r101_fpn_1x_neu_seg.py
│   ├── mask-rcnn_r101_fpn_1x_neu_seg_kaggle.py
│   ├── mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg.py
│   ├── mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg_kaggle.py
│   ├── mask-rcnn_r50_fpn_ms_aug_neu_seg.py
│   └── mask-rcnn_r50_fpn_ms_aug_neu_seg_kaggle.py
├── tools/
│   ├── convert_neu_seg_to_coco.py
│   ├── browse_dataset.py
│   ├── train.py
│   ├── test.py
│   └── infer.py
├── best_coco_segm_mAP_epoch_11_v1.pth  # v1 最优权重（R50）
├── best_coco_segm_mAP_epoch_21.pth     # v2 最优权重（R101）
├── best_coco_segm_mAP_epoch_34_V4.pth # v4 最优权重（R50 + MS + Aug）
├── analyze_dataset.py
└── requirements.txt
```

## 环境安装

```bash
# 1) 安装 PyTorch（按本机 CUDA 选择）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 2) 安装 OpenMMLab
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
mim install mmdet

# 3) 其余依赖
pip install pycocotools opencv-python tqdm matplotlib
```

无 GPU 时把推理 `--device cpu`，训练建议使用 GPU。

## 快速开始

在项目根目录执行：

### 1. 转成 COCO 标注

```bash
python tools/convert_neu_seg_to_coco.py --dataset-root Datesets --out-dir Datesets/annotations
```

生成：

- `Datesets/annotations/instances_train.json`
- `Datesets/annotations/instances_val.json`
- `Datesets/annotations/instances_test.json`

### 2.（可选）抽查标注

```bash
python tools/browse_dataset.py --split train --num 20 --not-show
```

### 3. 训练

```bash
# 本地（4GB 显存建议 batch_size=1 + --amp）
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py --amp

# Kaggle
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg_kaggle.py --amp
```

常用覆盖：

```bash
# 显存不够时减小 batch size（会按 base_batch_size 自动缩放 lr）
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py --cfg-options train_dataloader.batch_size=2

# 混合精度
python tools/train.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py --amp
```

权重与日志默认写到 `work_dirs/mask-rcnn_r50_fpn_1x_neu_seg/`。

### 4. 测试评估

```bash
python tools/test.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py ^
  best_coco_segm_mAP_epoch_11_v1.pth
```

评估指标：`bbox mAP` + `segm mAP`。

### 5. 推理可视化

```bash
python tools/infer.py configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py ^
  best_coco_segm_mAP_epoch_11_v1.pth ^
  Datesets/img_dir/test ^
  --out-dir outputs/infer --score-thr 0.3
```

## 配置要点

- 模型：Mask R-CNN + ResNet50-FPN，`num_classes=3`
- 输入：Resize 到 512×512（keep_ratio）
- 训练：12 epoch，MultiStepLR @ 8/11，COCO 预训练初始化
- 指标：验证集 `coco/segm_mAP` 最优 checkpoint 自动保存

## 数据质量分析

```bash
python analyze_dataset.py --data-root Datesets/data --save-plots
```

## 常见问题

1. **`pycocotools` 安装失败（Windows）**  
   可试：`pip install pycocotools-windows`，或使用 conda。

2. **预训练权重下载失败**  
   删除/注释配置里的 `load_from`，仅用 ImageNet backbone 训练（收敛更慢）。

3. **为什么是实例分割而不是语义分割？**  
   MMDetection 主打检测/实例分割。语义分割请用 MMSegmentation；本项目将语义 mask 按连通域转为实例，适配 Mask R-CNN。

4. **为什么默认只训 12 epoch？**  
   使用 COCO 预训练时，MMDetection 1x schedule（12 epoch）通常足够微调；本实验第 11 epoch 已达最优。需要可再试 24/36 epoch。
