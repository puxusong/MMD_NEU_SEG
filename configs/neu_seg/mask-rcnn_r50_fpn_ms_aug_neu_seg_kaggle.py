# Kaggle：v4 多尺度 + 强增强（继承本地 ms_aug）
# 路径按你截图：code_4/code_v4（扁平）+ NEU_SEG_Data
# Notebook 里也会用 --cfg-options 覆盖；这里先写常见挂载路径。

_base_ = "./mask-rcnn_r50_fpn_ms_aug_neu_seg.py"

# 若实际是 /kaggle/input/neu-seg-data/Datesets/ 等，用 cfg-options 覆盖
data_root = "/kaggle/input/NEU_SEG_Data/Datesets/"

# 多尺度更吃显存：T4 上 32 可能 OOM，OOM 就降到 16/8
train_dataloader = dict(
    batch_size=32,
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_train.json",
        data_prefix=dict(img="img_dir/train/"),
    ),
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_val.json",
        data_prefix=dict(img="img_dir/val/"),
    ),
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_test.json",
        data_prefix=dict(img="img_dir/test/"),
    ),
)

val_evaluator = dict(ann_file=data_root + "annotations/instances_val.json")
test_evaluator = dict(ann_file=data_root + "annotations/instances_test.json")

# 权重与配置同目录时（你现在的 code_v4）由 Notebook 改成真实路径
load_from = (
    "/kaggle/input/code_4/code_v4/"
    "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"
)

work_dir = "/kaggle/working/work_dirs/mask-rcnn_r50_fpn_ms_aug_neu_seg"

auto_scale_lr = dict(enable=True, base_batch_size=16)
