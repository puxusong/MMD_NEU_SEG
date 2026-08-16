# Kaggle 训练配置
# 数据路径对应:
#   /kaggle/input/datasets/xusongpu/neu-seg-data/Datesets/img_dir/...
#   /kaggle/input/datasets/xusongpu/neu-seg-data/Datesets/annotations/...

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg.py"

data_root = "/kaggle/input/datasets/xusongpu/neu-seg-data/Datesets/"

# Kaggle T4/P100 显存通常够用，可用更大 batch 和输入
train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackDetInputs"),
]

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="Resize", scale=(512, 512), keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=2,
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_train.json",
        data_prefix=dict(img="img_dir/train/"),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_val.json",
        data_prefix=dict(img="img_dir/val/"),
        pipeline=test_pipeline,
    ),
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="annotations/instances_test.json",
        data_prefix=dict(img="img_dir/test/"),
        pipeline=test_pipeline,
    ),
)

val_evaluator = dict(ann_file=data_root + "annotations/instances_val.json")
test_evaluator = dict(ann_file=data_root + "annotations/instances_test.json")

# 预训练权重：把 pth 上传为另一个 Dataset，或放在 /kaggle/working
# 若权重 Dataset 名为 neu-seg-ckpt，路径按实际改
load_from = "/kaggle/input/datasets/xusongpu/neu-seg-ckpt/mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"

# 输出只能写 working 目录
work_dir = "/kaggle/working/work_dirs/mask-rcnn_r50_fpn_1x_neu_seg"

auto_scale_lr = dict(enable=True, base_batch_size=16)
