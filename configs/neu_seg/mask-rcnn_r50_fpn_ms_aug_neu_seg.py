# v4：Mask R-CNN R50-FPN + 多尺度 + 强增强
# 相对 v1：仅改 train pipeline 与训练日程；backbone / 预训练 / 测试尺寸不变，便于对比。

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg.py"

backend_args = None

# 多尺度：短边约 384–768；测试仍固定 512，与 v1 对齐
train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(
        type="RandomChoiceResize",
        scales=[
            (640, 384),
            (640, 448),
            (768, 512),
            (768, 576),
            (896, 640),
            (896, 704),
            (1024, 768),
        ],
        keep_ratio=True,
    ),
    # 水平 / 竖直 / 对角翻转（工业缺陷无固定朝向）
    dict(
        type="RandomFlip",
        prob=0.75,
        direction=["horizontal", "vertical", "diagonal"],
    ),
    dict(
        type="PhotoMetricDistortion",
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18,
    ),
    dict(type="PackDetInputs"),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

# 更长日程 + 早停：增强更强，需要更多 epoch；到顶会自动停
max_epochs = 50
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)

param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(
        type="MultiStepLR",
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[33, 45],
        gamma=0.1,
    ),
]

custom_hooks = [
    dict(
        type="EarlyStoppingHook",
        monitor="coco/segm_mAP",
        patience=15,
        rule="greater",
        min_delta=0.001,
    ),
]

work_dir = "work_dirs/mask-rcnn_r50_fpn_ms_aug_neu_seg"
