# Mask R-CNN R101-FPN（相对 R50：backbone=101，训练 30 epoch）

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg.py"

model = dict(
    backbone=dict(depth=101),
)

# 30 epoch：衰减点按比例从 1x 的 [8,11] 调整为约 [20,27]
max_epochs = 30
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(
        type="MultiStepLR",
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[20, 27],
        gamma=0.1,
    ),
]

load_from = "checkpoints/mask_rcnn_r101_fpn_1x_coco_20200204-1efe0ed5.pth"
work_dir = "work_dirs/mask-rcnn_r101_fpn_30e_neu_seg"
