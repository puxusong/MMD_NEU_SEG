# Kaggle：Mask R-CNN R101，30 epoch

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg_kaggle.py"

model = dict(
    backbone=dict(depth=101),
)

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

# 按你 Input 里真实路径修改，或用 Notebook 重写覆盖
load_from = (
    "/kaggle/input/datasets/xusongpu/mask-rcnn-r101/"
    "mask_rcnn_r101_fpn_1x_coco_20200204-1efe0ed5.pth"
)

work_dir = "/kaggle/working/work_dirs/mask-rcnn_r101_fpn_30e_neu_seg"
