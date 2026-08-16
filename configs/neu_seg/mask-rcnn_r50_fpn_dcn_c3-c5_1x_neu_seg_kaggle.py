# Kaggle：Mask R-CNN R50-FPN + DCN（C3–C5）

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg_kaggle.py"

model = dict(
    backbone=dict(
        dcn=dict(type="DCNv2", deform_groups=1, fallback_on_stride=False),
        stage_with_dcn=(False, True, True, True),
    ),
)

# 与 v1 相同：普通 R50 COCO 预训练即可（DCN 层随机初始化）
# 按你 Input 里真实路径修改
load_from = (
    "/kaggle/input/datasets/xusongpu/mask-rcnn/"
    "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"
)

work_dir = "/kaggle/working/work_dirs/mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg"
