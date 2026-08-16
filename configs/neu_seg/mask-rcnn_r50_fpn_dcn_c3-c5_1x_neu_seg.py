# Mask R-CNN R50-FPN + DCN（C3–C5）
# 相对 v1：仅在 ResNet stage2–4（即 C3–C5）的 3x3 卷积改为可变形卷积。
# 日程/数据与 v1 对齐，便于公平对比。

_base_ = "./mask-rcnn_r50_fpn_1x_neu_seg.py"

model = dict(
    backbone=dict(
        # DCNv2 = Modulated Deformable Conv（mmcv ops）
        dcn=dict(type="DCNv2", deform_groups=1, fallback_on_stride=False),
        # (C2, C3, C4, C5)：通常从 C3 开始开 DCN
        stage_with_dcn=(False, True, True, True),
    ),
)

# 暂无普通 R50 Mask R-CNN COCO 预训练：
# 非 DCN 层可加载；DCN 的 3x3 层会重新初始化（日志里出现 mismatch 属正常）。
load_from = "checkpoints/mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"

work_dir = "work_dirs/mask-rcnn_r50_fpn_dcn_c3-c5_1x_neu_seg"
