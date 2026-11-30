# YOLO-tcy_v5 — Clean GMLS-v2 baseline

Only the best GMLS-v2+DMLS correction+Fine Scale+BHLR-v2(P3)+ADD run from v4 is copied.

## What is preserved?
- Source Python files needed by the chosen model and training/evaluation commands.
- Baseline experiment config reconstructed from the TRAINED checkpoint: `configs/experiments/best_baseline.yaml`.
- Original v4 YAML archived at `docs/source_v4_training.yaml` for provenance (it may differ from trained config).
- RGB/TIR dataset YAML copied into `configs/datasets` (original image data stays external).
- Matching YOLO26m pretrained weights found in v4 (see migration manifest).
- FULL experiment folder at `runs/rlsfa_gtga_bhlr_gmls_v2/yolo26m_UAVCB_GMLSv2_DMLS-Correction_Fine_Scale_BHLRv2-P3_ADD_rgb1920_sem640_tir640_seed0_scratch_bs32_r6_bhlrnew_newbest` (best/last weights, logs, and recorded results).

## Verify without training
```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v5
python verify_v5.py
bash scripts/validate_best.sh 3
```

## Retrain only when intended
```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v5
# Edit configs/experiments/best_baseline.yaml (train.device especially) before training
bash scripts/train_baseline.sh
```

The saved checkpoint metadata is unmodified. Its embedded dataset paths may still point to v4.
The validation helper overrides RGB/TIR YAML so it uses the v5 copies.
Do not delete v4 until strict load and validation metrics match.

## Provenance
See `docs/migration_manifest.json` for SHA256 and copied file paths.
# AGLP-Net V1 — 独立补丁

基础分支：[`backup-20261130`](https://github.com/T1157806365/YOLO-tcy_v5/tree/backup-20261130)，提交 `835f57abf073baaeda17429d27833b2eb181e368`。

本包只添加文件，不修改基础源码，不继承或调用 GMLS、CDGR、旧 ROI Guide、旧 ROI sampler、旧 ROI runner、旧 aligner 等。仅使用 `models/rgbt_model.py` 中 `RGBTDetectionModel`、原 RSDT 配对数据/Letterbox 接口以及基础 runtime/evaluator。新模型与旧 checkpoint 不兼容。

## 文件及作用

- `aglp/acri.py`: RGB/TIR 独立响应、双向非同位置交互（全 P3 查询，32 个对侧稀疏候选 key）、可靠性门控、中心/尺寸/位置不确定性、语义关联、连续 ROI 范围及范围损失、动态重叠 Diverse Top-K、全 TIR 软概率先验。
- `aglp/alga.py`: 原生 RGB ROI P3 查询和整幅 TIR P3 搜索特征；基于预测双模态尺寸比的横纵独立尺度先验；5 个乘法尺度假设、7×7 动态目标加权模板、全位置 grouped correlation、有效性 mask、局部峰值软聚合、中心与 log-scale 残差；新的三维相关性 KL 监督及 GeoCenter/Size/GIoU。这里重新实现相关性，**不是旧 DMLS/FFT/CDGR**；尺度候选乘数共享，精修的横纵尺度独立。
- `aglp/geometry.py`: 动态像素边界归一化坐标（YOLO xywh 约定）、Letterbox 双向转换、一次采样、局部 GT 生成和可见率；统一使用 `align_corners=False`。TIR 区域不单独平移回界内，越界位置以 mask 抑制。
- `aglp/model.py`: 独立全局 RGB/TIR Backbone 和局部 RGB/TIR Backbone，RGB local P3 复用给 ALGA；TIR global P3 复用搜索；P3/P4/P5 masked Add、原生 Neck/Detect 与局部预测映射及 NMS。无旧全局融合辅助检测头。新模型只阻断采样参数及 TIR 先验梯度，几何损失仍更新 ALGA 及其共享特征提取器。
- `aglp/runner.py`: 独立 DDP/单卡训练、AMP、梯度累积、非有限梯度 backoff、验证、checkpoint、可视化、复杂度与速度统计。
- `aglp/selftest.py`: CPU 模块/坐标/反向测试；不需要 Ultralytics 或模型权重。
- `train_aglp.py`, `val_aglp.py`, `check_aglp.py`: 独立入口。
- `configs/experiments/aglp/{uavcb,lrdd,antiuav}_aglp_v1_100e.yaml`: 三套独立配置。数据集配置指向基础分支原有 YAML。

## 安装

把 `AGLP_Net_V1.zip` 上传至项目根目录（或者更改路径）。在备份分支对应工作区执行。不要执行 git reset，也不要覆盖旧代码。

```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v5
unzip -n AGLP_Net_V1.zip -d .
python check_aglp.py
```

检查脚本会核对基础文件 Git blob SHA。服务器若有本地修改，会提示 CHANGED 而不自动覆盖。

## Smoke test（单卡、真实数据和官方 PT）

```bash
python -u train_aglp.py --cfg configs/experiments/aglp/uavcb_aglp_v1_100e.yaml --device 2 --smoke
```

Smoke 仅尝试少量批次，强制训练辅助 RGB 候选以覆盖正几何分支，不写入正式 checkpoint。出现 `[SMOKE PASS]` 后才开始正式训练。这里不是完整训练结果。

## 正式训练（默认双卡 5,6）

```bash
mkdir -p logs pid
nohup python -u train_aglp.py --cfg configs/experiments/aglp/uavcb_aglp_v1_100e.yaml > logs/UAVCB_AGLP_V1_100e.log 2>&1 &
echo $! > pid/UAVCB_AGLP_V1_100e.pid
tail -f logs/UAVCB_AGLP_V1_100e.log
```

GPU 可在 YAML `train.device` 修改，也可用 `--device 3,4` 覆盖。自动 torchrun，支持单卡。默认 global batch=8、accumulate=4、有效 batch≈32，低于基础分支 microbatch 16 以降低新模块显存风险。100e、SGD、cosine scheduler、官方 YOLO26m.pt、无旧 checkpoint 初始化、无旧蒸馏/超分辨率、seed0。所有 ROI 参数采样路径初始 detach（没有旧 geometry_grad_scale 入口）。前30e 逐步降低 GT 辅助候选概率，候选损失独立监督；val/test 从不使用 GT 产生 ROI。训练以检测 AP50:95 选择 best.pt，以全体配对 top-1 AlignIoU 选择 best_align.pt。

## 断点续训

```bash
nohup python -u train_aglp.py --cfg configs/experiments/aglp/uavcb_aglp_v1_100e.yaml \
  --resume runs/aglp/yolo26m_UAVCB_AGLP_V1_100e_seed0/weights/last.pt \
  >> logs/UAVCB_AGLP_V1_100e.log 2>&1 &
echo $! > pid/UAVCB_AGLP_V1_100e.pid
```

恢复模型、optimizer、scheduler、AMP scaler 和 epoch；未保存每个 rank 的 RNG 状态，因此不承诺 bitwise identical 的随机增强轨迹。需保持模型和训练超参数一致。新训练不会覆盖已有 last.pt。

## 验证测试

```bash
python -u val_aglp.py \
  --cfg configs/experiments/aglp/uavcb_aglp_v1_100e.yaml \
  --weights runs/aglp/yolo26m_UAVCB_AGLP_V1_100e_seed0/weights/best.pt \
  --split test --device 2 --batch 4 --workers 4 --warmup 3 --plots
```

`val_aglp.py` 严格加载新 checkpoint，并检查模型/data 配置。LRDD 与 Anti-UAV 将配置名换成 `lrdd_aglp_v1_100e.yaml` 或 `antiuav_aglp_v1_100e.yaml`，对应 checkpoint 路径中的数据集名为 `LRDD`、`ANTIUAV`。建议先 UAV-CB 验证，再做 LRDD/Anti-UAV；后者要确认服务器数据路径。

## 参数及指标

- `model.acri.min_crop/max_crop=320/960`：RGB 原生裁剪范围可连续变化，不是网络固定输入大小。`context`、`uncertainty_margin`、`margin_px` 影响大小；监控 `roi_min_fraction`, `roi_max_fraction`，防止多数 ROI 退化为固定下限或上限。1920 是源图 Letterbox 尺寸，不保证每张原图均有1920原生有效像素。
- `model.local_input=640`：两模态最终统一采样分辨率，和实际感知范围不同。
- `model.alga.multipliers`: 位置—尺度搜索尺度假设；不再有 `coarse_radius`，在全部有效 TIR P3 位置搜索。`kernel_radius=3` 是 7×7 匹配模板半径，不是全局位移搜索半径；`local_radius=2` 是峰值软聚合半径。
- `rgb_top1_coverage`, `rgb_topk_coverage`: 所有 RGB GT 的覆盖率（目标框可见面积≥60%）。
- `tir_prior_coverage`: TIR 初始自适应搜索先验在任一候选中覆盖真实 TIR 目标的比例；最终 `tir_coverage` 与 `joint_coverage` 基于预测几何范围。后一类指标仅在可明确对应的一对一配对上统计。`joint_coverage` 要求同一个 ROI 的两种模态都覆盖目标。
- `align_iou_conditional`: 所有符合 RGB 覆盖要求的一对一候选的条件平均几何 IoU（候选级，不能直接和旧图像级均值比较）。`align_iou_top1_all`: 对全部有效图像的一对一配对统计，RGB 候选失败记0；建议作为对齐主指标。`align_iou_topk_best_all` 是使用 GT 评估的 oracle 上界诊断，不是推理选择指标。`coarse_iou_conditional` 对照残差精修贡献。
- `prior_center_err_px`, `scale_log_error`, `mean_rgb_roi_px`, `mean_tir_roi_w/h`, `tir_valid_ratio`, `eligible_rois`, `valid_pairs` 用于分别分析两个模块。多目标无明确 ID 时仅参与独立目标/检测监督，不参与跨模态关联及几何监督。
- `history.jsonl`: 每轮损失与完整 val 指标。`evaluation/test/best/summary.json`: AP/P/R、几何指标、Params/FLOPs/FPS；预览图按 RGB 整图 / TIR 整图（含搜索先验和最终几何窗口） / RGB语义检测框 / 局部RGB / 局部TIR 排列。
- FLOPs 按基础版本近似口径：Conv2d/Linear module hooks 的 2×MACs，不含 functional grouped correlation、attention 矩阵乘、grid_sample 和 NMS，不能理解为精确总 FLOPs。FPS 包含完整预测和 NMS，不包含数据读取、预处理和指标计算。

## 当前验证边界

已检查指定分支的基础接口；已通过 Python 编译、CPU ACRI/ALGA 真实张量前后向、有效/缺失配对监督、坐标往返、局部标注、推理不访问 GT 测试；另用模拟基础检测器测试整体模型接口、前后向、预测和诊断。当前环境没有服务器的实际 Ultralytics、真实 YOLO26m 权重、CUDA、真实数据，故未进行真实 detector/DDP/GPU 验证或训练。超参数为首版建议，不保证达到既有 AP/AlignIoU。模板仅采用目标中心周围的小型目标加权特征支持，不是全 ROI 大尺寸 FFT 卷积，这是为避免多尺度动态大核计算开销的实现选择。后续应测量实际吞吐和跨尺度匹配能力。

