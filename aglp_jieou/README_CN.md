# AGLP Jieou：独立等价解耦版

基于 `backup-2026121-aglp_v2` 及已提供的 `AGLP_FFTD_DMLS_GTGA_NoCDGR`、`AGLP_NoCDGR_ExactDecouple`、`AGLP_Optimizer_YAML` 源码。默认保留四套骨干、Top-2、原始 ACRI、原始关联先验、FFT+DMLS+P2+GTGA、可靠性 Add；无 CDGR 参数，无 Mono Loss。只重组本模型代码，不修改原 `aglp/`。仍依赖项目公共 YOLO、数据集、评估及运行时（`models.rgbt_model`、`datasets.rsdt_dataset`、`engine.runtime`、`engine.evaluator`）、当前 Ultralytics/PyTorch 等环境；并非脱离 YOLO-tcy_v5 的独立仓库。

## 安装

将 `aglp_jieou.zip` 上传项目根目录，解压即可（若已存在同名文件夹，请先备份该文件夹）。

```bash
conda activate tcy
cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v5
unzip -o aglp_jieou.zip
python -m aglp_jieou.selftest
```

包中只有一个 YAML：`configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml`。它是完整 UAV-CB 模型配置，不提供独立消融 YAML。

## 配置

```yaml
model:
  # 保留其他配置
  ablation:
    use_acri: true
    use_alga: true
    fixed_roi_size: 640
  fusion: reliability  # reliability / add / concat
train:
  optimizer: SGD  # SGD / AdamW
  lr0: 0.005
  momentum: 0.937
  weight_decay: 0.0005
  adamw:
    lr0: 0.0005
    weight_decay: 0.01
    betas: [0.9, 0.999]
    eps: 1.0e-8
decoupling:
  enabled: true
```

- ACRI off：仅保留普通 RGB 中心/尺寸/目标性预测头和固定边长 Top-2 ROI，移除跨模态注意力、自适应尺寸、描述子及质量/不确定性预测。ALGA on 时，ALGA 持有独立的轻量 TIR 目标中心/尺寸头，提供单目标位置、尺度先验；其检测监督加入对齐损失（`loss.fixed_prior_detection` 默认 1.0，外层 alignment 权重及 warmup 不变）。不依赖 ACRI 的描述子。此替代先验不是等价于完整模型，必须重新训练验证。
- ALGA off：严格同归一化坐标裁剪，`q=o+z*u`；不使用任何预测 TIR 平移/尺度、语义几何先验、FFT、DMLS、GTGA、TIR 方形扩展或内部特征 warp。若 ACRI on，仍保留 ACRI 本身的双向语义交互与原语义监督。仅为旧评估接口填充形状兼容的 identity 占位字段，相关未定义的先验/几何质量指标报告 null。实际同坐标几何 IoU、覆盖率仍可计算。两模块均 off 时，未使用的 TIR 全局骨干不构建有效前向路径（不保留其参数）。
- reliability：原 `RGB + w * M * TIR`，保留原可靠性门控（仅 ALGA on）；ALGA off 时无几何质量，自动退化为 masked Add（打印提示，不构建门控）。
- add：`RGB + M * TIR`，不构建可靠性门控。
- concat：`Conv1x1([RGB, M * TIR])`，P3/P4/P5 各自独立的 1024→512 通道投影（真实 YOLO26m 三层均为 512 通道），初始化为 Add 的通道求和，不含 bias。新增 1,572,864 个投影参数，相对 reliability 还会移除原门控参数。
- 默认 SGD 参数/调度不变；AdamW 读取单独 `adamw` 参数块、bias/一维参数无衰减，使用同一 cosine 调度。更换优化器不能直接续训原 optimizer state。改变模块或融合需新训练并修改 `output.name`，避免覆盖已有实验。
- `decoupling.enabled` 默认 true。false 仅用于完整模型内部的旧路径对照；不用于模块关闭。参数名称保持原 `aglp_acri_alga_v2` 兼容键，不另造 checkpoint architecture。

## 同权重等价性：先验证，不用重训

保持完整默认 YAML，不改任何模型超参数，运行：

```bash
python -u -m aglp_jieou.verify_equivalence --split test --device 2 --batch 4 --workers 4 --warmup 3
```

默认权重为 `runs/aglp/yolo26m_UAVCB_AGLP_V2_FFTD_DMLS_GTGA_NoCDGR_100e_seed0/weights/best.pt`。内部 legacy 与 decoupled 路径使用同一模型、权重、原生评估器；比较预测、ROI、先验、FFT、几何和 AP/参数/FLOPs。也可用新的 val 入口直接加载旧权重。不同配置/权重请通过 `--cfg` / `--weights` 明确指定。

```bash
python -u -m aglp_jieou.val \
  --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml \
  --weights runs/aglp/yolo26m_UAVCB_AGLP_V2_FFTD_DMLS_GTGA_NoCDGR_100e_seed0/weights/best.pt \
  --split test --device 2 --batch 4 --workers 4 --warmup 3 --plots
```

此前实测 NoCDGR AP50:95=65.5767%、Params=53.676712M、Conv/Linear FLOPs=313.318606912G。默认配置数学等价，目标是保持这些结果；本地没有实际服务器 checkpoint 或 CUDA，尚未实测 AP。不同 GPU/AMP/算子可能有舍入差异。关闭模块或换融合/优化器不属于等价性保证范围。

## 训练/续训/测试

```bash
# 单卡 smoke（要求连续3个有限优化步骤）
python -u -m aglp_jieou.train --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml --device 2 --smoke
mkdir -p logs pid
nohup python -u -m aglp_jieou.train \
  --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml \
  > logs/UAVCB_AGLP_Jieou_100e.log 2>&1 &
echo $! > pid/UAVCB_AGLP_Jieou_100e.pid
tail -f logs/UAVCB_AGLP_Jieou_100e.log
```

默认 GPU `5,6` 继承 NoCDGR 配置；可用 `--device 2,3` 覆盖。默认输出 `runs/aglp_jieou/yolo26m_UAVCB_AGLP_Jieou_Full_100e_seed0`。

```bash
python -u -m aglp_jieou.train \
  --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml \
  --resume runs/aglp_jieou/yolo26m_UAVCB_AGLP_Jieou_Full_100e_seed0/weights/last.pt
python -u -m aglp_jieou.val \
  --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_100e.yaml \
  --weights runs/aglp_jieou/yolo26m_UAVCB_AGLP_Jieou_Full_100e_seed0/weights/best.pt \
  --split test --device 2 --batch 4 --workers 4 --warmup 3 --plots
python -u -m aglp_jieou.fusion_eval --split test --device 2 --batch 4 --workers 4 --warmup 3
```

`fusion_eval` 三组同权重干预只关闭特征贡献，ACRI/几何仍读取两个模态（如果启用），不等价于独立单模态训练。`FLOPs_G_conv_linear` 仅计卷积及 Linear，非完整 FFT/attention/warp 计算。验证输出写到 `evaluation/<split>/jieou_best/`，不覆盖之前的原版 `evaluation/<split>/best/`。

## 测试限制

`TEST_RESULTS.txt` 是实际本地 CPU 测试记录。使用真实 ACRI、ALGA、几何和融合代码，模拟 YOLO 特征提取/检测损失。没有真实 Ultralytics 环境和 CUDA/DDP；务必先运行 GPU smoke 与真实权重等价性测试。当前单目标配对约束保留，多目标和自适应 K 不在本版本范围内。
