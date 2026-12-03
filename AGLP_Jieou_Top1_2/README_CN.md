# AGLP Jieou Top-1 / Top-2 统一补丁
适用：已经安装 AGLP_Jieou_CompactTop2_V2 的 YOLO-tcy_v5 源码。不是全项目。保留现有 TIR 对应搜索、FFT-DMLS-GTGA、融合、骨干及接口解耦设置（不新增 TIR 尺寸解耦）。K=1 时跳过第二候选搜索/扩展/软重叠，单个 RGB 和单个 TIR ROI 进入局部双骨干；TIR 多假设仍保留。TIR square_context 只跳过不存在的第二窗口扩展，第一窗口逻辑不变。K=2 保留原路径。训练前30轮 sole ROI 覆盖低于95%时才按原衰减概率使用 GT 辅助，预测候选损失仍监督，推理不使用标签。关闭 ACRI 的消融分支也支持 K=1。Top-1 时双ROI统计为 null (N/A)，不是零交叠的实验测量值。

## 安装
在项目根目录运行（先停止占用该源码的训练）：
```
unzip -o AGLP_Jieou_Top1_2.zip
python AGLP_Jieou_Top1_2/install.py --root "$PWD" --check
python AGLP_Jieou_Top1_2/install.py --root "$PWD"
python -m aglp_jieou.test_top1
python -m aglp_jieou.test_compact_top2_v2
```
安装器按 SHA256 检查 V2 文件，自动备份与回滚，若本地有未识别改动则拒绝覆盖。旧 YAML、权重与 runs 不修改。

## 两组配置
configs/experiments/aglp_jieou/uavcb_aglp_jieou_wide_top1_100e.yaml：K=1，RGB context 4，min/max 320/960，margin 48，softness 48。
configs/experiments/aglp_jieou/uavcb_aglp_jieou_compact_top1_100e.yaml：K=1，RGB context 3，min/max 320/800，margin 32，softness 32。
其余训练配置、V2质量监督和 TIR 参数不变。原 V2 YAML 保持 K=2。Top-1 两组共享同一参数结构，不支持跨 K resume（应重新训练）。

## 先测试已有 V2 权重（验证集，不训练）
```
W=runs/aglp_jieou/yolo26m_UAVCB_AGLP_Jieou_CompactTop2_V2_100e_seed0/weights/best.pt
for MODE in wide compact; do
  python -u -m aglp_jieou.val --cfg configs/experiments/aglp_jieou/uavcb_aglp_jieou_${MODE}_top1_100e.yaml --weights "$W" --roi-transfer --split val --device 2 --batch 4 --workers 4 --warmup 3 --plots
done
```
--roi-transfer 显式允许 ROI 数量与 RGB 裁剪相关参数不同，其他模型及数据设置仍严格匹配；权重 strict=True，结果独立目录。不是重新训练后的性能。默认验证不允许配置不一致。

## 训练
```
MODE=wide
CFG=configs/experiments/aglp_jieou/uavcb_aglp_jieou_${MODE}_top1_100e.yaml
python -u -m aglp_jieou.train --cfg "$CFG" --device 2 --smoke
mkdir -p logs pid
nohup python -u -m aglp_jieou.train --cfg "$CFG" > logs/AGLP_Top1_${MODE}_100e.log 2>&1 &
echo $! > pid/AGLP_Top1_${MODE}_100e.pid
tail -f logs/AGLP_Top1_${MODE}_100e.log
```
默认 GPU 5,6；切换 MODE=compact 即可训练紧致版；不要两组同时使用同一GPU。正式训练不加 --resume，使用原有官方预训练初始化。

## 检查
mean_roi_count 必须为1；RGB/TIR ROI Pair IoU、关联相似度、ROI2独立贡献等为 null；比较 RGB Top1 Coverage、95%覆盖、Joint Coverage、AP、FPS 与实际 FLOPs。两套局部骨干保留，参数量原则上不变，局部计算次数减少一半，不等于整网 FLOPs 减半。TIR 可视化仍可能画搜索区域及实际区域两个框。仅CPU合成数据+模拟检测骨干测试，真实GPU训练与AP未验证。
