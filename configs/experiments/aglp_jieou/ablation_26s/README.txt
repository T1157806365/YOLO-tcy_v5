YOLO26s UAV-CB 100e ablation
Install this folder in configs/experiments/aglp_jieou/ (project root).
01 Base: full-frame RGB1920 + TIR640, independent backbones and ordinary bilinear size match + Add. No ROI. Uses base_runner.py.
02 ACRI: ACRI on, ALGA off, Add.
03 ALGA: ACRI + ALGA on, Add.
04 Reliability Fusion: original full model, reuse existing checkpoint.
YAML traincc includes training and testing commands.
Base batch=4, accumulate=8 (global effective batch 32); other groups batch=16, accumulate=2. These are global batches, not per-GPU. Base may still require lowering batch to 2 and increasing accumulate to 16.
Base uses existing original runner functions for training, paired dataset, evaluation metrics and Conv/Linear FLOPs. ROI metrics N/A. Check with:
python configs/experiments/aglp_jieou/ablation_26s/base_runner.py check --cfg configs/experiments/aglp_jieou/ablation_26s/01_Base.yaml --device 0
No source modifications. Configs derived from original uploaded YAML and user's current 26s parameters. Static verification only; actual GPU/DDP and latest server modifications not verified.
