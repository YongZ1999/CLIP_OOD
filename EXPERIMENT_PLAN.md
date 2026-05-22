# EXPERIMENT PLAN: AAAI Submission

> **目标**：在 X-TAIL 基准上验证我们提出的 LoRA-NSP + FD/CD 蒸馏 + LR-RGDA Ensemble 方法的有效性，对标 LADA 论文 (ICML 2025)。

---

## 1. 方法命名与对比体系

### 1.1 我们的方法

| 缩写 | 全称 | 说明 |
|------|------|------|
| **ZS** | Zero-shot CLIP | 冻结 CLIP，不做任何训练 |
| **RGDA** | LR-RGDA Only | 训练后用 LR-RGDA 分类器，不集成 ZS |
| **Ours** | LoRA-NSP + FD/CD + Ensemble | 完整方法：增量 LoRA-NSP 训练 + FD/CD 蒸馏 + (ZS + RGDA) 集成 |

### 1.2 对标方法（从 LADA 论文引用）

| 方法 | 来源 | 说明 |
|------|------|------|
| Zero-shot CLIP | Radford et al., 2021 | 上限参考（无遗忘） |
| LwF | Li & Hoiem, 2017 | 经典持续学习基线 |
| WiSE-FT | Wortsman et al., 2022 | 权重插值 |
| ZSCL | Zheng et al., 2023 | 蒸馏防遗忘 |
| MoE-Adapters | Yu et al., 2024 | 多专家适配器 |
| RAIL (Primal + Dual) | Xu et al., 2024 | X-TAIL 基线 |
| **LADA** | Luo et al., 2025 | 主要对标方法 |

### 1.3 与 LADA 的根本差异（论文卖点）

| 维度 | LADA | Ours |
|------|------|------|
| 适配位置 | 图像编码器 **之后**（post-hoc） | 图像编码器 **内部**（LoRA in Transformer） |
| 抗遗忘机制 | 冻结旧 W + k-means 原型蒸馏 | NSP 梯度投影 + FD/CD 蒸馏 |
| 分类器 | Label-Specific Nearest-Neighbor + Text | LR-RGDA 统计分类器 + ZS Ensemble |
| 需要参考数据 | **否** | **是（Flickr8k）** |
| 文本编码器 | 微调 (AdaptFormer) | 冻结 |
| 图像编码器 | 冻结 | LoRA 微调 |
| 增量扩展 | 追加记忆向量 W（横向） | 统计字典累加 + LoRA merge-reset |

> **核心主张**：LADA 只做特征空间的后处理变换，不改变图像编码器的内部表示；我们通过 LoRA 从内部适配 ViT，配合 NSP 零空间约束，在**不增加推理参数**的前提下获得更好的特征判别力。同时 LR-RGDA 比 LADA 的 nearest-neighbor 分类器有更强的统计建模能力。

---

## 2. 基准线测试 (Baselines)

### 2.1 Zero-shot CLIP

**目的**：测量 CLIP 原始性能，作为所有方法的上界参考（无遗忘的理想情况）。

**配置**：
- 模型：`openai/clip-vit-base-patch16`，完全冻结
- 10 个数据集，字母序 (Aircraft → SUN397)
- 在 1100 类的并集上构建 ZS 分类器
- 16-shot 和 full-shot 都要报告

**运行**：
```bash
python main_joint.py \
  --id_datasets aircraft caltech101 dtd eurosat flowers food101 mnist oxford_pets stanford_cars sun397 \
  --ood_datasets dtd eurosat mnist sun397 \
  --tune_student false \
  --num_shots 16
```

### 2.2 Joint Fine-tuning (联合训练上界)

**目的**：测量将所有数据联合训练的"天花板"性能（无遗忘情况）。

**配置**：
- 所有 10 个数据集合并训练，iterations=800
- LoRA-NSP (rank=4)，但关掉 NSP（因为是联合训练）
- FD/CD 蒸馏开启

**运行**：
```bash
python main_joint.py \
  --id_datasets aircraft caltech101 dtd eurosat flowers food101 mnist oxford_pets stanford_cars sun397 \
  --ood_datasets dtd eurosat mnist sun397 \
  --num_shots 16 --batch_size 32 --iterations 800 \
  --lora_type lora_nsp --alpha 0.5
```

### 2.3 Incremental Fine-tuning (增量训练 — 我们的主方法)

**目的**：完整的增量学习流程。

**配置**：
- 10 个任务逐个学习，每任务 iterations=800
- LoRA-NSP (rank=4, eps=0.05, weight=0.02)
- FD_weight=1.0, CD_weight=1.0
- Ensemble alpha=0.5
- LR-RGDA rank=32, alpha1=0.6, alpha2=1.0, alpha3=0.5

**运行**：
```bash
python main_incremental.py \
  --dataset_sequence aircraft caltech101 dtd eurosat flowers food101 mnist oxford_pets stanford_cars sun397 \
  --num_shots 16 --batch_size 32 --iterations 800 \
  --lora_type lora_nsp --alpha 0.5 \
  --fd_weight 1.0 --cd_weight 1.0
```

### 2.4 基线结果汇总表格式

所有基线需输出以下格式（每任务一行，最后 Average 列）：

```
Table X: 16-shot X-TAIL Results
Method          | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | Average
----------------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|--------
Zero-shot CLIP  |   37.4   |   64.1     | ... |         |         |         |       |           |      |        | 57.7
Joint (upper)   |   ...    |   ...      | ... |         |         |         |       |           |      |        | ...
LADA (paper)    |   ...    |   ...      | ... |         |         |         |       |           |      |        | 61.5 (T) / 72.7 (A) / 83.1 (L)
Ours (incr.)    |   ...    |   ...      | ... |         |         |         |       |           |      |        | ...
```

> 注：LADA 论文的数字可直接从 Table 1 (16-shot) 和 Table 2 (full-shot) 引用，我们的方法报告 Transfer / Average / Last 三个指标（见 `continual_metrics.py`）。

---

## 3. 消融实验 (Ablation Study)

### 3.1 消融维度

我们对完整方法的三个核心组件（NSP、FD、CD）进行消融。其中 NSP 默认使用**硬投影**，参数为 `nsp_eps=0.05`、`nsp_weight=0.02`。

| 组件 | 作用 | 关闭方式 |
|------|------|----------|
| **NSP** (Null-Space Projection) | 防止灾难性遗忘 | `--lora_type lora_vanilla`（使用无投影的普通 LoRA） |
| **FD** (Feature Distillation) | 保持图像特征不漂移 | `--fd_weight 0.0` |
| **CD** (Cross-modal Distillation) | 保持图文对齐能力 | `--cd_weight 0.0` |

### 3.2 消融实验矩阵（8 组实验）

所有实验固定使用硬 NSP（nsp_eps=0.05, nsp_weight=0.02），仅在 NSP/FD/CD 三个维度上做消融。注：经前期实验验证，软投影 SGP 效果不如硬 NSP，不列入消融矩阵。

```
Exp ID | NSP | FD | CD | 命令行关键参数                          | 预期效果
-------|-----|----|----|-----------------------------------------|------------------
A1     | ✓   | ✓  | ✓  | 默认参数 (完整方法)                       | 最佳综合性能
A2     | ✓   | ✓  | ✗  | --cd_weight 0.0                         | 测 CD 的贡献
A3     | ✓   | ✗  | ✓  | --fd_weight 0.0                         | 测 FD 的贡献
A4     | ✓   | ✗  | ✗  | --fd_weight 0.0 --cd_weight 0.0         | 纯 NSP 无蒸馏
A5     | ✗   | ✓  | ✓  | --lora_type lora_vanilla                | 纯蒸馏无投影
A6     | ✗   | ✓  | ✗  | --lora_type lora_vanilla --cd_weight 0.0| 仅 FD
A7     | ✗   | ✗  | ✓  | --lora_type lora_vanilla --fd_weight 0.0| 仅 CD
A8     | ✗   | ✗  | ✗  | --lora_type lora_vanilla --fd 0 --cd 0  | 纯 CE loss (下界)
```

> **预期发现**：NSP 对 Last 指标贡献最大（防遗忘）；FD 对 Transfer 指标贡献最大（保持预训练知识）；CD 对整体稳定性有帮助但贡献较小。

### 3.3 消融实验一键运行脚本

建议创建 `scripts/run_ablation.sh`：

```bash
#!/bin/bash
# 用法: bash scripts/run_ablation.sh

DATASETS="aircraft caltech101 dtd eurosat flowers food101 mnist oxford_pets stanford_cars sun397"
BASE_ARGS="--num_shots 16 --batch_size 32 --iterations 800 --seed 42"

# A1: Full method
python main_incremental.py --dataset_sequence $DATASETS \
  --lora_type lora_nsp --fd_weight 1.0 --cd_weight 1.0 $BASE_ARGS

# A4: NSP only (no distillation)
python main_incremental.py --dataset_sequence $DATASETS \
  --lora_type lora_nsp --fd_weight 0.0 --cd_weight 0.0 $BASE_ARGS

# A5: Distillation only (vanilla LoRA, no NSP)
python main_incremental.py --dataset_sequence $DATASETS \
  --lora_type lora_vanilla --fd_weight 1.0 --cd_weight 1.0 $BASE_ARGS

# A8: CE only (下界)
python main_incremental.py --dataset_sequence $DATASETS \
  --lora_type lora_vanilla --fd_weight 0.0 --cd_weight 0.0 $BASE_ARGS

# ... 其他 A2/A3/A6/A7 类似
```

### 3.4 额外消融维度（可选，取决于时间）

| 实验 | 说明 | 优先级 |
|------|------|--------|
| DoRA vs Vanilla LoRA | `lora_class=SGPBaseDoRA` vs `lora_class=SGPBaseLoRA` | 低 |
| LoRA Rank 消融 | rank ∈ {2, 4, 8, 16} | 高 |
| NSP eps 消融 | eps ∈ {0.01, 0.05, 0.10, 0.20} | 中 |
| Reference Dataset 消融 | Flickr8k vs 无参考数据 vs 其他 | 低 |
| Task Order 鲁棒性 | 随机序 (Order-II from LADA Appendix C) | 高 |

---

## 4. 超参数搜索 (Performance Tuning)

### 4.1 Alpha (集成权重) 敏感性

**搜索空间**：α ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}（21 点）

**执行方式**：在增量学习最终模型上运行 `--alpha_sensitivity`（代码中已实现）

```bash
python main_incremental.py \
  --dataset_sequence $DATASETS \
  --alpha_sensitivity --lora_type lora_nsp --fd_weight 1.0 --cd_weight 1.0
```

**输出**：绘制 α-Accuracy 曲线，分别报告 ID 和 OOD 的最优 α。

**论文用途**：
- 证明 Ensemble 对 α 不敏感（如果曲线平坦）
- 报告 ID 最优 α 和 OOD 最优 α 可能不同（在论文中讨论）

### 4.2 蒸馏权重搜索

**搜索空间**：
- `fd_weight` ∈ {0.0, 0.5, 1.0, 2.0, 5.0}
- `cd_weight` ∈ {0.0, 0.5, 1.0, 2.0, 5.0}

**策略**：先固定 cd_weight=1.0 搜 fd_weight，然后固定最优 fd_weight 搜 cd_weight。

```bash
# Phase 1: 搜索 fd_weight
for fd in 0.0 0.5 1.0 2.0 5.0; do
  python main_incremental.py \
    --dataset_sequence $DATASETS \
    --fd_weight $fd --cd_weight 1.0 --lora_type lora_nsp $BASE_ARGS
done

# Phase 2: 搜索 cd_weight (固定最优 fd)
BEST_FD=1.0  # 从 Phase 1 确定
for cd in 0.0 0.5 1.0 2.0 5.0; do
  python main_incremental.py \
    --dataset_sequence $DATASETS \
    --fd_weight $BEST_FD --cd_weight $cd --lora_type lora_nsp $BASE_ARGS
done
```

### 4.3 NSP 超参数搜索

**搜索空间**：
- `nsp_eps` ∈ {0.01, 0.05, 0.10, 0.20} — 控制保留的主成分比例（越小保留越多，约束越强）
- `nsp_weight` ∈ {0.0, 0.02, 0.05, 0.10} — 控制硬投影与恒等映射的插值

```bash
# Phase 1: 固定 nsp_weight=0.02, 搜 nsp_eps
for eps in 0.01 0.05 0.10 0.20; do
  python main_incremental.py \
    --dataset_sequence $DATASETS \
    --nsp_eps $eps --nsp_weight 0.02 --lora_type lora_nsp $BASE_ARGS
done

# Phase 2: 固定最优 nsp_eps, 搜 nsp_weight
BEST_EPS=0.05
for w in 0.0 0.02 0.05 0.10; do
  python main_incremental.py \
    --dataset_sequence $DATASETS \
    --nsp_eps $BEST_EPS --nsp_weight $w --lora_type lora_nsp $BASE_ARGS
done
```

### 4.4 超参数搜索优先级

| 优先级 | 搜索项 | 预计耗时 | 论文必需 |
|--------|--------|----------|----------|
| **P0** | Alpha sensitivity | ~10min | 是 |
| **P0** | fd_weight / cd_weight | ~3h | 是 |
| **P1** | nsp_eps / nsp_weight | ~2h | 是 |
| **P2** | LoRA rank | ~2h | 建议 |
| **P3** | Task order 鲁棒性 | ~3h | 建议 |

---

## 5. 与 LADA 论文的公平对比

### 5.1 对齐项

| 项目 | LADA 设置 | 我们的对齐策略 |
|------|-----------|---------------|
| 模型基座 | ViT-B/16 | 相同 |
| 数据集 | X-TAIL 10 任务 | 相同 |
| 任务顺序 | 字母序 (Order-I) + 随机序 (Order-II) | 两种都跑 |
| 16-shot 采样 | 每类随机采 16 张 | 相同（用相同 seed=42） |
| Full-shot | 全量数据 | 相同 |
| 评估指标 | Transfer / Average / Last | `continual_metrics.py` 已实现完全相同公式 |
| Batch size | LADA 用 64 | 我们默认 32（可调整，需在论文中说明差异） |
| 优化器 | AdamW, lr=0.001 | AdamW, lr=1e-4（需在论文中注明） |
| GPU | RTX 4090 | 需注明我们的 GPU |

### 5.2 差异项（需要在论文中声明）

| 差异 | LADA | Ours | 对公平性的影响 |
|------|------|------|---------------|
| 参考数据 | 不需要 | Flickr8k | 我们有额外的外部数据，需做无参考数据的消融（A4）来证明 NSP 本身是有效的 |
| 文本编码器 | 微调 (AdaptFormer) | 冻结 | 我们的文本编码器保持原始 CLIP 能力，这是一个优势点 |
| 可训练参数量 | LADA W 向量 + AdaptFormer | LoRA A/B 矩阵 | 需在论文中对比参数量 |
| 图像编码器 | 完全冻结 | LoRA 微调 | 核心差异，论文的 main claim |
| 训练 iterations | 取决于实现 | 800/任务 | 需注明，确保公平 |

### 5.3 直接对比表格格式

```
Table: 16-shot X-TAIL Comparison (Alphabetical Order)

Method              | Transfer | Average | Last
--------------------|----------|---------|------
Zero-shot CLIP      |  57.7    |  57.7   |  57.7
LwF                 |  47.7    |  53.2   |  62.8
WiSE-FT             |  52.3    |  54.2   |  58.0
ZSCL                |  59.0    |  60.0   |  63.4
MoE-Adapters        |  56.0    |  63.0   |  70.5
Primal-RAIL         |  N/A     |  71.1   |  81.4
Dual-RAIL           |  N/A     |  71.3   |  82.3
LADA                |  61.5    |  72.7   |  83.1
-----------------------------------------------
Ours (A1: full)     |  TBD     |  TBD    |  TBD
Ours (A4: NSP only) |  TBD     |  TBD    |  TBD  ← 无参考数据，更公平对标 LADA
Ours (Joint upper)  |  TBD     |  TBD    |  TBD
```

> 注：LADA 的数字直接从论文 Table 1 引用。Primal-RAIL 的 Transfer 报告的是原始 CLIP 的 ZS 准确率（不反映模型遗忘），所以不具可比性。

### 5.4 LADA 论文逐任务参考数据

以下数据从 LADA 论文 Table 1 (16-shot) 和 Table 2 (full-shot) 提取，任务顺序为字母序：
**Aircraft → Caltech101 → DTD → EuroSAT → Flowers → Food101 → MNIST → OxfordPet → Cars → SUN397**

#### 5.4.1 LADA 16-shot (Order-I, 字母序) — Table 1

**Transfer（每个任务在见到它之前的平均准确率，度量前向遗忘）**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | — | 66.6 | 26.9 | 19.5 | 51.0 | 78.4 | 26.6 | 68.9 | 35.5 | 56.1 | 47.7 |
| WiSE-FT | — | 70.1 | 31.9 | 25.3 | 56.3 | 79.8 | 29.9 | 74.9 | 45.6 | 56.8 | 52.3 |
| ZSCL | — | 73.3 | 32.6 | 36.8 | 62.1 | 83.8 | 42.1 | 83.6 | 56.5 | 60.2 | 59.0 |
| MoE-Adapters | — | 71.0 | 34.9 | 19.2 | 63.0 | 86.6 | 20.0 | 87.2 | 63.7 | 58.6 | 56.0 |
| **LADA** | — | **75.0** | **36.1** | **35.9** | **66.3** | **83.7** | **42.1** | **88.0** | **65.3** | **61.4** | **61.5** |

**Average（所有时间步的平均准确率，综合度量）**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | 24.7 | 79.7 | 38.3 | 36.9 | 63.9 | 81.0 | 36.5 | 71.9 | 42.7 | 56.7 | 53.2 |
| WiSE-FT | 27.1 | 76.5 | 40.9 | 31.3 | 68.7 | 81.6 | 31.4 | 74.7 | 51.7 | 58.4 | 54.2 |
| ZSCL | 36.0 | 75.0 | 40.7 | 40.5 | 71.0 | 85.3 | 46.3 | 83.3 | 60.7 | 61.5 | 60.0 |
| MoE-Adapters | 43.6 | 77.9 | 52.1 | 34.7 | 75.9 | 86.3 | 45.2 | 87.4 | 66.6 | 60.2 | 63.0 |
| Primal-RAIL | 44.6 | 89.5 | 56.1 | 69.0 | 83.8 | 85.0 | 63.2 | 88.9 | 68.6 | 62.2 | 71.1 |
| Dual-RAIL | 45.4 | 89.4 | 56.4 | 69.6 | 84.0 | 85.0 | 63.5 | 88.8 | 68.8 | 62.3 | 71.3 |
| **LADA** | **49.1** | **91.0** | **61.3** | **71.6** | **84.4** | **85.0** | **62.8** | **89.7** | **69.2** | **62.9** | **72.7** |

**Last（最终步准确率，度量后向遗忘）**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | 20.9 | 83.1 | 47.5 | 38.2 | 75.5 | 84.7 | 50.1 | 78.0 | 75.8 | 74.6 | 62.8 |
| WiSE-FT | 21.8 | 76.8 | 42.9 | 20.8 | 77.5 | 84.9 | 30.7 | 76.6 | 75.8 | 72.5 | 58.0 |
| ZSCL | 33.1 | 75.3 | 43.5 | 35.2 | 74.6 | 87.4 | 50.4 | 84.2 | 77.3 | 73.4 | 63.4 |
| MoE-Adapters | 43.2 | 78.7 | 57.6 | 32.8 | 79.4 | 86.0 | 86.7 | 87.8 | 78.2 | 74.2 | 70.5 |
| Primal-RAIL | 44.2 | 94.6 | 66.8 | 85.9 | 96.3 | 86.8 | 91.6 | 91.5 | 80.6 | 75.4 | 81.4 |
| Dual-RAIL | 45.5 | 94.6 | 68.6 | 87.7 | 97.2 | 86.9 | 92.8 | 91.4 | 81.9 | 75.9 | 82.3 |
| **LADA** | **49.6** | **93.7** | **69.3** | **86.9** | **96.7** | **86.9** | **93.8** | **93.7** | **84.6** | **76.0** | **83.1** |

#### 5.4.2 LADA Full-shot (Order-I, 字母序) — Table 2

**Transfer**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | — | 62.4 | 27.8 | 10.7 | 52.0 | 76.0 | 25.4 | 68.3 | 30.4 | 54.5 | 45.3 |
| WiSE-FT | — | 59.9 | 25.4 | 10.2 | 43.9 | 67.9 | 29.4 | 57.4 | 24.1 | 50.3 | 40.9 |
| ZSCL | — | 71.3 | 33.8 | 33.0 | 66.2 | 85.2 | 40.2 | 81.9 | 57.3 | 62.5 | 59.0 |
| MoE-Adapters | — | 69.5 | 30.8 | 19.0 | 60.3 | 85.6 | 43.7 | 85.6 | 55.5 | 57.3 | 56.4 |
| **LADA** | — | **75.2** | **36.1** | **36.7** | **65.6** | **83.9** | **45.2** | **88.0** | **65.3** | **61.1** | **61.9** |

**Average**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | 25.8 | 81.2 | 48.1 | 33.1 | 57.0 | 75.1 | 54.9 | 74.5 | 35.5 | 57.1 | 54.2 |
| WiSE-FT | 14.9 | 79.8 | 45.3 | 17.1 | 55.7 | 70.1 | 52.0 | 68.0 | 35.6 | 53.3 | 49.2 |
| ZSCL | 39.7 | 80.8 | 52.9 | 40.8 | 79.3 | 88.0 | 51.4 | 85.5 | 62.9 | 64.1 | 64.5 |
| MoE-Adapters | 52.4 | 79.4 | 57.7 | 42.7 | 81.1 | 86.6 | 64.8 | 86.7 | 61.3 | 59.0 | 67.2 |
| Primal-RAIL | 48.8 | 89.6 | 59.0 | 74.4 | 84.0 | 86.1 | 65.6 | 89.5 | 68.9 | 62.3 | 72.8 |
| **LADA** | **53.9** | **93.6** | **66.6** | **78.0** | **85.3** | **86.7** | **65.2** | **89.9** | **69.7** | **62.7** | **75.2** |

**Last**

| Method | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|--------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| LwF | 9.6 | 77.1 | 55.3 | 38.7 | 60.5 | 83.1 | 99.5 | 85.9 | 49.6 | 80.0 | 63.9 |
| WiSE-FT | 18.1 | 84.9 | 53.4 | 27.0 | 69.6 | 88.0 | 88.4 | 91.5 | 76.7 | 80.2 | 67.8 |
| ZSCL | 33.8 | 80.4 | 60.2 | 31.1 | 85.8 | 91.3 | 80.4 | 93.7 | 84.9 | 79.0 | 72.1 |
| MoE-Adapters | 51.9 | 79.0 | 64.2 | 51.5 | 95.1 | 87.6 | 96.4 | 89.1 | 84.4 | 74.0 | 77.3 |
| Primal-RAIL | 45.8 | 94.1 | 70.7 | 94.2 | 96.5 | 89.0 | 98.1 | 93.5 | 82.0 | 76.5 | 84.0 |
| **LADA** | **55.5** | **96.2** | **75.8** | **95.8** | **98.4** | **89.6** | **98.8** | **94.5** | **87.3** | **77.2** | **86.9** |

#### 5.4.3 Zero-shot CLIP Baseline

| Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 | **Avg** |
|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|---------|
| 37.4 | 64.1 | 83.4 | 43.9 | 87.8 | 65.5 | 60.8 | 57.7 | 36.4 | 74.3 | **57.7** |

#### 5.4.4 LADA 16-shot Per-Step Accuracy Matrix (Order-I) — Table 7

下表展示 LADA 在增量学习每一步后对每个数据集的准确率（%），行为训练步，列为测试数据集。

| Step (Task) | Aircraft | Caltech101 | DTD | EuroSAT | Flowers | Food101 | MNIST | OxfordPet | Cars | SUN397 |
|-------------|----------|------------|-----|---------|---------|---------|-------|-----------|------|--------|
| 1 (Aircraft) | 49.1 | 91.7 | 36.4 | 37.4 | 64.1 | 83.4 | 43.9 | 87.8 | 65.5 | 61.1 |
| 2 (Caltech101) | 49.1 | 92.5 | 35.7 | 37.1 | 67.2 | 83.9 | 44.0 | 88.0 | 65.3 | 61.4 |
| 3 (DTD) | 49.1 | 92.5 | 66.7 | 33.1 | 67.0 | 83.7 | 44.5 | 88.0 | 65.3 | 61.2 |
| 4 (EuroSAT) | 49.1 | 92.5 | 66.7 | 86.9 | 67.0 | 83.7 | 40.1 | 88.0 | 65.3 | 61.4 |
| 5 (Flowers) | 49.1 | 92.7 | 66.8 | 86.9 | 96.3 | 83.7 | 40.1 | 88.0 | 65.3 | 61.5 |
| 6 (Food101) | 49.1 | 92.7 | 67.8 | 86.9 | 96.4 | 86.1 | 40.1 | 88.0 | 65.3 | 61.5 |
| 7 (MNIST) | 49.1 | 92.9 | 67.8 | 86.9 | 96.4 | 86.2 | 93.8 | 88.0 | 65.3 | 61.5 |
| 8 (OxfordPet) | 49.1 | 93.0 | 67.9 | 86.9 | 96.4 | 86.2 | 93.8 | 93.5 | 65.3 | 61.5 |
| 9 (Cars) | 49.1 | 93.2 | 67.9 | 86.9 | 96.4 | 86.2 | 93.8 | 93.5 | 84.6 | 61.6 |
| 10 (SUN397) | 49.6 | 93.7 | 69.3 | 86.9 | 96.7 | 86.9 | 93.8 | 93.7 | 84.6 | 76.0 |

> 对角线 = Transfer 用到的值；最后一行 = Last 值；每行均值 = 对应步的 Average 贡献。

#### 5.4.5 使用说明

运行实验后，将我们的结果与上述 LADA 数据逐格对比：

- **我们的 Transfer** 应逼近或超越 LADA 的 Transfer（尤其是 NSP-only 设置下，公平对标）
- **我们的 Last** 若低于 LADA，说明 NSP 约束可能过强牺牲了可塑性，需调 `nsp_weight`
- **我们的 Average** 若全面超过 LADA，即可声称 SOTA
- **Per-step 矩阵**与 LADA Table 7 逐格对比，观察哪些任务发生了灾难性遗忘

---

## 6. 代码改进建议

### 6.1 参数管理规范化 (P1)

**问题**：多个文件各自用 argparse 定义参数，参数名和默认值不统一。
- `main_joint.py` 和 `main_incremental.py` 大量重复的 argparse 定义
- `src/models/trainer.py` 和 `src/trainers/lora_nsp_trainer.py` 功能重叠

**建议**：
- 创建 `src/utils/arg_parser.py`，用 `add_shared_args()` 统一管理所有 CLI 参数
- 或者在 `configs/` 目录下为每个实验变体创建 YAML 配置文件，利用已有的 `ConfigManager`

### 6.2 实验编排脚本 (P0)

**问题**：目前手动逐个运行实验，容易出错且难以复现。

**建议**：创建 `scripts/run_all_experiments.sh`：

```bash
#!/bin/bash
# 一键运行所有论文实验
# 用法: bash scripts/run_all_experiments.sh [16shot|fullshot]

MODE=${1:-16shot}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_DIR="experiments/aaai_${MODE}_${TIMESTAMP}"

mkdir -p $RESULT_DIR

# 1. Zero-shot baseline
echo "=== [1/8] Zero-shot ==="
python main_joint.py --tune_student false --num_shots 16 \
  > $RESULT_DIR/00_zeroshot.log 2>&1

# 2. Joint training (upper bound)
echo "=== [2/8] Joint Training ==="
python main_joint.py --num_shots 16 --iterations 800 \
  > $RESULT_DIR/01_joint.log 2>&1

# 3-8. Ablation experiments
for exp in "full:lora_nsp:1.0:1.0" \
           "nsp_only:lora_nsp:0.0:0.0" \
           "distill_only:lora_vanilla:1.0:1.0" \
           "ce_only:lora_vanilla:0.0:0.0" \
           "nsp_fd:lora_nsp:1.0:0.0" \
           "nsp_cd:lora_nsp:0.0:1.0"; do
  IFS=':' read -r NAME LORA FD CD <<< "$exp"
  echo "=== [$NAME] ==="
  python main_incremental.py \
    --dataset_sequence $DATASETS \
    --lora_type $LORA --fd_weight $FD --cd_weight $CD \
    --num_shots 16 --iterations 800 --seed 42 \
    > $RESULT_DIR/ablation_${NAME}.log 2>&1
done

echo "All experiments done. Results in $RESULT_DIR"
```

### 6.3 评估协议统一 (P1)

**问题**：
- `main_incremental.py` 中每个 step 只评估已见任务（不对标 LADA 的 Transfer 定义）
- LADA 的 Transfer 定义是：训练完任务 j 后，在**所有** K 个任务上评估（包括未见任务）

**建议**：修改增量评估逻辑，使每个 step 后对所有 10 个任务评估（包括零样本预测未见任务），这样才能正确计算 Transfer 指标。当前 `main_incremental.py:235` 的循环只评估 `j <= i` 的任务。

**具体修改**：在 [main_incremental.py:235](main_incremental.py#L235) 处，将 `for j in range(i + 1)` 改为 `for j in range(len(args.dataset_sequence))`，并对未见任务使用零样本分类器预测。

### 6.4 结果解析与制表工具 (P1)

**问题**：实验产生的 JSON 结果文件需要手动汇总到 LaTeX 表格。

**建议**：已有的 `src/experiments/generate_paper_tables.py` 需要更新，使其能够：
1. 批量读取多个实验的 JSON 结果
2. 自动生成 LaTeX 格式的对比表格
3. 汇总消融实验结果

### 6.5 路径硬编码清理 (P2)

**问题**：数据路径在多处硬编码：
- `main_joint.py:56`: `/data1/open_datasets/X-TAIL`
- `main_incremental.py:50`: `/data1/open_datasets/X-TAIL`
- `src/experiments/run_continual_learning.py:43`: `/home/raoxuan/projects/data/X-TAIL/`
- `src/utils/reference_loader.py:33`: `/data1/open_datasets/flickr8k/`

**建议**：统一使用环境变量 `XTAIL_ROOT` 和 `FLICKR_ROOT`，在代码中 `os.environ.get('XTAIL_ROOT', '/data1/open_datasets/X-TAIL')`。

---

## 7. 实验时间估算

基于单卡 NVIDIA GPU（如 RTX 4090 或 A100）：

| 实验 | 单次耗时 | 重复次数 | 总耗时 |
|------|----------|----------|--------|
| Zero-shot baseline | ~5min | 1 | 5min |
| Joint training | ~15min | 1 | 15min |
| Incremental (1 run) | ~2h | — | — |
| 消融 8 组 | ~2h×8 | 1 | 16h |
| Alpha sensitivity | ~10min (增量) | 1 | 10min |
| 蒸馏权重搜索 | ~2h×10 | 1 | 20h |
| NSP 超参搜索 | ~2h×8 | 1 | 16h |
| Task order 鲁棒性 | ~2h×2 | 1 | 4h |
| Full-shot 实验 | ~3h×8 | 1 | 24h |
| Multi-seed (3 seeds) | 上述×3 | 3 | 3× |

**建议策略**：
- **Phase 1 (Week 1)**：16-shot 基线 + 消融 + alpha 搜索（~40h）
- **Phase 2 (Week 2)**：超参搜索 + full-shot 验证 + task order 鲁棒性（~60h）
- **Phase 3 (Week 3)**：多 seed 验证 + 论文写作

---

## 8. 论文图表清单

### Figure 1: 方法框架图（示意）
展示 LoRA-NSP + FD/CD + LR-RGDA Ensemble 的完整 pipeline。

### Figure 2: 准确率变化曲线（对标 LADA Figure 2）
10 个子图，每个任务在持续学习过程中的准确率变化。

### Figure 3: Alpha 敏感性曲线
ID 和 OOD 的 α-Accuracy 曲线。

### Figure 4: 消融实验柱状图
8 组消融实验的 Transfer / Average / Last 对比。

### Table 1: 16-shot 主结果表（对标 LADA Table 1）
### Table 2: Full-shot 主结果表（对标 LADA Table 2）
### Table 3: 消融实验结果
### Table 4: 超参数敏感性（蒸馏权重 / NSP eps）
### Table 5: LoRA Rank 消融
### Table 6: Task Order 鲁棒性（Order-II, Appendix）

---

## 9. 时间线与里程碑

| 日期 | 里程碑 |
|------|--------|
| Day 1-2 | 创建实验编排脚本 + 评估协议统一（6.3）|
| Day 3-5 | 运行全部 16-shot 实验（基线+消融+alpha 搜索） |
| Day 6-8 | 运行蒸馏权重和 NSP 超参搜索 |
| Day 9-10 | 运行 full-shot 实验 |
| Day 11-12 | 运行 task order 鲁棒性 + multi-seed 验证 |
| Day 13-15 | 整理所有结果，生成论文图表 |
| Day 16-20 | 论文写作 |
| Day 21+ | 内部审阅 + 修改 + 提交 |
