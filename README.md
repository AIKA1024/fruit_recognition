# 果识 FruitVision —— 基于 PyTorch 迁移学习的六类水果图像识别

本项目是《深度学习案例》课程项目，围绕 **Fruits-360 公开真实数据集的六类子集**，完成「数据整理 → PyTorch 训练 → TensorBoard 记录 → 最佳模型保存 → FastAPI 实时推理 → 网页展示」的完整闭环。

- 任务类型：单张图片、整图分类（图像分类）
- 识别类别（6 类）：青苹果、柠檬、橘子、橙子、梨、草莓
- 最终模型：ResNet18（ImageNet 预训练，全量微调），参数量 11.18 M
- 测试集结果：Accuracy 100.00%（360 / 360）、Macro-F1 100.00%、Top-3 Accuracy 100.00%
- CPU 单图前向耗时：约 6.5 ms（Intel 16 核 CPU，batch=1，不含预处理与网络传输）

> 详细的数据证明、模型说明、TensorBoard 日志说明、训练曲线分析与运行说明见 `report/项目设计报告.docx`。

---

## 1. 项目简介

用户可在网页上传水果照片（或调用摄像头现场拍摄），后端 FastAPI 加载 `models/best_model.pth` 实时推理，返回预测类别、置信度、Top-3 概率和推理耗时。所有结果均由本地 PyTorch 模型计算，页面不保存任何预测答案。

功能清单：

- 上传图片（点击 / 拖拽）与摄像头拍摄
- 前端校验文件类型（JPG / PNG / WEBP）与大小（≤ 10 MB），后端二次校验扩展名、真实格式、空文件、损坏文件、分辨率
- 实时推理并展示：预测类别（中英文）、置信度、Top-3 概率条、推理耗时、输入尺寸、模型版本
- 低置信度提示（< 0.65 建议人工复核）、加载中 / 成功 / 失败状态、重新选择 / 再次识别 / 重试
- 模型信息面板（`/model-info`）与六类水果样例图（来自测试集，点击即可体验）
- 后端提供 `/health`、`/model-info`、`/predict` 接口

## 2. 开源平台项目链接

- GitHub 仓库：`https://github.com/AIKA1024/fruit_recognition`（公开仓库，已推送全部提交历史；仓库体积 12 MB，权重文件不随 Git 分发，见第 9 节说明）
- 仓库可见性：公开

## 3. 环境安装

实测环境：Windows 11、Python 3.13.14、PyTorch 2.16.0（CPU 版）、torchvision 0.29.2、TensorBoard 2.22.0、FastAPI 0.168.3、NumPy 2.5.5、Pillow 13.0.0、scikit-learn 1.10.0、Matplotlib 3.11.2。

```bash
# 1) 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2) 安装 PyTorch（CPU 版即可完成全部训练与推理）
pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# 3) 安装其余依赖
pip install -r requirements.txt
```

> 有 GPU 的机器可直接使用 CUDA 版 PyTorch；代码会自动选择 `cuda`（若可用），否则使用 CPU。本项目全部实验均在 CPU 上完成。

## 4. 数据集获取方法

本项目使用 Fruit-360 的六类子集（共 1440 张，原始图片 100×100，JPG 格式），已整理在 `dataset/` 目录中，**提交时无需重新下载**。如需从头复现数据构建过程：

```bash
# 1) 从 HuggingFace 下载官方 parquet（约 397 MB；国内可把域名换成 https://hf-mirror.com）
#    https://huggingface.co/datasets/PedroSampaio/fruits-360
#    文件：data/train-00000-of-00001-086dc013443c484c.parquet
#          data/test-00000-of-00001-0d294abe3826b2e6.parquet
#    放置到 <项目上级目录>/.cache/fruits360/train.parquet 与 test.parquet

# 2) 生成六类子集与划分（固定随机种子 42）
python src/prepare_data.py \
  --train-parquet ../.cache/fruits360/train.parquet \
  --test-parquet ../.cache/fruits360/test.parquet
```

数据来源与授权：

- 数据来源：Fruit-360 公开数据集（Horea Mureșan & Mihai Oltean），HuggingFace 镜像 `PedroSampaio/fruits-360`；原始仓库 `https://github.com/Horea94/Fruit-Images-Dataset`
- 授权说明：HuggingFace 镜像标注 `license: mit`；原始 Fruit-360 为研究用途数据集，本项目仅用于课程学习与模型评估，不用于商业用途
- 筛选范围：113 类中选取 6 个类别——Apple Granny Smith、Lemon、Mandarine、Orange、Pear、Strawberry
- 划分方式：每类从官方 train 随机取 180 张，按 144 / 36 切分为本项目 train / val；每类从官方 test 随机取 60 张作为本项目 test（test 不参与训练与调参）。共 train 864 / val 216 / test 360
- 去重：所有入选图片按 SHA-1 去重（0 重复、0 损坏），`dataset/dataset_manifest.csv` 记录了文件名、来源、SHA-1、尺寸与大小
- 数据目录（ImageFolder 格式）：

```
dataset/
├── train/  (6 类 × 144 张)
├── val/    (6 类 × 36 张)
├── test/   (6 类 × 60 张)
├── samples/          # 12 张样例图，每类 2 张，取自 test（未参与训练）
├── dataset_manifest.csv
└── stats.json
```

## 5. 模型训练命令

三组实验共用同一数据划分与随机种子（42），日志分别写入 `runs/` 下独立目录：

```bash
python src/train.py --config configs/e1_custom_cnn.yaml        # E1：自定义 CNN 基线（约 6.5 分钟）
python src/train.py --config configs/e2_resnet18_frozen.yaml   # E2：ResNet18 冻结主干（约 2.2 分钟）
python src/train.py --config configs/e3_resnet18_finetune.yaml # E3：ResNet18 全量微调（约 6.5 分钟，自动生成 best_model.pth）
```

说明：

- 最佳模型选择规则：验证集 Macro-F1 更高者优先，F1 相同时取验证 Loss 更低者
- E3 配置了 `promote: true`，训练结束后会把该实验最佳权重复制为 `models/best_model.pth`，并写出 `models/model_config.json`（类别顺序、输入尺寸、归一化参数、训练超参数）
- 首次使用 `pretrained: true` 时，torchvision 会自动下载 ResNet18 ImageNet 权重（约 45 MB）到 `~/.cache/torch/hub/checkpoints/`

## 6. 模型评估命令

```bash
# 最终模型在测试集上的评估（指标 JSON、分类报告、混淆矩阵、预测明细、正例/错例图片）
python src/evaluate.py --checkpoint models/best_model.pth --split test --tag final

# 对比实验 E1 / E2
python src/evaluate.py --checkpoint models/e1_custom_cnn_best.pth --split test --tag e1
python src/evaluate.py --checkpoint models/e2_resnet18_frozen_best.pth --split test --tag e2

# 单张图片推理（独立命令行）
python src/predict.py --image dataset/test/strawberry/strawberry_0001.jpg
```

评估结果输出到 `outputs/`：`eval_<tag>.json`、`classification_report_<tag>.txt`、`confusion_matrix_<tag>.png`、`predictions_<tag>.csv`、`examples_<tag>/`。

## 7. TensorBoard 启动命令

```bash
tensorboard --logdir runs --port 6006
# 或
python -m tensorboard.main --logdir runs --port 6006
```

浏览器访问 `http://localhost:6006`，在 SCALARS 页面可同时看到三个实验的 Train/Val Loss、Train/Val Accuracy、F1_macro/val 与 LearningRate 曲线。

`runs/` 目录结构：

```
runs/
├── e1_custom_cnn_lr1e-3/          # E1 自定义 CNN：events.out.tfevents.* + history.json
├── e2_resnet18_frozen_lr1e-3/     # E2 ResNet18 冻结主干：events.out.tfevents.* + history.json
└── e3_resnet18_finetune_lr3e-4/   # E3 ResNet18 全量微调：events.out.tfevents.* + history.json
```

## 8. 前端启动命令

```bash
python src/app.py
# 等价于：uvicorn app:app --host 127.0.0.1 --port 8000（需在 src 目录下或把 src 加入 PYTHONPATH）
```

浏览器访问 `http://127.0.0.1:8000`。启动时会自动加载 `models/best_model.pth` 与 `models/model_config.json`；若模型或配置缺失，服务会拒绝启动并在终端说明原因。

接口一览：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 前端页面 `frontend/index.html` |
| GET | `/health` | 服务与模型状态 |
| GET | `/model-info` | 模型名称、版本、类别、输入尺寸、参数量、训练指标 |
| POST | `/predict` | 表单字段 `file` 上传图片，返回类别、置信度、Top-3、耗时 |

`POST /predict` 返回示例：

```json
{
  "success": true,
  "prediction": "mandarine",
  "label_en": "Mandarine",
  "label_zh": "橘子",
  "confidence": 0.955,
  "top3": [
    {"class": "mandarine", "label_en": "Mandarine", "label_zh": "橘子", "score": 0.955},
    {"class": "lemon", "label_en": "Lemon", "label_zh": "柠檬", "score": 0.014},
    {"class": "orange", "label_en": "Orange", "label_zh": "橙子", "score": 0.010}
  ],
  "latency_ms": 20.1,
  "model_version": "v1.0"
}
```

## 9. 模型文件说明

| 文件 | 说明 |
| --- | --- |
| `models/best_model.pth` | E3 第 15 个 Epoch 的最佳权重（`state_dict` + 元信息：arch、img_size、class_names、epoch、metrics），约 45 MB |
| `models/model_config.json` | 模型名、版本、类别顺序与中英文名、输入尺寸 160×160、ImageNet 均值/方差、参数量、超参数、最佳 Epoch 与验证集指标 |
| `models/e1_custom_cnn_best.pth` / `models/e2_resnet18_frozen_best.pth` / `models/e3_resnet18_finetune_best.pth` | 三组实验各自的独立最佳权重 |
| `src/model.py` | 模型结构、预处理、checkpoint 保存/加载的唯一实现，训练/评估/推理/Web 共用 |

> 说明：4 个 `.pth` 权重合计约 128 MB，受 GitHub 仓库体积与上传带宽限制，**未纳入 Git 版本管理**（`.gitignore` 已忽略 `models/*.pth`），完整权重随提交的「班级_项目名称.zip」一并提交。若只拿到仓库代码，可按第 6 节命令运行 `src/train.py` 重新生成全部权重（CPU 合计约 15 分钟，随机种子固定为 42）。

## 10. 实验结果摘要

| 实验 | 模型与设置 | 最佳 Epoch | 测试 Accuracy | Macro-F1 | Top-3 | 测试错例 | CPU 训练耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 自定义 CNN（112×112，20 Epoch，Adam 1e-3，数据增强） | 10 | 93.33% | 92.88% | 100% | 24 / 360 | 383 s |
| E2 | ResNet18 冻结主干（160×160，12 Epoch，仅训练分类头 3,078 参数） | 4 | 95.56% | 95.54% | 100% | 16 / 360 | 129 s |
| E3 | ResNet18 全量微调（160×160，16 Epoch，AdamW 3e-4 + Cosine，label smoothing 0.05） | 15 | **100.00%** | **100.00%** | 100% | 0 / 360 | 389 s |

额外鲁棒性测试（`python tools/robustness_eval.py`，对 360 张测试图施加退化后推理）：

| 退化类型 | Accuracy | 说明 |
| --- | --- | --- |
| 中心遮挡 40×40 灰色块 | 99.44% | 仅梨→青苹果 2 例错判 |
| 旋转 35° | 99.72% | 1 例错判 |
| 低照度（亮度×0.35） | 78.61% | 柠檬多被误判为青苹果，橘子多被误判为草莓 |
| 低分辨率（28px 再放大） | 55.83% | 纹理细节丢失 |
| 高斯模糊（r=3） | 19.72% | 模型高度依赖表面纹理 |
| 高斯噪声（σ=32） | 33.33% | 同上 |
| 低照度 + 模糊 | 25.56% | 组合退化最差 |

结论与局限：

- 在「单个水果、白色背景、100×100 原始实拍」的受控条件下，E3 测试集 360 张全部预测正确（模型与数据划分、清单、日志均真实对应，无数据泄漏）；但这一结果不代表复杂真实场景的泛化能力。
- 鲁棒性测试表明模型对模糊、噪声、低照度非常敏感，错误主要集中在形态/颜色相近的类别（梨 ↔ 青苹果、柠檬 ↔ 橙子、橘子 ↔ 草莓）。
- 改进方向：混入真实厨房/桌面/手持照片；训练时加入背景合成与更多退化增强（模糊、亮度、噪声、遮挡）；收集错例做增量训练；对低置信度结果给出人工复核提示（已在页面实现）。

## 11. 目录结构

```
fruit_recognition/
├── README.md
├── requirements.txt
├── source_repository.txt
├── .gitignore
├── configs/                     # 三组实验 YAML 配置
│   ├── e1_custom_cnn.yaml
│   ├── e2_resnet18_frozen.yaml
│   └── e3_resnet18_finetune.yaml
├── src/
│   ├── class_info.py            # 类别键 / 中英文名 / 源标签映射
│   ├── model.py                 # 模型、预处理、checkpoint 读写
│   ├── prepare_data.py          # 从 parquet 构建六类子集与划分
│   ├── train.py                 # 训练 + TensorBoard + 保存最佳权重
│   ├── evaluate.py              # 测试集评估、混淆矩阵、错误案例
│   ├── predict.py               # 单张图片推理（CLI + 被 app.py 复用）
│   └── app.py                   # FastAPI 后端与前端托管
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── dataset/
│   ├── train/  val/  test/      # 6 类图片（jpeg）
│   ├── samples/                 # 12 张样例图（取自 test）
│   ├── dataset_manifest.csv
│   └── stats.json
├── runs/                        # 三组实验 TensorBoard 日志 + history.json
├── models/                      # model_config.json（*.pth 权重不入库，随提交压缩包分发）
├── outputs/                     # 评估指标、混淆矩阵、错例图片、鲁棒性测试结果
├── tools/
│   ├── make_figures.py          # 生成报告静态图表
│   └── robustness_eval.py       # 鲁棒性 / 错误案例测试
├── report/
│   ├── 项目设计报告.docx
│   └── figures/                 # 报告插图（流程图、样例图、TensorBoard 截图等）
└── video/
    └── 演示视频链接.txt
```

## 12. 已知问题

- 训练数据为 Fruits-360 白底实拍图（100×100），对真实复杂背景（餐桌、手拿、杂乱环境）泛化能力有限；网页上已提示「背景杂乱或光线过暗时准确率会下降」。
- 浏览器调用摄像头需要 `http://localhost` 或 HTTPS 环境；普通 HTTP 局域网 IP 下可能无法打开摄像头，此时可改用上传图片。
- 首次运行需要联网下载预训练权重与 PyTorch 依赖；离线环境请提前准备。
- 单张推理延迟取决于 CPU 性能（本机 16 核 CPU 约 15~25 ms 端到端，纯前向约 6.5 ms）。
- `dataset/samples/` 的样例图取自测试集，用于网页「点击样例体验」演示，不会被训练脚本读取。

## 13. 提交前自查

- [x] 将仓库推送到 GitHub 并确认链接可在浏览器打开（含完整提交历史）
- [ ] 用 Word / WPS 打开 `report/项目设计报告.docx`，补齐封面班级、姓名、学号、指导教师、日期与代码链接
- [ ] 录制 5~8 分钟演示视频，现场展示 TensorBoard 三个实验曲线、启动前端并上传未参与训练的图片
- [ ] 把视频上传网盘并把链接写入 `video/演示视频链接.txt`
- [ ] 按「班级_项目名称」重命名压缩包，确认 `best_model.pth`、`runs/`、报告、视频链接齐全
