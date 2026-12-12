# 🫁 胸部 X 光肺炎检测 —— ResNet-50 + Grad-CAM，并以 API 形式提供服务

[English](README.md) | **简体中文**

![ci](https://github.com/momingaaaaaa/medical-xray-cv/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11-blue)
![license](https://img.shields.io/badge/license-MIT-green)

一个端到端的计算机视觉系统：在胸片上提示肺炎，并告诉放射科医生**模型看的是哪里**。
以迁移学习微调的 ResNet-50 与手工特征基线做对照，用 Grad-CAM 热图**和删除实验**让预测可审计，
封装为可安装的 Python 包，通过 FastAPI 提供服务，前端是一个只走 HTTP 的 Streamlit 瘦客户端。

这个仓库刻意**不只是 notebook**：预处理只有一份实现，模型每个进程只加载一次，异常映射为 HTTP 状态码，
测试套件在 CI 上运行——不需要 GPU、不需要数据集、也不需要那 94 MB 的权重。

| | |
| :--- | :--- |
| **测试** | 62 个测试，96% 分支覆盖率，无需 GPU / 数据集 |
| **质量门禁** | `ruff` + `mypy` 全绿，CI 强制 |
| **服务** | FastAPI（`/predict`、`/predict/batch`、`/explain`、`/healthz`、`/readyz`、`/model`、`/metrics`） |
| **打包** | `pyproject.toml`、Dockerfile（API + UI 两个 stage）、docker-compose |
| **留出测试集** | 准确率 92.1%，ROC-AUC 0.979，特异度 82.5% 时敏感度 98.0% |

---

## 🎯 问题定义

胸片肺炎筛查的两类错误**代价并不对称**：

- **漏诊（假阴性）** 会延误抗生素使用，可能致命。
- **误报（假阳性）** 带来额外检查、费用和焦虑，但可以挽回。

因此模型以**召回率不低于 95%** 为约束来选阈值，并如实报告为此牺牲的特异度。
在这个数据集上，单看准确率是没有意义的：测试集里肺炎占 62.5%，"全判肺炎"就已经有 62.5%。

还有第二个更硬的要求：临床医生不会凭一个黑箱做决定。每次预测必须附带**证据定位**，
而且这个定位本身必须**可检验**——下面那个删除实验就是干这个的。

---

## 📊 数据集

**Chest X-Ray Images (Pneumonia)** —— 5,856 张儿童胸片，两类：`NORMAL` 与 `PNEUMONIA`。

| 划分 | NORMAL | PNEUMONIA | 合计 | 肺炎占比 |
| :--- | :---: | :---: | :---: | :---: |
| 训练 | 1,147 | 3,300 | 4,447 | 74.2% |
| 验证 | 202 | 583 | 785 | 74.3% |
| 测试（留出） | 234 | 390 | 624 | 62.5% |
| **合计** | **1,583** | **4,273** | **5,856** | **73.0%** |

**关于划分的两个刻意决定：**

1. 官方 Kaggle 划分只给了一个**16 张图的验证集**，统计上毫无用处。我们保留官方测试集不动
   （以便与已发表结果可比），把 train+val 合并后按 **85/15 分层**重新划分，得到可用的 785 张验证集。
2. 注意**先验漂移**：训练集肺炎占 74.2%，测试集只占 62.5%。所以测试准确率不能和训练准确率直接比，
   下面所有结果都按类别分别报告。

原始图像尺寸从 **384×127 到 2916×2713** 不等，缩放与归一化是必需项，不是锦上添花。

---

## 🧠 方法

| 环节 | 设计 |
| :--- | :--- |
| 骨干网络 | `resnet50`（ImageNet-1k 预训练，经 `timm`），2,350 万可训练参数 |
| 输入 | 灰度 → 三通道，224×224，ImageNet 均值/方差 |
| 训练增强 | RandomResizedCrop(0.85–1.0)、旋转 ±10°、亮度/对比度抖动 ±15% |
| 验证/测试变换 | **仅**缩放 + 归一化 |
| 损失 | 交叉熵 |
| 优化器 | AdamW，差分学习率：骨干 **1e-4** / 分类头 **1e-3**，权重衰减 1e-4 |
| 调度 | 余弦退火，8 个 epoch，batch 32 |
| 精度 | **BF16 混合精度**（RTX 5070 Laptop，CUDA 12.8） |
| 选模型 | 按**验证集 ROC-AUC**（与阈值无关）取最优 |
| 决策阈值 | 验证集上满足 **召回 ≥ 95%** 的最高阈值 |

**为什么是 ResNet-50？** 普通极深 CNN 会有梯度消失：反复的雅可比连乘把反传信号推向零。
残差块计算 `H(x) = F(x) + x`，那个恒等项给梯度贡献一个 `+1`——一条无损的"梯度高速公路"，
让 50 层以上能稳定训练。

**增强的纪律（经典面试陷阱）。** 增强只作用于**训练集**；验证集和测试集只做确定性的缩放与归一化。
在评估集上做增强会泄漏信息、虚高指标。

**为什么不做水平翻转？** 胸片在病理上**并非左右对称**。镜像会移动心影、反转解剖侧别，
标签语义可能真的改变。旋转、缩放、亮度抖动是安全的，镜像不是。

---

## 📈 结果

以下数字全部来自 624 张留出测试集，阈值取验证集选定值（0.50），
可用 `make eval` 复现（见 `results/eval_test.json`）。

| 模型 | 准确率 | ROC-AUC | NORMAL 召回（= 特异度） | PNEUMONIA 召回 |
| :--- | :---: | :---: | :---: | :---: |
| 多数类（"全判肺炎"） | 62.5% | 0.500 | 0.0% | 100.0% |
| 逻辑回归 + 32 桶直方图 | 61.5% | 0.689 | 1.3% | 97.7% |
| 随机森林 + 32 桶直方图 | 78.2% | 0.880 | 50.4% | 94.9% |
| **ResNet-50（微调）** | **92.1%** | **0.979** | **82.5%** | **98.0%** |

混淆矩阵：**TP=382、FP=41、TN=193、FN=8**——624 张里错 49 张。

**诚实地读这张表。** 随机森林 78.2% 的准确率看着还行，但它的 NORMAL 召回只有 **50.4%**，
意味着**一半的健康人被送去复查**；它的肺炎高召回只是"肺炎是多数类"的副产品。
CNN 把特异度提到 82.5% 的同时，把肺炎召回也提到 98.0%。

**关于可复现性的一句实话。** PyTorch 默认关闭 `torch.backends.cudnn.deterministic`，
重复评估会在边界样本上出现差异：同一个 checkpoint 重跑，624 张里有 1–3 张预测翻转。
因此 `make eval` 默认关闭 cuDNN 自动调优，`results/eval_test.json` 记录的是本文引用的那次运行。

---

## 🔍 可解释性：热图真的在"解释"吗？

Grad-CAM 很容易画出来，也很容易被过度解读。这个项目把热图当作**待检验的假设**：
如果高亮像素真的是证据，遮住它们就应该改变模型的答案。

**删除实验。** 对每张图，按**模型预测的那一类**计算 CAM，把激活最强的 top-k% 像素替换为图像均值，
再跑一遍模型，指标是 **p(预测类)** 的下降幅度。

> 用**均值**填充而不是涂黑很关键：纯黑块是分布外输入，无论模型学到什么都没法正常判断，
> 那样测出来的下降毫无意义。

测试集随机抽样 80 张（seed 0），按真实标签分组：

| 遮挡比例 | NORMAL 图像 | PNEUMONIA 图像 |
| :---: | :---: | :---: |
| 10% | **+0.271** | **+0.024** |
| 20% | +0.289 | +0.117 |
| 30% | +0.349 | +0.260 |

**这说明了什么。** 对 NORMAL 预测，证据是**集中的**：遮掉 10% 的高激活区域就让置信度掉 27 个点，
继续加大遮挡变化不大。对 PNEUMONIA 预测，10% 时分数几乎不动，随遮挡比例增加才逐步下降——
证据是**分散**的（弥漫性双侧渗出），14×14 的 CAM 没法局部化。

**临床上意味着什么。** 这张热图能忠实地解释"为什么判为正常"，但不能可靠地指出"病灶在哪"。
只看图就说"模型看的是病灶位置"是错的。诚实的结论是：它足以审计"判为清晰"的理由，
但不足以引导放射科医生的视线。

---

## 🔬 它在作弊吗？边框实验

胸片数据集里常有烧录进去的左右标记（L/R）、文字和扫描边框。模型完全可以学到这些而不是肺部，
然后照样报出高准确率——这是典型的 shortcut learning。最便宜也最诚实的检验：
把每张测试图外侧 6% 裁掉再测一遍。

| 版本 | 准确率 | ROC-AUC | NORMAL 召回 | PNEUMONIA 召回 |
| :--- | :---: | :---: | :---: | :---: |
| 原始 | 92.3% | 0.979 | 82.5% | 98.2% |
| 裁掉边框 | 83.9% | 0.965 | **58.1%** | 99.5% |

裁掉边框后**准确率掉 8 个点、NORMAL 召回掉 24 个点**，而肺炎召回反而上升。有两种解释，
而这个实验**无法区分**：

1. 模型"判正常"的一部分证据来自摆位/边框/侧别标记，而不是肺实质；**或者**
2. 裁剪本身就是分布偏移——训练时模型从没见过裁过的图。

要下定论，得加上随机裁剪增强重新训练，看差距是否收敛。在那之前，
"这个模型只看肺"这个说法**没有证据支持**，我不会这么写。原始数据：`results/shortcut_test.json`。

---

## 🏗 架构

```
medical-xray-cv/
├── src/xray/                  # 可安装的包——所有逻辑只在这里
│   ├── config.py              # pydantic-settings，XRAY_* 环境变量
│   ├── preprocess.py          # 解码 + 变换（训练 == 服务，单一来源）
│   ├── model.py               # ModelBundle：checkpoint -> 预测 / 解释 / 模型卡
│   ├── explain.py             # Grad-CAM 渲染 + 删除实验
│   ├── metrics.py             # 阈值策略 + 二分类指标
│   ├── data.py                # 基于 manifest 的数据集与训练/评估变换
│   ├── train.py               # 可复现训练 CLI   (xray-train)
│   ├── evaluate.py            # 可复现评估 CLI   (xray-eval)
│   ├── schemas.py             # pydantic 请求/响应契约
│   ├── errors.py              # 带 HTTP 状态码的类型化异常
│   └── logging.py             # 带请求关联 ID 的 JSON 日志
├── api/main.py                # FastAPI 应用工厂 + 路由 + 中间件
├── streamlit_app.py           # 瘦客户端：只走 HTTP，不 import torch
├── scripts/                   # prepare_data、download_weights、export_onnx
├── tests/                     # 62 个测试，合成 checkpoint，纯 CPU
├── docker/requirements-api.txt
├── Dockerfile                 # runtime + ui 两个 stage
├── docker-compose.yml
├── results/                   # 本文引用的评估 JSON
└── notebooks/                 # 探索记录（EDA、训练、Grad-CAM 讲解）
```

**请求流向。** 前端不加载模型：它把文件 POST 给 API，API 用 PIL 解码、套用共享的变换、
在线程池里跑前向（保证 `/healthz` 不会被阻塞），返回 JSON——热图以 base64 PNG 返回。

| 端点 | 用途 |
| :--- | :--- |
| `POST /predict` | 概率、判定、延迟 |
| `POST /predict/batch` | 最多 16 个文件；按文件报错，而不是整批失败 |
| `POST /explain` | 预测 + Grad-CAM PNG + 删除实验分数 |
| `GET /healthz` | 存活探针——不碰模型 |
| `GET /readyz` | 就绪探针——权重加载失败时返回 503 并说明原因 |
| `GET /model` | 模型卡：版本、阈值、留出集指标 |
| `GET /metrics` | 进程内计数器 |

交互式文档：`http://localhost:8000/docs`。

---

## 🚀 快速开始

### 方式 A —— 本地（Python 3.11）

```bash
git clone https://github.com/momingaaaaaa/medical-xray-cv.git
cd medical-xray-cv

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # 或 /cpu
pip install -e ".[dev,ui]"

python scripts/download_weights.py    # 94 MB 发布附件，校验 SHA-256
uvicorn api.main:app --port 8000      # 终端 1
streamlit run streamlit_app.py        # 终端 2  -> http://localhost:8501
```

如果所在网络会重置 GitHub 的 release 下载，加 `--proxy`（或设置 `HTTPS_PROXY` 环境变量）：

```bash
python scripts/download_weights.py --proxy http://127.0.0.1:8080
```

### 方式 B —— Docker

```bash
python scripts/download_weights.py
docker compose up --build
# 前端 http://localhost:8501   API http://localhost:8000/docs
```

权重**不**打进镜像，而是从 `./models` 只读挂载。

### 不开浏览器也能验证

```bash
curl -s localhost:8000/readyz
curl -s -X POST localhost:8000/predict -F "file=@data/raw/test/PNEUMONIA/x.jpg" | python -m json.tool
```

---

## 🔁 可复现性

```bash
make data      # 从 HuggingFace 镜像落盘 5,856 张图（约 1.2 GB）
make train     # 8 个 epoch，固定种子，产出 models/resnet50_xray.pth 与 outputs/metrics.json
make eval      # 留出集指标 + 20 张图的删除实验 -> results/
make onnx      # 可选导出，并用 onnxruntime 校验数值一致性
```

- **划分写在 `data/manifest.csv` 里**，不在代码里，所以训练和评估不可能对"哪些是留出集"各执一词。
- `--seed` 固定 Python/NumPy/PyTorch 随机源；`--deterministic` 关闭 cuDNN 自动调优。
- checkpoint 自带阈值、输入尺寸、归一化常数和指标，服务端不需要重复配置或猜。
- 训练在 RTX 5070 Laptop 上 8 个 epoch 约 12 分钟；CPU 推理约 0.4 秒/张。

---

## 🧰 工程决策

| 决策 | 理由 |
| :--- | :--- |
| 训练与服务共用一份 `build_transform` | 变换漂移是生产环境最常见的"静默掉点"原因 |
| `ModelBundle` 在 lifespan 里只加载一次 | 每请求加载 94 MB 会主导延迟；一次加载约 1 秒 |
| 推理包在 `run_in_threadpool` 里 | CPU 密集前向时 `/healthz` 仍然可响应 |
| 应用工厂接收 `Settings` | 测试可以把应用指向临时 checkpoint，不用 monkeypatch |
| 异常自带 HTTP 状态码 | 一个处理器统一渲染 `{"error": {code, message, request_id}}` |
| 权重放 Release + 固定 SHA-256 | `git clone` 保持轻量；下载损坏会直接报错而不是悄悄掉点 |
| ONNX 导出只做**可选** | `/predict` 可以摆脱 torch；Grad-CAM 需要梯度，`/explain` 仍走 PyTorch——这一点写明白，不藏 |
| 用 numpy 实现伪彩色而非 OpenCV | 少一个依赖，容器不需要 libGL |
| 保留 notebook，逻辑搬进包 | notebook 是探索记录，包是可复现的产物 |

**一个已知的运维注意点。** 新起的线程池里第一次调用 `/explain` 约需 10 秒（一次性初始化 cuDNN 句柄），
之后在 RTX 5070 上约 70 ms。在意 p99 的话，部署后先预热。

---

## 🧪 开发

```bash
pip install -e ".[dev]"
make check     # ruff check + ruff format --check + mypy + pytest --cov
pre-commit install
```

CI（`.github/workflows/ci.yml`）跑 lint、类型、带覆盖率下限的测试，并**构建两个 Docker 镜像**——
镜像构建在装有 Docker 的机器上验证，所以那台没有 Docker 的 GPU 开发机不必迁就。

**测试是自洽的**：一个随机初始化的 ResNet-18 以真实 schema 存成 checkpoint，
所以测试套件不需要数据集、不需要权重、不需要 GPU，覆盖了模型契约、HTTP 层
（200/413/415/422/503 各条路径）、阈值策略，以及训练 CLI 的端到端流程。

---

## ⚠️ 局限

- **只有一个公开数据集，且仅儿童。** 5,856 张儿童胸片，未在跨机构、跨设备、成人数据上验证。
  训练集（74.2% 正例）与测试集（62.5%）之间的先验漂移是真实存在的。
- **标签有噪声。** 该数据集的标签是从放射报告里用 NLP 抽取的，不是来自经过人工确认的临床终点。
- **边框捷径尚未排除**——见上面的边框实验："判正常"的证据可能有一部分来自摆位/边框。
  在有裁剪增强重训的结果之前，知情的评审者应当如此假设。
- **肺炎定位能力弱。** 删除实验显示 CAM 对肺炎证据定位不足（渗出是弥漫的）；
  它只对审计"判正常"可靠。
- **没有在线 demo。** Streamlit 应用本地跑（或 `docker compose`）；没有提供托管实例，
  因为权重 94 MB，且推理希望有 GPU。
- **不是医疗器械。** 仅用于研究与作品展示。

---

## 📚 数据与致谢

- 数据集：[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
  （Kermany 等），使用 HuggingFace 镜像 `hf-vision/chest-xray-pneumonia`。
- 骨干网络：[`timm`](https://github.com/huggingface/pytorch-image-models)。
- Grad-CAM：[`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam)。

## 许可证

MIT —— 见 [LICENSE](LICENSE)。
