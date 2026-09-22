# 汽车尾灯车型识别系统

基于图像检索的车型判别系统。构建尾灯特征向量库(FAISS),以"特征检索"方式判别车型系列。

## 简介

不同品牌/车型的尾灯在形状、轮廓、颜色上具有差异化特征,尤其夜间亮灯时清晰可靠。系统通过车尾灯识别车型:

- **检测到尾灯**:尾灯特征 → 检索尾灯库
- **检测不到尾灯**:输出"未识别到车尾灯"

## 整体流程

```
输入图 -> 车辆检测(YOLOv8s) -> 朝向识别(YOLOv8n-cls)
   ├─ 非尾部(front/side) -> "未识别到车尾灯"
   └─ 车尾 rear -> 部件检测器定位尾灯
        ├─ 有尾灯(够大) -> 尾灯特征(ResNet50+ArcFace) -> 检索尾灯库 -> 判别车型 + 年份
        └─ 无尾灯/太小 -> "未识别到车尾灯"
-> 置信度 + Top-K + 可视化(结果图 + JSON)
```

## 环境配置

Python 3.12 | conda 环境 `carident` | GPU: RTX 5060(Blackwell,需 cu128)

```bash
conda create -n carident python=3.12 -y
conda activate carident
```

### 安装依赖

完整依赖见 [requirements.txt](requirements.txt)。关键点:

**GPU torch(RTX 5060 Blackwell sm_120,必须 cu128)**:官方 index 在国内被 SSL 间歇拦截,用阿里云直装 wheel(绕过 index 页):

```bash
pip install \
  https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0+cu128-cp312-cp312-win_amd64.whl \
  https://mirrors.aliyun.com/pytorch-wheels/cu128/torchvision-0.26.0+cu128-cp312-cp312-win_amd64.whl
```

> 单连接下载被限速(~0.45MB/s),用多线程(aria2 `-x16` 或 Python 分块 Range)可达 ~7MB/s。
> conda/pip 镜像走清华(用户目录 `.condarc` + `AppData/Roaming/pip/pip.ini`)。

**其他依赖**:

```bash
pip install ultralytics opencv-python numpy Pillow pandas scipy scikit-learn tqdm \
            faiss-cpu pytorch-metric-learning requests gradio
```

### 验证

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# torch 2.11.0+cu128 True
```

## 项目结构

```
├── detect_vehicle.py        # 车辆检测 + 部件检测器尾灯定位 + 亮灭判定
├── orientation.py            # 朝向识别(front/rear/side)
├── annotate_tool.py          # 交互式标注工具(部件框 + 朝向)
├── make_orientation_dataset.py / train_orientation.py / eval_orientation.py
├── make_parts_dataset.py / train_parts.py
├── make_taillight_dataset.py
├── embedder.py / train_embedder.py          # ResNet50 + ArcFace 嵌入网络
├── faiss_index.py            # FAISS 构建与检索
├── build_library.py          # 建库程序(尾灯)
├── recognize.py              # 识别程序(只尾灯 + 可视化)
├── eval_recognize.py         # 端到端评估(准确率/未识别率/per-series/--exclude-splits)
├── agent_app.py              # Agent 网页问答入口(gradio + OpenAI 兼容 LLM)
├── agent_config.example.json # Agent API 配置模板(复制为 agent_config.json 填 key)
├── build_all.py              # 一键训练+建库
├── check_taillight_detection.py  # 检查尾灯漏检 + 产标注队列
├── visualize_parts.py        # 部件检测可视化(画8类部件框,看准确度)
├── config.py                 # VMMRdb 配置(数据路径/阈值)
├── survey_vmmr.py            # 扫 VMMRdb 归并系列 + 剔除稀疏
├── requirements.txt
├── docs/                     # 需求分析/原理/技术设计/数据标注规范/更新日志
├── docs/实施计划/            # 实施计划文档(待实施/已完成)
├── data/
│   ├── raw/{车型}/           # 原始图(VMMRdb 全量 9170 车型目录)
│   ├── annotations/          # 标注 JSON
│   ├── annotate_queue.json   # 标注增强队列(check 产,gitignore)
│   ├── vmmr_series.json      # VMMRdb 系列清单(survey 产,gitignore)
│   ├── orientation_dataset/  # 朝向数据集
│   ├── parts_dataset/        # 部件数据集
│   ├── taillight_dataset/    # 尾灯特征训练集(train 3188/val 392/test 411 裁剪)
│   │   └── manifest.json     # 原图级 split 清单(eval --exclude-splits 用)
│   └── features/             # FAISS 库 + 元数据(含 year)
└── runs/
    ├── cls/orientation/                      # 朝向分类器
    ├── detect/parts_v2/                      # 部件检测器
    └── embedder/taillight/                  # 嵌入网络
```

## 快速开始

库已构建好,直接识别:

```bash
conda activate carident
python recognize.py data/raw/volkswagen_jetta_1992/volkswagen_jetta_1992_1.jpg
```

> 示例必须是 19 个库内系列的图；库外车型（如 acura/buick）会被强行归到最像的库内系列或标"未知"。

输出到 `{图名}_recognize/`:结果图(标注车型 + 置信度)+ `{图名}_result.json`。

### Agent 网页问答

CLI 之外还有一个网页入口:上传图 + 自然语言提问,LLM 调用识别工具并用中文解释结果(车型/年份/置信度/存疑说明),右侧展示标注图。识别仍由本地流水线完成,LLM 只做解释层。

```bash
conda activate carident
python agent_app.py          # http://127.0.0.1:7860
```

首次使用需配置:复制 `agent_config.example.json` 为 `agent_config.json`,填 `base_url` / `api_key` / `model`。任何 OpenAI 兼容端点都可用(GLM/DeepSeek/本地 Ollama 等,改 base_url 即切换);环境变量 `AGENT_BASE_URL` / `AGENT_API_KEY` / `AGENT_MODEL` 优先于文件。`agent_config.json` 含 key,已加入 .gitignore。

设计要点:支持的 19 个车型系列写死在 system prompt;置信度是 cosine 相似度而非概率,top-K 候选差距 <0.03 时助手会主动说明"存疑";"未识别到车尾灯"被解释为检测环节问题而非没有尾灯。首次识别需加载模型(约几秒)。

## 完整流程(从零构建)

### 1. 数据准备

原始图放 `data/raw/{车型}/`(车尾/正面/侧面多角度,含亮灯+灭灯)。

### 2. 标注(产出部件/朝向数据集)

```bash
python annotate_tool.py [车型名]   # 拖拽标部件框 + 选朝向,存 data/annotations/*.json;传车型名从该车型开始
```

### 3. 训练 + 建库（一键）

```bash
python build_all.py                  # 全流程（数据集->训练->建库）
```

加新车型时（朝向/部件检测器通用，可跳过，只重训特征网络 + 重建库）：

```bash
python build_all.py --only-embedder
```

自定义跳过某组：

```bash
python build_all.py --skip-orientation --skip-parts
```

子集验证特征网络（快速跑通：make_* 取图片最多的 N 系列，每系列最多 M 图）：

```bash
python build_all.py --only-embedder --limit 50 --max-per-series 30
python build_all.py --only-embedder --series-file train_series.json --max-per-series 200
```

手动命令（参考，等价于 `build_all.py`）：

```bash
python make_orientation_dataset.py && python train_orientation.py
python make_parts_dataset.py && python train_parts.py
python make_taillight_dataset.py
python train_embedder.py taillight
python build_library.py taillight
```

### 4. 加新车型（先 check 再决定是否标注）

加新车型**不一定需要标注**。先用 check 检查部件检测器在新车型上是否漏检尾灯：

```bash
python check_taillight_detection.py 新车型名        # 只查新车型（也可不传参数查全部）
python check_taillight_detection.py --limit 50      # 查图片最多的 top50 系列
```

check 同时把漏检图（rear 无尾灯）写入 `data/annotate_queue.json`，供标注工具按 `n` 逐张跳转补标。

看输出「0尾灯/rear图 比例」（1尾灯=后侧方单侧正常，2+尾灯=正后双侧正常，0尾灯=漏检）：

| 0尾灯/rear图比例 | 含义 | 操作 |
|---|---|---|
| 低（多数 1~2 灯） | 部件检测器正常 | `python build_all.py --only-embedder`（重训特征网络+建库） |
| 高（>30% 0尾灯） | 部件检测器**漏检**（尾灯形状没见过） | 标注部件框 + `python build_all.py --skip-orientation`（重训部件+特征网络+建库） |

> 标注：`python annotate_tool.py`，按 `n` 跳到 check 产的漏检图队列，画尾灯框保存自动出队（每车型 20-30 张 rear 图）。重训后再跑 check 验证 0尾灯比例下降。
> 判读依据：尾灯少但 rear 图也少 = 数据少（补车尾图）；rear 图多但尾灯少 = 漏检（补标注+重训部件）。

### 5. 识别

```bash
python recognize.py <图片或目录>   # 传目录则批量识别该目录所有图
```

## 模型与指标

| 模型 | 产出 | 指标 |
|---|---|---|
| 朝向分类器 | runs/cls/orientation | front/rear/side 三类 |
| 部件检测器 | runs/detect/parts_v2 | taillight mAP50≈0.98（旧 val 集口径；现 val 42 图整体 mAP50=0.911，待重测） |
| 尾灯嵌入网络 | runs/embedder/taillight | val R@1 **待重测**（旧重复数据口径 0.731；新 val 392 图） |

特征库:`data/features/taillight_index.faiss` + `taillight_meta.json`（19 系列 / 3188 条，2026-09-02 去重重建）。

**端到端真实基线**(854 图，`eval_recognize.py --exclude-splits train`，2026-09-02)：

| 指标 | 值 |
|---|---|
| top1 准确率 | **36.4%** (311/854) |
| 有尾灯时准确率 | **90.1%** (311/345) |
| 未识别尾灯率 | 59.6% (509/854) — 主瓶颈 |
| 误识别率 | 4.0% (34/854) |

> 旧口径 40.1% 含"检索到自己"的虚高（eval 图与建库 train 图重叠）；现已用 `manifest.json` 按原图排除 train 图。

## 关键设计决策

- **部件检测器替代 HSV 红色分割**:HSV 尾灯定位在灭灯/红色干扰下不准,改用训练好的部件检测器(不依赖颜色,灭灯鲁棒)。
- **ArcFace 度量学习(非三元组)**:小数据下收敛更稳、无需难样本挖掘。
- **只尾灯识别**:检测到尾灯才检索尾灯库,检测不到输出"未识别到车尾灯"。
- **统一库 + lit_status 过滤**:亮/灭灯样本共库,检索时按查询状态过滤。

## 数据局限

- data/raw 含 VMMRdb 全量(9170 车型目录);当前训练/库为 **19 系列**子集(`train_series.json`,每类 ≤200 图)。
- **未识别尾灯率 59.6% 是主瓶颈**,两个来源:
  - **车辆检测漏皮卡**:COCO 预训练的 yolov8s 不认识老款皮卡,silverado/f150 评估时 0/12、0/18(车辆阶段就漏检,加 truck 类无效,需微调车辆检测器)。
  - **部件检测器漏尾灯**:只标注训练了 acura/audi/bmw/bentley,未标注车型漏检 68-75%(如 prius 44/50)。
- 库内亮灯样本极少(9/3188),亮/灭状态过滤实际无区分度。
- 库外图置信度低(合理,不匹配);老年份样本少的车型易被相似车型以微弱优势抢走 top1。

## 后续优化

- **微调车辆检测器救皮卡漏检**(对 59.6% 未识别率贡献最大的单点)。
- 补标漏检车型尾灯框(prius/ford_mustang 等)→ 重训部件检测器。
- 重测 R@1(新去重 val 集 392 图) + 可选 embedder 去重数据重训。
- 置信度改 margin 标定(top1 与次类别差距过小判"未知")。
- 增量入库(新车型不重训)、视频流识别(Phase 4 扩展)。

## 文档

- [需求分析.md](docs/需求分析.md) — 完整需求与架构
- [原理.md](docs/原理.md) — 检测原理(部件检测器定位尾灯)
- [朝向识别-技术设计.md](docs/朝向识别-技术设计.md)
- [特征提取网络-技术设计.md](docs/特征提取网络-技术设计.md)
- [交互式标注工具-技术设计.md](docs/交互式标注工具-技术设计.md)
- [部件识别-技术设计.md](docs/部件识别-技术设计.md) - 8 类部件检测器
- [尾灯定位-技术设计.md](docs/尾灯定位-技术设计.md) - 部件检测器定位尾灯 + 亮灭判定
- [识别程序-技术设计.md](docs/识别程序-技术设计.md) - 只尾灯识别 + 可视化（recognize.py）
- [数据标注规范.md](docs/数据标注规范.md) - 部件类别/朝向/数据组织/划分
- [更新日志.md](docs/更新日志.md) - 按日期的变更记录
