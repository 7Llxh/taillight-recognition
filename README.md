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
   └─ 车尾 rear -> 部件检测器定位 3 类车尾灯
        ├─ 有灯(够大) -> 主灯特征(ResNet50+ArcFace) -> 检索尾灯库 -> 判别车型 + 年份
        └─ 无灯/太小 -> "未识别到车尾灯"
-> 置信度 + Top-K + 可视化(结果图 + JSON)

3 类车尾灯（按物理位置，不按功能）：
  taillight(主灯，含后备箱盖上的独立内段) / bumper_light(保险杠灯) / high_mount_stop(高位刹车灯)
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

**安装本项目包**（一次即可；之后可在任意目录使用 `python -m carident...`）：

```bash
pip install -e .
```

### 验证

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# torch 2.11.0+cu128 True
```

## 项目结构

```
├── pyproject.toml            # 包定义（src 布局；pip install -e .）
├── src/carident/             # 实现（Python 包）
│   ├── paths.py              # 项目根 / data / runs / weights / features 路径常量
│   ├── config.py             # 配置(数据路径/阈值/EMBED_DIM)
│   ├── models/               # detect_vehicle / orientation / embedder / faiss_index
│   ├── datasets/             # 数据集生成、清单准备、校验、VMMRdb 扫描
│   ├── training/             # 朝向/部件/嵌入网络训练与评估
│   ├── pipeline/             # recognize / build_library / eval_recognize / build_all / agent_app
│   ├── tools/                # annotate_tool / review_rear_queue / visualize_parts / check / protect
│   └── crawl/                # 新浪爬虫、车尾门控、finalize、批次切分
├── agent_config.example.json # Agent API 配置模板(复制为 agent_config.json 填 key)
├── requirements.txt
├── docs/                     # 需求分析/原理/技术设计/数据标注规范/更新日志
├── docs/实施计划/            # 实施计划文档(本地,gitignore)
│   └── 已实施/              # 已完成计划归档
├── data/
│   ├── raw/{车型}/           # 旧 VMMRdb 原始图(9170 车型目录)
│   ├── annotate_rear/{系列}/ # 新数据集 sina_rear 的真实 rear 图(标注用)
│   ├── annotations/          # 标注 JSON(新旧共用)
│   ├── annotate_queue.json   # 标注增强队列(check 产,gitignore)
│   ├── new_series.json       # sina_rear 全量清单(本地,gitignore)
│   ├── pilot_series.json     # 新数据试点名单(本地,gitignore)
│   ├── train_series_combined.json # 旧19+新试点合并名单(本地,gitignore)
│   ├── vmmr_series.json      # VMMRdb 系列清单(survey 产,gitignore)
│   ├── orientation_dataset/  # 朝向数据集
│   ├── parts_dataset/        # 部件数据集(10 类)
│   ├── taillight_dataset/    # 尾灯特征训练集(train 3460/val 424/test 450 裁剪)
│   │   └── manifest.json     # 原图级 split 清单(eval --exclude-splits 用)
│   └── features/             # FAISS 库 + 元数据(含 light_type/dim)
└── runs/
    ├── cls/orientation/                      # 朝向分类器
    ├── detect/parts_v2/                      # 10 类部件检测器
    └── embedder/taillight/                  # 嵌入网络(维度自动推断)
```

> 源码全部位于 `src/carident/`，根目录不再有同名脚本。先执行 `pip install -e .`，之后命令统一为 `python -m carident.<子包>.<模块>`，例如 `python -m carident.pipeline.recognize <图片>`。代码中的旧导入 `from detect_vehicle import ...` 需改为 `from carident.models.detect_vehicle import ...`。

## 快速开始

库已构建好,直接识别:

```bash
conda activate carident
python -m carident.pipeline.recognize data/raw/volkswagen_jetta_1992/volkswagen_jetta_1992_1.jpg
```

> 示例必须是当前库内系列的图（旧库 19 类；新库以 `data/features/taillight_meta.json` 为准）；库外车型会被强行归到最像的库内系列或标"未知"。

输出到 `{图名}_recognize/`:结果图(标注车型 + 置信度)+ `{图名}_result.json`。

### Agent 网页问答

CLI 之外还有一个网页入口:上传图 + 自然语言提问,LLM 调用识别工具并用中文解释结果(车型/年份/置信度/存疑说明),右侧展示标注图。识别仍由本地流水线完成,LLM 只做解释层。

```bash
conda activate carident
python -m carident.pipeline.agent_app          # http://127.0.0.1:7860
```

首次使用需配置:复制 `agent_config.example.json` 为 `agent_config.json`,填 `base_url` / `api_key` / `model`。任何 OpenAI 兼容端点都可用(GLM/DeepSeek/本地 Ollama 等,改 base_url 即切换);环境变量 `AGENT_BASE_URL` / `AGENT_API_KEY` / `AGENT_MODEL` 优先于文件。`agent_config.json` 含 key,已加入 .gitignore。

设计要点:支持的车型系列从特征库 meta 动态读取(不再写死 19 个);置信度是 cosine 相似度而非概率,top-K 候选差距 <0.03 时助手会主动说明"存疑";"未识别到车尾灯"被解释为检测环节问题而非没有尾灯。首次识别需加载模型(约几秒)。

## 完整流程(从零构建)

### 1. 数据准备

原始图放 `data/raw/{车型}/`(车尾/正面/侧面多角度,含亮灯+灭灯)。

### 2. 标注(产出部件/朝向数据集)

```bash
# 旧 VMMRdb
python -m carident.tools.annotate_tool [车型名]
# 新数据集 sina_rear(只标真实 rear 图)
python -m carident.tools.annotate_tool --data-dir data/annotate_rear --series-file data/first_batch.json
```

部件 10 类（3 类车尾灯 + 7 类原有部件）；3 类灯按物理位置标，规则见 [数据标注规范.md](docs/数据标注规范.md)。新数据标注集由 `carident.datasets.prepare_new_dataset` 生成（逐张复检 + 车辆面积 ≥3% + 只取主车）。

### 3. 训练 + 建库（一键）

```bash
python -m carident.pipeline.build_all                  # 全流程（数据集->训练->建库）
```

**加新车型默认不需要重训**：用现有 embedder 提特征、追加到 FAISS 库即可（enrollment-only，见 `carident.pipeline.build_library --append`）。只有新类 held-out R@1 比基线低 >2 个点、或与旧类混淆明显时，才做增量微调：

```bash
# 触发微调时才用
python -m carident.pipeline.build_all --only-embedder --series-file data/train_series_combined.json

# 生成合并数据集（旧 VMMRdb + 新试点）
python -m carident.datasets.make_taillight_dataset \
  --series-manifest "data/vmmr_series.json=data/raw" \
  --series-manifest "data/new_series.json=E:/数据集" \
  --series-file data/train_series_combined.json \
  --out-dir data/taillight_dataset_combined
```

自定义跳过某组：

```bash
python -m carident.pipeline.build_all --skip-orientation --skip-parts
```

子集验证特征网络（快速跑通：make_* 取图片最多的 N 系列，每系列最多 M 图）：

```bash
python -m carident.pipeline.build_all --only-embedder --limit 50 --max-per-series 30
python -m carident.pipeline.build_all --only-embedder --series-file train_series.json --max-per-series 200
```

维度扫描 / 微调示例：

```bash
# 独立训练一个 128 维模型（不会覆盖 512 维）
python -m carident.training.train_embedder taillight --dim 128 --seed 42 \
  --data-dir data/taillight_dataset_combined --out-dir runs/embedder/taillight_128
# 从 512 维权重微调到 128 维：只加载 backbone，head/ArcFace 重新初始化
python -m carident.training.train_embedder taillight --dim 128 --init runs/embedder/taillight/best.pt \
  --backbone-lr 1e-5 --lr 1e-4
```

手动命令（参考，等价于 `carident.pipeline.build_all`）：

```bash
python -m carident.datasets.make_orientation_dataset && python -m carident.training.train_orientation
python -m carident.datasets.make_parts_dataset && python -m carident.training.train_parts
python -m carident.datasets.make_taillight_dataset
python -m carident.training.train_embedder taillight
python -m carident.pipeline.build_library taillight
```

### 4. 加新车型（先 check 再决定是否标注）

加新车型**不一定需要标注**。先用 check 检查部件检测器在新车型上是否漏检车尾灯：

```bash
python -m carident.tools.check_taillight_detection 新车型名
python -m carident.tools.check_taillight_detection --limit 50
# 新数据集
python -m carident.tools.check_taillight_detection --raw-root "E:/数据集" \
  --series-manifest data/new_series.json --series-file data/pilot_series.json
```

check 同时把漏检图（rear 无车尾灯）写入 `data/annotate_queue.json`，供标注工具按 `n` 逐张跳转补标。

看输出「0 灯/rear 图 比例」（1 灯=后侧方单侧正常，2+ 灯=正后双侧正常，0 灯=漏检）：

| 0 灯/rear 图比例 | 含义 | 操作 |
|---|---|---|
| 低（多数 1~2 灯） | 部件检测器正常 | **enrollment-only**：`carident.pipeline.build_library taillight --append`；只有指标下降才 `carident.pipeline.build_all --only-embedder` |
| 高（>30% 0 灯） | 部件检测器**漏检**（灯形状没见过） | 补标注 + `carident.pipeline.build_all --skip-orientation`（重训部件+特征网络+建库） |

> 标注：`python -m carident.tools.annotate_tool --data-dir data/annotate_rear --series-file data/first_batch.json`；check 产的漏检队列可按 `n` 逐张补标。建议每车型标 1-2 张，先覆盖灯型而不是标完整个系列。重训后再跑 check 验证 0 灯比例下降。
> 判读依据：尾灯少但 rear 图也少 = 数据少（补车尾图）；rear 图多但尾灯少 = 漏检（补标注+重训部件）。

### 5. 识别

```bash
python -m carident.pipeline.recognize <图片或目录>   # 传目录则批量识别该目录所有图
```

## 新数据集（sina_rear）接入

新数据放在 `E:\数据集\sina_rear`（不在仓库内），3756 个系列 / 30,176 张图，每个系列自带爬虫 manifest。

```bash
# 1. 扫描 + 选试点 + 生成标注集（默认逐张复检）
python -m carident.datasets.prepare_new_dataset --roots "E:/数据集/sina_rear" --raw-root "E:/数据集" \
  --pilot 400 --min-rear 5 --probe-series 1200 --min-vehicle-ratio 0.03 \
  --annotate-dir data/annotate_rear

# 2. 标注（只标真实 rear 图）
python -m carident.tools.annotate_tool --data-dir data/annotate_rear --series-file data/first_batch.json

# 3. 生成合并训练集（旧 19 类 + 新试点）
python -m carident.datasets.make_taillight_dataset \
  --series-manifest "data/vmmr_series.json=data/raw" \
  --series-manifest "data/new_series.json=E:/数据集" \
  --series-file data/train_series_combined.json \
  --out-dir data/taillight_dataset_combined
```

注意：
- 爬虫 `manifest.json` 的 `view` 标签**不可靠**（会把内饰里透过玻璃拍到的背景车判成 rear）；`carident.datasets.prepare_new_dataset` 默认逐张复检，并要求最大车辆框 ≥3% 图面积、只取主车。
- 当前试点 400 系列 / 2,928 张真实 rear 图；首批队列 24 系列 / 193 张，已完成 19 系列 / 40 张（10 类检测器已重训，待扩到 100-200 张）。
- 新车型默认 **enrollment-only**：提特征追加 FAISS，不重训；指标下降超阈值才微调。

## 模型与指标

| 模型 | 产出 | 指标 |
|---|---|---|
| 朝向分类器 | runs/cls/orientation | front/rear/side 三类；test 87.3%（55 图，rear 召回 91.4%） |
| 部件检测器 | runs/detect/parts_v2 | 10 类版本 val mAP50=0.871；taillight 0.884 / bumper_light 0.930 / high_mount_stop 0.680（52 张 val，2026-10-29） |
| 尾灯嵌入网络 | runs/embedder/taillight | 19 类 / 512 维：val R@1=0.684、R@5=0.809（原图级切分；旧 0.731 为重复数据口径） |

> 部件检测器操作性复核（车辆裁剪图 + conf 0.20 + TTA + IoU 0.3）：42 张 val 车尾图 / 82 个主灯 GT，框级召回 91%（75/82）；bumper_light 91%（21/23）；high_mount_stop 50%（4/8）；40/42 至少检出 1 个主灯，2/42 完全无检测。

特征库:`data/features/taillight_index.faiss` + `taillight_meta.json`（19 系列 / 3460 条，2026-10-21 重建）。

**端到端真实基线**(854 图，`carident.pipeline.eval_recognize --exclude-splits train`，2026-09-02)：

| 指标 | 值 |
|---|---|
| top1 准确率 | **36.4%** (311/854) |
| 有尾灯时准确率 | **90.1%** (311/345) |
| 未识别尾灯率 | 59.6% (509/854) — 主瓶颈 |
| 误识别率 | 4.0% (34/854) |

> 旧口径 40.1% 含"检索到自己"的虚高（eval 图与建库 train 图重叠）；现已用 `manifest.json` 按原图排除 train 图。

**2026-10-21 重训后复测**（345 图，`--n 20`，同样排除 train 原图）：

| 指标 | 值 |
|---|---|
| top1 准确率 | **44.1%** (152/345) |
| 有尾灯时准确率 | **85.9%** (152/177) |
| 未识别尾灯率 | **48.7%** (168/345) |
| 误识别率 | **7.2%** (25/345) |

> 样本量 345 vs 854，不能直接对比；趋势是未识别率下降、误识别率上升，瓶颈仍是未识别尾灯（皮卡漏检 + 部件漏检）。

## 关键设计决策

- **部件检测器替代 HSV 红色分割**:HSV 尾灯定位在灭灯/红色干扰下不准,改用训练好的部件检测器(不依赖颜色,灭灯鲁棒)。
- **3 类车尾灯按物理位置，不按功能**:主灯（含后备箱盖内段）/保险杠灯/高位灯；刹车灯与示宽灯是同一颗灯，静态图无法可靠区分功能。
- **ArcFace 度量学习(非三元组)**:小数据下收敛更稳、无需难样本挖掘。
- **只尾灯识别**:检测到车尾灯才检索尾灯库,检测不到输出"未识别到车尾灯"。
- **统一库 + lit_status 过滤**:亮/灭灯样本共库,检索时按查询状态过滤。
- **嵌入维度可配置**:`--dim 64/128/256/512`，从 checkpoint 自动推断；非 512 维只加载 backbone。
- **原图级切分**:同一原图的所有裁剪只进一个 split，避免 val R@1 虚高。
- **新车型默认 enrollment-only**:先提特征追加 FAISS，不重训；指标下降超阈值才微调。

## 数据局限

- 旧库为 VMMRdb 全量(9170 车型目录)中的 **19 系列**子集(`train_series.json`,每类 ≤200 图)。
- 新数据集 `E:\数据集\sina_rear`:3756 系列 / 30,176 张。**爬虫 manifest 的 view 标签不可信**(会把内饰里的背景车判成 rear);流水线默认逐张复检,并加“车辆框 ≥3% 图面积 + 只取主车”门槛。当前试点 400 系列 / 2,928 张真实 rear 图,标注进行中。
- **未识别尾灯率是主瓶颈**(旧基线 59.6%),两个来源:
  - **车辆检测漏皮卡**:COCO 预训练的 yolov8s 不认识老款皮卡,silverado/f150 评估时 0/12、0/18(车辆阶段就漏检,加 truck 类无效,需微调车辆检测器)。
  - **部件检测器漏尾灯**:只标注训练了 acura/audi/bmw/bentley,未标注车型漏检 68-75%(如 prius 44/50)。
- 库内亮灯样本极少(9/3460),亮/灭状态过滤实际无区分度。
- 库外图置信度低(合理,不匹配);老年份样本少的车型易被相似车型以微弱优势抢走 top1。

## 后续优化

- **微调车辆检测器救皮卡漏检**(对未识别率贡献最大的单点)。
- 补标漏检车型尾灯框(prius/ford_mustang 等)→ 重训部件检测器。
- 用新标注重训 **10 类部件检测器**(3 类车尾灯)。
- 维度扫描 64/128/256/512 + 材料(仅主灯/全部 3 类) + 透视增强消融。
- 评估 enrollment-only vs 增量微调，扩到 `sina_rear` 全量(约 1300+ 达标系列)。
- 置信度改 margin 标定/拒识(top1 与次类别差距过小判"未知")。
- 视频流识别(Phase 4 扩展)。

## 文档

- [需求分析.md](docs/需求分析.md) — 完整需求与架构
- [原理.md](docs/原理.md) — 检测原理(部件检测器定位尾灯)
- [朝向识别-技术设计.md](docs/朝向识别-技术设计.md)
- [特征提取网络-技术设计.md](docs/特征提取网络-技术设计.md)
- [交互式标注工具-技术设计.md](docs/交互式标注工具-技术设计.md)
- [部件识别-技术设计.md](docs/部件识别-技术设计.md) - 10 类部件检测器（3 类车尾灯）
- [尾灯定位-技术设计.md](docs/尾灯定位-技术设计.md) - 部件检测器定位 3 类车尾灯 + 亮灭判定
- [识别程序-技术设计.md](docs/识别程序-技术设计.md) - 只尾灯识别 + 可视化（recognize.py）
- [数据标注规范.md](docs/数据标注规范.md) - 10 类部件/3 类尾灯规则/数据组织/划分
- [更新日志.md](docs/更新日志.md) - 按日期的变更记录
- [低维尾灯嵌入调参与蒸馏-实施计划.md](docs/实施计划/低维尾灯嵌入调参与蒸馏-实施计划.md) - 当前计划（本地工作文档，gitignore）
- [新车型尾灯识别升级-实施计划.md](docs/实施计划/已实施/新车型尾灯识别升级-实施计划.md) - 已实施归档（本地工作文档，gitignore）
