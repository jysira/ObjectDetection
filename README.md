# PCB 项目运行索引

用框定位六类缺陷，分别检查漏检、错类与位置误差。

## 从这里开始

优先阅读 [scripts/train.py](scripts/train.py)。在本项目根目录运行以下检查。

```powershell
python scripts/inspect_dataset.py --data configs/PCB_defect.yaml
```

1. 先抽查图像与标签的相对路径，再统计类别和归一化框大小。
2. 固定划分比较原图与 CLAHE，训练、验证和测试使用对应预处理。
3. 在相同输入和设备上比较导出前后精度与预热后延迟。


**环境与边界**　使用 industrial_vision。先运行 python scripts/preprocess.py --output data/pcb_detection_clahe --method clahe 生成增强配置，再使用默认训练参数。仅用原图时显式传 --data configs/PCB_defect.yaml 并另设 --name。

推理时用 --source 指定输入，可用 --no-save 关闭保存。错误分析默认 --imgsz 1024，复查旧实验时显式指定当时使用的尺寸。增强配置缺失时请先生成，勿混用原图与增强权重。

## 源码导航

| 文件 | 阅读重点 |
|---|---|
| [analyze_dataset.py](scripts/analyze_dataset.py) | 汇总类别与框尺度，判断小目标和分布偏差 |
| [benchmark.py](scripts/benchmark.py) | 预热后重复推理，减少首次加载对耗时统计的影响 |
| [common.py](scripts/common.py) | 从配置解析数据根目录和类别，避免脚本各自猜测标签路径 |
| [error_analysis.py](scripts/error_analysis.py) | 匹配预测框和真值，统计同类匹配后的漏检与误报 |
| [evaluate.py](scripts/evaluate.py) | 根据指定划分核对模型输出，确保不同实验使用同一参考 |
| [export_engine.py](scripts/export_engine.py) | 导出 TensorRT 引擎，INT8 校准只使用训练图 |
| [export_onnx.py](scripts/export_onnx.py) | 导出 ONNX 计算图，便于跨推理后端验证 |
| [infer.py](scripts/infer.py) | 对输入图像预测并检查结果，确认模型与数据域一致 |
| [inspect_dataset.py](scripts/inspect_dataset.py) | 核对各划分图像与标签，提前发现文件缺失 |
| [preprocess.py](scripts/preprocess.py) | 生成独立预处理副本，保持原始标注坐标不变 |
| [train.py](scripts/train.py) | 训练 PCB 检测器，固定随机种子以方便对照 |
| [__init__.py](src/__init__.py) | 标识 PCB 工具包，实际实现见同目录模块 |
| [attention.py](src/attention.py) | 对通道或空间响应加权，突出有用特征 |
| [data.py](src/data.py) | 将图像与变长目标列表配对，避免批处理时丢框 |
| [preprocessing.py](src/preprocessing.py) | 按方法选择滤波与增强，比较噪声和细节保留 |
| [segmentation.py](src/segmentation.py) | 从 COCO 标注构造语义图，供独立数据管线使用 |

## 三阶段复现

从当前项目根目录运行 Python 命令，使用 industrial_vision 环境。

1. **核对数据。** 原始数据位于 `data/images` 和 `data/labels`，先检查 `configs/PCB_defect.yaml` 的路径和类别，再抽查小缺陷框与空标签。需复现 CLAHE 时运行 `python scripts/preprocess.py --data configs/PCB_defect.yaml --output data/pcb_detection_clahe --method clahe`。当前目录未发现已生成的 CLAHE 数据集。
2. **训练与测试。** 原图基线运行 `python scripts/train.py --data configs/PCB_defect.yaml`。用 `python scripts/evaluate.py --weights <best.pt> --data configs/PCB_defect.yaml --split test` 评估，把占位符换成实际权重。增强实验的权重和数据配置应配套。记录 Precision、Recall、mAP50 和 mAP50–95。
3. **误差与部署。** 用 `scripts/error_analysis.py` 排查漏检和误报，用 `scripts/export_onnx.py`、`scripts/export_engine.py` 导出，用 `scripts/benchmark.py` 比对。先运行各脚本的 `--help` 确认参数。记录同环境下的延迟与测试精度。

下面的历史索引保留了迁移前后的命令。当前检测项目以本节的路径为准，语义分割的命令见相邻项目 README。


在项目根目录激活 `industrial_vision` 环境后执行下面的命令。

| 用途 | 数据配置 | 保留结果 |
|---|---|---|
| 六类目标检测 | `data/pcb_detection_clahe/dataset.yaml` | `runs/01_detection/training/PCB_defect_clahe` |
| 六类语义分割原图基线 | `data/pcb_semantic_merged_grouped/dataset.yaml` | `runs/02_segmentation/merged/pcb` |
| 六类语义分割 CLAHE | `data/pcb_semantic_merged_clahe/dataset.yaml` | `runs/02_segmentation/clahe/pcb` |
| 原图分割验证与测试 | 同原图基线 | `runs/semantic_merged_eval` |
| 分割 ONNX 实际图片验证 | CLAHE 测试图 | `runs/04_deployment/verification/semantic_onnx` |

`data/images` 与 `data/labels` 是检测原始数据。`data/pcb_reviewed_300`、`semantic_pcb/dataset` 和 `semantic_final/dataset` 是合并分割数据的来源。检测 `.pt`、`.onnx` 和 TensorRT 引擎保存在对应检测运行的 `weights` 下。分割 ONNX 位于 `runs/02_segmentation/clahe/pcb/weights/best.onnx`。

```cmd
conda activate industrial_vision
python scripts/train.py --data data/pcb_detection_clahe/dataset.yaml
python scripts/evaluate.py --split test
python scripts/yolo_semantic.py train
python scripts/train_semantic_clahe.py
python scripts/yolo_semantic.py val --model runs/02_segmentation/merged/pcb/weights/best.pt --split test
python scripts/yolo_semantic.py val --model runs/02_segmentation/clahe/pcb/weights/best.pt --data data/pcb_semantic_merged_clahe/dataset.yaml --split test
```

导出分割 TensorRT FP16 时使用当前 GPU 环境构建引擎。

```cmd
yolo semantic export model=runs/02_segmentation/clahe/pcb/weights/best.pt format=engine quantize=16 imgsz=640 batch=1 device=0
```

历史 `args.yaml` 用于追溯原始运行，可能仍记录整理前的路径。旧实验目录从工作目录移入 Windows 回收站。
