# Project 2: Classifier Visualization
本项目使用 Matplotlib 和 Scikit-learn 实现了对鸢尾花（Iris）数据集分类器的可视化，包含 2D 决策边界、3D 概率空间以及模型学习过程的回放扩展。

## 运行环境
- Python 3.9 或更高版本
- 需要依赖库: `numpy`, `matplotlib`, `scikit-learn`, `Pillow`

## 安装依赖
在终端中运行：
```bash
pip install -r requirements.txt
```

## 运行与测试
所有命令均需在当前项目文件夹 (project2-visualization-student) 下运行：
1.运行主流程，验证并生成任务 1、2、3 的图表（预期终端输出 Unfinished plotting calls: 0）：
```bash
python main.py --completed
```

2.运行扩展脚本，生成任务 4（模型学习回放）的图表：
```bash
python run_Task4.py
```
## 查看结果（所有的图像均保存在 outputs/ 文件夹中）：

任务 1: logistic_regions.png, logistic_probabilities.png, forest_regions.png, forest_probabilities.png

任务 2: boundary_3d.png

任务 3: probability_3d.png

任务 4 (扩展): extension_learning_replay.png