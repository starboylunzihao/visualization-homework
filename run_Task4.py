import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tasks import draw_frame

# 准备基础数据和网格
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])

# 生成网格 (120 x 160)
xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
grid = np.c_[xx.ravel(), yy.ravel()]
# 必须对网格进行标准化，因为保存的权重是基于标准化数据训练的
grid_scaled = scaler.transform(grid)

# 加载保存的状态
data = np.load('data/learning_states.npz')
weights = data['weights']  # (301, 2, 3)
biases = data['biases']    # (301, 3)

# 选择要展示的 Epoch
epochs_to_plot = [0, 15, 300]

# 开始绘图 (1行3列)
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")

for i, epoch in enumerate(epochs_to_plot):
    ax = axes[i]
    
    # 提取对应 epoch 的参数
    state = {
        'weights': weights[epoch],
        'biases': biases[epoch]
    }
    
    # 调用draw_frame
    draw_frame(ax, state, grid_scaled, xx.shape, X, y)
    
    ax.set_title(f'Epoch {epoch}', fontsize=16, fontname="serif")

# 保存图片
plt.savefig('outputs/extension_learning_replay.png', dpi=160)
print("Saved outputs/extension_learning_replay.png!")