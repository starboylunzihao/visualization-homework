"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # 自定义背景颜色。为了和散点形成对比，选用柔和的马卡龙色系（浅蓝、浅橙、浅绿）。
    # 使用 ListedColormap 将这些 Hex 色码打包成一个颜色映射表。
    bg_colors = ['#dce8f5', '#fce4d6', '#d9ead3']
    bg_cmap = mcolors.ListedColormap(bg_colors)

    # 绘制决策边界色块。
    # levels=[-0.5, 0.5, 1.5, 2.5] 确保了 3 个类别（0,1,2）严格被划分在三个区间内。
    # 添加 alpha=0.4 增加透明度，让背景色不至于太刺眼，能够更好地衬托出散点。
    ax.contourf(xx, yy, region, cmap=bg_cmap, levels=[-0.5, 0.5, 1.5, 2.5])

    # 绘制真实数据散点。
    # 为了图例 (legend) 能够正确识别，我们需要分三次画，每次单独打上 label。
    # X[y == 0, 0] 是一种布尔索引技巧，精准过滤出属于 setosa 的花瓣长和宽。
    # edgecolor='k' 加黑色描边，linewidths=0.5 让黑边更细腻，增加立体感。
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c='#1f77b4', edgecolor='k', linewidths=0.5, s=40, label='setosa')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c='#ff7f0e', edgecolor='k', s=40, linewidths=0.5, label='versicolor')
    ax.scatter(X[y == 2, 0], X[y == 2, 1], c='#2ca02c', edgecolor='k', s=40, linewidths=0.5, label='virginica')
    
    # 添加图例。loc='upper left' 放在左上角空白处，framealpha=0.9 让图例框稍微透明一点。
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)

    # 设置坐标轴标签和标题。为了贴合学术报告，统一使用 serif (衬线体) 字体。
    ax.set_xlabel('Petal length (cm)', fontsize=14, fontname="serif")
    ax.set_ylabel('Petal width (cm)', fontsize=14, fontname="serif")
    ax.set_title('Predicted regions and observed species', fontsize=20, fontname="serif")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    # 遍历三个类别（0:setosa, 1:versicolor, 2:virginica）
    for i in range(3):
        ax = axes[i]

        # 从形状为 (120, 160, 3) 的三维概率数组中，切出当前类别的概率平面。
        p_map = probabilities[:, :, i]

        # 画概率热力图。
        # 关键点：必须固定 vmin=0, vmax=1，保证三张图的颜色标尺完全一致，这样才能直观对比。
        # levels=10 使颜色过渡更平滑。viridis 对色弱人群友好且打印清晰。
        im = ax.contourf(xx, yy, p_map, cmap='viridis', vmin=0, vmax=1, levels=10)
        cbar = plt.colorbar(im, ax=ax)

        # 添加颜色条，并为其设置标签。
        cbar.set_label('Predicted probability', fontsize=14, fontname="serif")

        # 动态设置标题
        ax.set_title(f'P({class_names[i]})', fontsize=20, fontname="serif")
        ax.set_xlabel('Petal length (cm)', fontsize=14, fontname="serif")
        ax.set_ylabel('Petal width (cm)', fontsize=14, fontname="serif")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # 提取模型参数。
    # model.coef_ 包含了 3 个特征（x2, x3, x4）的权重，model.intercept_ 是偏置 b。
    # 因为是二分类且提取了 3 个特征，coef_[0] 取出的就是 [w2, w3, w4]。
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    
    # 生成 x2 和 x3 的网格。
    # 为了让平面能完全覆盖真实数据的范围，我们基于 X 的最小值和最大值向外扩展 0.5。
    # np.linspace 生成 20 个点，保证画出来的面足够平滑。
    x2_min, x2_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x3_min, x3_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    x2_grid, x3_grid = np.meshgrid(np.linspace(x2_min, x2_max, 20),np.linspace(x3_min, x3_max, 20))
    
    # 解方程。核心数学转换！
    # 根据 w2*x2 + w3*x3 + w4*x4 + b = 0，求出对应的 x4。
    # 注意：main.py 里训练 model3 时没有做标准化，直接用原始厘米数据，所以这里直接代入计算。
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    
    # 画出 3D 平面。
    # alpha=0.3 让平面变成半透明，这样不会遮挡住后面的散点。
    # color='gray' 使用中性的灰色，以突出红绿两类数据点。
    # edgecolor='none' 去掉网格表面多余的线条，让平面看起来更干净。
    ax.plot_surface(x2_grid, x3_grid, x4_grid, alpha=0.3, color='gray', edgecolor='none')
    
    # 绘制真实的散点数据。
    # 为了与 Task 1 的颜色保持一致，并防止图例 (Legend) 混乱，采用分类绘制。
    # X[y==1, :] 代表提取出标签为 1 的 Versicolor 数据，0、1、2 分别对应 x2, x3, x4 轴。
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='#ff7f0e', edgecolor='k', linewidths=0.5, s=50, label='versicolor')
    ax.scatter(X[y == 2, 0], X[y == 2, 1], X[y == 2, 2], c='#2ca02c', edgecolor='k', linewidths=0.5, s=50, label='virginica')
    
    # 添加图例。放在左上角，并保持和 Task 1 相同的透明度。
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)
    
    # 设置 3D 坐标轴标签和标题。
    ax.set_xlabel('Sepal width (x2) (cm)', fontsize=14, fontname="serif")
    ax.set_ylabel('Petal length (x3) (cm)', fontsize=14, fontname="serif")
    ax.set_zlabel('Petal width (x4) (cm)', fontsize=14, fontname="serif")
    ax.set_title('3D Decision Boundary (P=0.5)', fontsize=20, fontname="serif")
    

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    # 生成 3D 探针网格。
    # 根据 PDF 建议，使用 11 x 15 x 11 的分辨率（花瓣长度范围大，所以中间维度取 15）。
    # 为了让探针覆盖全图，我们在数据的最大/最小值基础上稍微向外扩展一点。
    x2_vals = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 11)
    x3_vals = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 15)
    x4_vals = np.linspace(X[:, 2].min() - 0.2, X[:, 2].max() + 0.2, 11)
    
    # 生成 3D 网格矩阵
    x2_grid, x3_grid, x4_grid = np.meshgrid(x2_vals, x3_vals, x4_vals)
    
    # 将 3D 网格展平并组合成 (N, 3) 形状的探针数组，用于输入模型。
    # 展平后，N = 11 * 15 * 11 = 1815 个探针。
    probes = np.c_[x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel()]
    
    # 计算概率。
    # p 的形状为 (1815, 2)。
    # PDF 强调：model.classes_ 是 [1, 2] (versicolor, virginica)。
    # 所以 p[:, 0] 是 versicolor 的概率，p[:, 1] 是 virginica 的概率。
    p = model.predict_proba(probes)
    p_virginica = p[:, 1] 
    
    # 画出概率“探针”。
    # 使用 s=15 和 alpha=0.2 让探针变成半透明的小点，营造出“云雾”的效果。
    # c=p_virginica 根据概率着色，cmap='viridis' 从紫到黄渐变。
    # vmin=0, vmax=1 强制固定色阶，确保颜色条能准确反映绝对概率。
    sc = ax.scatter(x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel(), c=p_virginica, cmap='viridis', vmin=0, vmax=1, s=15, alpha=0.2, marker='o')
    
    # 叠加真实测量的花朵数据。
    # 为了和探针区分，真实数据点需要更大、不透明、带黑边，并且加上 label。
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='#ff7f0e', edgecolor='k', linewidths=0.5, s=50, label='versicolor')
    ax.scatter(X[y == 2, 0], X[y == 2, 1], X[y == 2, 2], c='#2ca02c', edgecolor='k', linewidths=0.5, s=50, label='virginica')
    
    # 添加颜色条、图例和坐标轴标签。
    cbar = plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('P(virginica) at probe', fontsize=12, fontname="serif")
    
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)
    
    ax.set_xlabel('Sepal width (x2) (cm)', fontsize=14, fontname="serif")
    ax.set_ylabel('Petal length (x3) (cm)', fontsize=14, fontname="serif")
    ax.set_zlabel('Petal width (x4) (cm)', fontsize=14, fontname="serif")
    ax.set_title('3D Probability Space P(virginica)', fontsize=20, fontname="serif")
    

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    # 提取保存的权重矩阵 W 和偏置项 b
    W = state['weights']  # 形状: (2, 3)
    b = state['biases']   # 形状: (3,)
    
    # 计算线性分数 (Logits)
    # grid 是已经标准化过的输入坐标 (N, 2)
    logits = np.dot(grid, W) + b
    
    # 找出概率最大的类别索引，并重塑为 2D 网格，用于画等高线
    region = np.argmax(logits, axis=1).reshape(shape)
    
    # 绘制背景色块（沿用 Task 1 的马卡龙配色）
    bg_colors = ['#dce8f5', '#fce4d6', '#d9ead3']
    bg_cmap = mcolors.ListedColormap(bg_colors)
    xx = np.linspace(0.6, 7.3, shape[1])
    yy = np.linspace(-0.1, 2.8, shape[0])
    ax.contourf(xx, yy, region, cmap=bg_cmap, levels=[-0.5, 0.5, 1.5, 2.5])
    
    # 绘制散点（沿用 Task 1 的深色散点和黑边）
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c='#1f77b4', edgecolor='k', linewidths=0.5, s=40)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c='#ff7f0e', edgecolor='k', linewidths=0.5, s=40)
    ax.scatter(X[y == 2, 0], X[y == 2, 1], c='#2ca02c', edgecolor='k', linewidths=0.5, s=40)
    
    # 设置坐标轴
    ax.set_xlabel('Petal length (cm)', fontsize=12, fontname="serif")
    ax.set_ylabel('Petal width (cm)', fontsize=12, fontname="serif")
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)