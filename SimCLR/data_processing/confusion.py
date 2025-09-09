import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 原始混淆矩阵数据
# confusion_matrix = np.array([
#       [ 73, 190,  62],
#        [ 37, 307,   5],
#        [  5,  81, 239]
# ], dtype=np.float64)

# 计算每行的总和，用于归一化
# row_sums = confusion_matrix.sum(axis=1, keepdims=True)
# normalized_matrix = confusion_matrix / row_sums

# 归一化混淆矩阵数据
normalized_matrix = np.array([
      [1, 0.0, 0.0],
      [0.07, 0.85, 0.07],
      [0.02, 0.00, 0.98]     
])

# 绘制归一化混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="Blues", cbar=True, square=True,
            xticklabels=["Hhigh Knee", "Reverse Lunge", "Sidetoside"], 
            yticklabels=["High Knee", "Reverse Lunge", "Sidetoside"],
            annot_kws={"size": 24})
plt.title("Normalized Confusion Matrix", fontsize=16)
plt.xlabel("Predicted Label", fontsize=14)
plt.ylabel("True Label", fontsize=14)
plt.xticks(fontsize=14, rotation=0)  # ✅ 增大 x 轴标签字体大小
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()
