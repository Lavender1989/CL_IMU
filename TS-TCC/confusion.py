# 查看混淆矩阵
import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

save_path = r'experiments_logs\simclr_pretrain\AMASS2\train_linear_seed_3\AMASS2_train_linear_seed_3_confusion_matrix.torch'

data = torch.load(save_path)
print(data)


row_sums = data.sum(axis=1, keepdims=True)
normalized_matrix = data / row_sums

# 绘制归一化混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(normalized_matrix, annot=True, fmt=".2f", cmap="Blues", cbar=True, square=True,
            xticklabels=['ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside'], 
            yticklabels=['ankle', 'highKnee', 'Kneekick', 'reverseLunge', 'sidetoside'])
plt.title("Normalized Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()