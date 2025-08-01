from scipy.io import loadmat
import numpy as np

# 载入生成结果
res = loadmat('/home/lr/Desktop/workspace/DiffusionPDE/darcy_results.mat')
a_pred, u_pred = res['a'], res['u']

# 载入真值数据
data = loadmat('/home/lr/Desktop/workspace/DiffusionPDE/dataset_generation/testing/testing/darcy.mat')
offset = 1001
a_gt = data['thresh_a_data'][offset, :, :]
u_gt = data['thresh_p_data'][offset, :, :]

# 二值化 a
a_pred_bin = (a_pred >= 7.5).astype(int)
a_gt_bin   = (a_gt   >= 7.5).astype(int)

error_rate_a    = np.mean(a_pred_bin != a_gt_bin)
relative_error_u = np.linalg.norm(u_pred - u_gt) / np.linalg.norm(u_gt)

print("Error rate of a:", error_rate_a)
print("Relative error of u:", relative_error_u)