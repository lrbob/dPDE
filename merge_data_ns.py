import os
import numpy as np
import scipy.io as sio

input_dir = "/home/lr/Desktop/workspace/DiffusionPDE/dataset_generation/testing/testing/"
output_dir = "/home/lr/Desktop/workspace/DiffusionPDE/data/testing/NS-NonBounded-merged"
os.makedirs(output_dir, exist_ok=True)

# 遍历所有 .mat 文件
for filename in os.listdir(input_dir):
    if not filename.endswith(".mat"):
        continue
    # data = sio.loadmat(os.path.join(input_dir, filename))
    data = sio.loadmat("/home/lr/Desktop/workspace/DiffusionPDE/dataset_generation/testing/testing/ns-nonbounded.mat")
    a_data = data["a"]      # 形状 [N, H, W]
    u_data = data["u"]      # 形状 [N, H, W, T]

    for i in range(a_data.shape[0]):
        a = a_data[i]
        # 这里仅取最终时刻 T-1 的涡度作为目标，也可改为完整时间序列
        u_final = u_data[i, :, :, -1]

        # 将数据缩放到 (-1, 1) 区间。缩放系数需参照论文或生成代码。
        # 举例：x_scaled = x / 1.6
        a_scaled = a / 1.6
        u_scaled = u_final / 1.6

        combined = np.stack((a_scaled, u_scaled), axis=-1)
        assert combined.shape == (128, 128, 2)
        np.save(os.path.join(output_dir, f"merge_{filename[:-4]}_{i}.npy"), combined)
