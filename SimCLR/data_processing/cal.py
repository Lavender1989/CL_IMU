import numpy as np

# TS-TCC(V,V') 
# real-1
# data = [0.3291, 0.3698, 0.3480, 0.4220, 0.3858]
# data = [0.3698, 0.4220, 0.3858]
#real-2
# data = [0.3765, 0.3249, 0.3431, 0.4258, 0.3522]
#real-5
# data = [0.3976, 0.4076, 0.3973, 0.4079, 0.3579]
# data = [0.3976, 0.4076, 0.3973, 0.4079]
#real-10
# data = [0.4642, 0.4805, 0.5397, 0.5013, 0.4876]
# data = [ 0.5397, 0.5013, 0.4876]
#real-25
# data = [0.5990, 0.7624, 0.7448, 0.7350, 0.6048]
# data = [0.7624, 0.7448, 0.7350]

#real-50
# data = [0.7292, 0.7705, 0.7827, 0.8207, 0.7589]
# data = [0.7705, 0.7827, 0.8207]

#real-100
# data = [0.9297, 0.9276, 0.9336, 0.9648, 0.7424]
# data = [0.9297, 0.9276, 0.9336, 0.9648]


# TS-TCC(V)
#real-1
# data = [0.3291,  0.3416, 0.3239, 0.3299, 0.3817, 0.2999, 0.4095, 0.2977]
# data = [0.3291,  0.3416, 0.3239, 0.3299]

#real-2
# data = [0.4813,  0.4141, 0.5137, .5043, 0.4030, 0.4698, 0.4518, 0.5154]
# data = [0.4813,  0.4141, 0.5137, .5043, 0.4030, 0.4698, 0.4518, 0.5154]


#real-5
# data = [0.4311, 0.4590, 0.5121, 0.4096, 0.4135, 0.4055, 0.4292]
# data = [0.4096, 0.4135, 0.4055, 0.4292]


#real-10
# data = [0.5508, 0.5482, 0.5234, 0.5280, 0.5599, 0.4948, 0.5501, 0.5501, 0.5215]
# data = [0.5234, 0.5280, 0.4948, 0.5215]

#real-25
# data = [0.5931, 0.6862, 0.6296, 0.6315, 0.6217, 0.6178]
# data = [0.6296, 0.6315, 0.6217, 0.6178]

#real-50
# data = [0.8244, 0.8099, 0.7102, 0.7042, 0.7076, 0.6626]
# data = [ 0.7102, 0.7042, 0.7076]


#real-100
# data = [0.8984, 0.9414, 0.9336, 0.9102, 0.8633, 0.8281, 0.8359, 0.9688]
# data = [0.8984, 0.9336, 0.9102, 0.9414]

# SimCLR(V)
#real-1
# data = [0.5588, 0.5523, 0.2138, 0.5481, 0.4793, 0.2159]
# data = [0.5588, 0.5523,  0.5481, 0.4793]


#real-2
# data = [0.5502, 0.2461, 0.5616, 0.5683, 0.5139, 0.5481]
#real-5
# data = [0.5581, 0.2149, 0.2308, 0.4186, 0.5610, 0.5004]
# data = [0.5581, 0.5610, 0.5004]

#real-10
# data = [0.5567, 0.5661, 0.5903, 0.3496, 0.5590, 0.4186, 0.4509]
# data = [0.5567, 0.5661, 0.5903, 0.5590]
#real-25
# data = [0.5531, 0.5572, 0.5916, 0.2341, 0.5048, 0.5699]
# data = [ 0.5572, 0.5916, 0.5699]

#real-50
# data = [0.5655, 0.5550, 0.4013, 0.6197, 0.5820, 0.6483]
# data = [0.6197, 0.5820, 0.6483]

#real-100
# data = [0.7265, 0.6028, 0.6406, 0.6259, 0.6174, 0.6489]
# data = [0.7265,0.6406, 0.6489]

# SimCLR(V,V')
#real-1
# data = [0.6160, 0.6776, 0.4529, 0.4529, 0.7825, 0.7930, 0.5277, 0.4720, 0.7184]
# data = [0.6160, 0.6776,  0.5727]

#real-2
# data = [0.4446, 0.7373, 0.3794]
#real-5
# data = [0.4836, 0.6175, 0.6028, 0.6028, 0.7230, 0.6829, 0.7887, 0.6456]
# data = [ 0.7230, 0.6829, 0.6456]


#real-10
# data = [0.6739, 0.5921, 0.6545, 0.6545, 0.8032, 0.8032, 0.8446]
# data = [0.8032, 0.8032, 0.8446]

#real-25    
# data = [0.8637, 0.7984, 0.8371, 0.8101, 0.8854]
# data = [0.8637, 0.8371, 0.8854]
#real-50   
# data = [0.8984, 0.8569, 0.9055, 0.9055, 0.9327, 0.8682, 0.8856, 0.8951, 0.8810]
# data = [0.8984, 0.9055, 0.9055, 0.8856, 0.8951, 0.8810]


#real-100
# data = [0.9189, 0.9200, 0.9327, 0.9232, 0.9232, 0.9189, 0.9250, 0.9114, 0.9139, 0.9171]
# data = [0.9189, 0.9200, 0.9327, 0.9232, 0.9232, 0.9189, 0.9250, 0.9114, 0.9139, 0.9171]


# mean = np.mean(data)
# std_dev = np.std(data)

# print(f"均值: {mean}")
# print(f"标准差: {std_dev}")


# 绘制曲线
# Re-importing libraries and re-defining the data after reset
import matplotlib.pyplot as plt
import numpy as np

# 数据
num_samples = np.array([1, 5, 10, 25, 50, 100])
simclr_v_acc = np.array([53.46, 53.98, 56.80, 57.29, 61.67, 67.2])
simclr_v_std = np.array([3.22, 2.79, 1.33, 1.42, 2.72, 3.87])
tstcc_v_acc = np.array([33.11, 41.44, 51.69, 62.51, 70.73, 92.09])
tstcc_v_std = np.array([0.64, 0.90, 1.30, 0.56, 0.24, 1.73])
tstcc_vv_acc = np.array([39.25, 40.26, 50.95, 74.74, 79.13, 93.89])
tstcc_vv_std = np.array([2.18, 0.51, 2.20, 1.13, 2.13, 1.51])
simclr_vv_acc = np.array([62.61, 68.33, 81.7, 86.2, 89.52, 92.04])
simclr_vv_std = np.array([4.3, 3.16, 1.95, 1.97, 0.92, 0.57])

# 画图
plt.figure(figsize=(14, 10))
plt.plot(num_samples, simclr_v_acc, label='SimCLR (V)', color='red', lw=3)
plt.fill_between(num_samples, simclr_v_acc - simclr_v_std, simclr_v_acc + simclr_v_std, color='red', alpha=0.2)

plt.plot(num_samples, tstcc_v_acc, label='TS-TCC (V)', color='blue', lw=3)
plt.fill_between(num_samples, tstcc_v_acc - tstcc_v_std, tstcc_v_acc + tstcc_v_std, color='blue', alpha=0.2)

plt.plot(num_samples, tstcc_vv_acc, label='TS-TCC (V+V\')', color='green', lw=3)
plt.fill_between(num_samples, tstcc_vv_acc - tstcc_vv_std, tstcc_vv_acc + tstcc_vv_std, color='green', alpha=0.2)

plt.plot(num_samples, simclr_vv_acc, label='SimCLR (V+V\')', color='purple', lw=3)
plt.fill_between(num_samples, simclr_vv_acc - simclr_vv_std, simclr_vv_acc + simclr_vv_std, color='purple', alpha=0.2)

# 美化
plt.title("Fine-tuning Accuracy vs. Number of Samples", fontsize=22, fontweight='bold')
plt.xlabel("Number of Samples per Class", fontsize=18, fontweight='bold')
plt.ylabel("Accuracy (%)", fontsize=18, fontweight='bold')
plt.xticks(num_samples, fontsize=18)
plt.yticks(fontsize=18)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc="lower right", fontsize=18)
plt.tight_layout(pad=2.0)

plt.show()
