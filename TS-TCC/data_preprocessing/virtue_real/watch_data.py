import torch

data = torch.load(r'D:\graduate\IMU_test\TS-TCC\data\HAR\train.pt')
print(data['samples'].shape)

# data = torch.load(r'D:\graduate\IMU_test\TS-TCC\data\epilepsy\test.pt')
# print(data['samples'].shape)
#
# data = torch.load(r'D:\graduate\IMU_test\TS-TCC\data\virtue_real\train.pt')
# print(data['samples'].shape)