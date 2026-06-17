import torch
from simLoss import MultiviewSINCERELoss

x = torch.randn((5, 3))
x1 = torch.randn((5, 3))
x = x.unsqueeze(1)
x1 = x1.unsqueeze(1)
x_res = torch.cat((x, x1), 1)
labels = torch.LongTensor([1, 0, 1, 2, 0])

sim = MultiviewSINCERELoss()
loss = sim(x_res, labels)
print(loss)
