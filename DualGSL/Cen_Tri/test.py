from Center import Global_CenterLoss
import torch
import torch.nn as nn


loss = Global_CenterLoss(2, 2, False)

emd = nn.Embedding(2, 2)

x = torch.randn((2, 2))

global_x = emd(torch.tensor([0, 1]))

labels = torch.tensor([0, 1])


l = loss(x, global_x, labels)


