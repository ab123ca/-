import argparse

import torch
import torch.optim as optim
import random
import numpy as np
from torch_geometric.data import Data
from src.utils_my import *
from Module import *
from torch_geometric.utils import dense_to_sparse, to_dense_adj
import os
import glob
from simloss.simLoss import SINCERELoss
from Cen_Tri.Center import CenterLoss, Global_CenterLoss
from tensorboardX import SummaryWriter
from scipy import sparse

# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
parser.add_argument('--fastmode', action='store_true', default=False, help='Validate during training pass.')
parser.add_argument('--sparse', action='store_true', default=False, help='GAT with sparse version or not.')
parser.add_argument('--seed', type=int, default=3000, help='Random seed.')
parser.add_argument('--epochs', type=int, default=20000, help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.005, help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden_dim', type=int, default=512, help='Number of hidden units.')
parser.add_argument('--nb_heads', type=int, default=8, help='Number of head attentions.')
parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate (1 - keep probability).')
parser.add_argument('--alpha', type=float, default=0.3, help='Alpha for the leaky_relu.')
parser.add_argument('--patience', type=int, default=100, help='Patience')
parser.add_argument('--topk', type=int, default=200, help='k')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)

# 加载数据集
# _, YanLabel = read_data('../')
# YanFeature = read_x_pac('../')

# edge_index = torch.LongTensor(get_bestK_Edge_index("../"))

# features, labels, idx_train, idx_test = loadMyData(YanFeature, YanLabel)
features_train = np.load("train.npy")
features_test = np.load("test.npy")
label_train = np.load("train_label.npy")
label_test = np.load("new_test_labels.npy")

idx_train = torch.zeros(features_train.shape[0], dtype=torch.bool)
idx_test = torch.ones(features_test.shape[0], dtype=torch.bool)
idx_test = torch.cat((idx_train, idx_test), dim=0)

features = np.concatenate((features_train, features_test), axis=0)
labels = np.concatenate((label_train, label_test), axis=0)


features = torch.tensor(features.tolist(), dtype=torch.float32)
labels = torch.tensor(labels.tolist(), dtype=torch.float32)
# features = torch.from_numpy(features.tolist())
# labels = torch.from_numpy(labels.tolist())

args.sim_head = 2
args.node_num = features.shape[0]
args.features_dim = features.shape[1]
args.class_num = 18
# adj = to_dense_adj(edge_index)[0]
adj = sparse.load_npz("e_knn.npz")
# adj = adj.tocoo()
#
# adj = torch.tensor(
#     [adj.row, adj.col],
#     dtype=torch.long
# )
# adj = adj.to_dense()
adj = torch.tensor(adj.toarray(), dtype=torch.float32)
print(adj.shape)
# loading model
# model = GCN_NET(features.shape[1], args.hidden, int(labels.max()) + 1, args.dropout)
model = GSL_Model(args)
model.load_state_dict(torch.load('acc=0.93.pkl'))

idx_train_ = torch.ones(features_train.shape[0], dtype=torch.bool)
idx_test_ = torch.zeros(features_test.shape[0], dtype=torch.bool)
idx_train = torch.cat((idx_train_, idx_test_), dim=0)

idx_train_ = torch.zeros(features_train.shape[0], dtype=torch.bool)
idx_test_ = torch.ones(features_test.shape[0], dtype=torch.bool)
idx_test = torch.cat((idx_train_, idx_test_), dim=0)


if args.cuda:
    features = features.cuda()
    labels = labels.cuda()
    idx_train = idx_train.cuda()
    # idx_test = idx_test.cuda()
    adj = adj.cuda()
    model.cuda()

# model.eval()

output, z, z_c, new_adj, new_adj_c = model(features, adj, labels, idx_train)

output = output[:-args.class_num]

acc_train = accuracy(output[idx_test], labels[idx_test])

print(acc_train)