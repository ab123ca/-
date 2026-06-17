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
label_test = np.load("test_labels.npy")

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
optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

idx_train = torch.ones(args.node_num, dtype=torch.bool)

# loss Pa


loss_fun = torch.nn.CrossEntropyLoss()
# sincere Loss
sim_loss = SINCERELoss()
# center loss
cen_loss = Global_CenterLoss(args.class_num, args.hidden_dim)

if args.cuda:
    features = features.cuda()
    labels = labels.cuda()
    idx_train = idx_train.cuda()
    # idx_test = idx_test.cuda()
    adj = adj.cuda()
    model.cuda()

def simple_contrastive_loss(z_p, z_c, temperature=0.5):
    z_p = F.normalize(z_p, dim=1)
    z_c = F.normalize(z_c, dim=1)

    sim = torch.matmul(z_p, z_c.T) / temperature  # [N, N]

    labels = torch.arange(z_p.size(0)).to(z_p.device)

    loss_p = F.cross_entropy(sim, labels)      # p → c
    loss_c = F.cross_entropy(sim.T, labels)    # c → p

    return (loss_p + loss_c) / 2

def train(epoch, labels, idx_train):
    model.train()
    optimizer.zero_grad()
    if args.node_num + args.class_num != labels.shape:
        # 添加新的标签和mask
        new_labels = torch.tensor((range(0, args.class_num)), dtype=torch.float).to(args.device)
        labels = torch.cat((labels, new_labels))
        new_mask = torch.full((1, args.class_num), True).squeeze(0).to(args.device)
        idx_train_c = idx_train
        idx_train = torch.cat((idx_train, new_mask))
    output, z, z_c, new_adj, new_adj_c = model(features, adj, labels, idx_train)
    # 对比学习
    z = z[idx_train]
    z_norm = z.div(torch.norm(z, p=2, dim=-1, keepdim=True))
    z_labels = labels[idx_train]
    z_x = z_norm[:-args.class_num, :]
    z_centers = z_norm[-args.class_num:, :]
    loss_cen = cen_loss(z_x, z_centers, z_labels[:-args.class_num])

    z_norm = z.div(torch.norm(z, p=2, dim=-1, keepdim=True))
    # z_norm = z_norm[anchor]
    # z_labels = labels[anchor]
    print('num of sample : {}'.format(z_labels.shape))
    # z_c = z_c[idx_train_c]
    z_norm_c = z_c.div(torch.norm(z_c, p=2, dim=-1, keepdim=True))
    # z = torch.cat((z_x, z_norm_c))
    # z_labels = z_labels[:-args.class_num]
    # z_labels = torch.cat((z_labels, z_labels))
    # loss_sim = sim_loss(z_norm, z_labels)


    loss_sim = simple_contrastive_loss(z_x, z_c[idx_train[:-args.class_num]])
    # print(f'output={output.shape},label={labels},idx_train={idx_train}')
    # print(f'labels[idx_train]={labels[idx_train].cpu().numpy()}')
    loss_ce = loss_fun(output[idx_train], labels[idx_train].long())

    adj_p_detached = new_adj.detach()
    loss_div = torch.norm(adj_p_detached * new_adj_c, p='fro')

    loss_train = loss_ce + 0.3 * loss_cen + 0.01 * loss_sim+ 0.01 * loss_div # 0.3 * (loss_sim)
    loss_train.backward()
    optimizer.step()
    # acc_train = accuracy(output[idx_train], labels[idx_train])
    pred = output.argmax(dim=1)
    # print(f'预测的={pred[data.train_mask]},实际的={data.y[data.train_mask]}')
    acc_train = accuracy(output[idx_train], labels[idx_train])

    # loss_val = F.nll_loss(output[idx_train], labels[idx_train])
    # acc_val = accuracy(output[idx_train], labels[idx_train])
    print('Epoch: {:04d}'.format(epoch + 1),
          'loss_ce: {:.4f}'.format(loss_ce.data.item()),
          # 'loss_cen: {:.4f}'.format(loss_cen.data.item()),
          'loss_sim: {:.4f}'.format(loss_sim.data.item()),
          'acc_train: {:.4f}'.format(acc_train.data.item()))

    return loss_train.data.item(), acc_train.data.item()


def compute_test():
    model.eval()
    output= model(features, adj, labels, idx_train)
    loss_test = loss_fun(output[idx_test], labels[idx_test].long())
    # acc_test = accuracy(output[idx_test], labels[idx_test])
    preds = output.argmax(dim=1)
    correct = preds[idx_test].eq(labels[idx_test]).double()
    correct = correct.sum()
    # print(f'pred={preds.cpu().numpy()},labes={labels.cpu().numpy()}')
    # print(f'pred={preds.cpu().numpy()}')
    acc_test = correct / len(labels[idx_test])
    print("Test set results:",
          "loss= {:.4f}".format(loss_test.item()),
          "accuracy= {:.4f}".format(acc_test.item()))
    return acc_test


# Train model
loss_values = []
acc_values = []
bad_counter = 0
best = args.epochs + 1
best_epoch = 0
best_acc = 0

for epoch in range(args.epochs):
    loss_value, acc_value = train(epoch, labels, idx_train)

    if best_acc < acc_value:
         torch.save(model.state_dict(), '{}.pkl'.format(epoch))
         best_acc = acc_value
         best_epoch = epoch
         files = glob.glob('*.pkl')
         for file in files:
             epoch_nb = int(file.split('.')[0])
             if epoch_nb < best_epoch:
                 os.remove(file)
    if acc_value < 0.94 and acc_value > 0.93:
        torch.save(model.state_dict(), '{}.pkl'.format(acc_value))

    # if epoch % 2 == 0:
    #     acc_test = compute_test()
    #     writer.add_scalar('test_acc', acc_test, global_step=epoch)
    #     if best_acc < acc_test:
    #         torch.save(model.state_dict(), '{}.pkl'.format(epoch))
    #         best_acc = acc_test
    #         best_epoch = epoch
    #         files = glob.glob('*.pkl')
    #         for file in files:
    #             epoch_nb = int(file.split('.')[0])
    #             if epoch_nb < best_epoch:
    #                 os.remove(file)

files = glob.glob('*.pkl')
for file in files:
    epoch_nb = int(file.split('.')[0])
    if epoch_nb > best_epoch:
        os.remove(file)

print("Optimization Finished!")
# Restore best model
print('Loading {}th epoch'.format(best_epoch))
model.load_state_dict(torch.load('{}.pkl'.format(best_epoch)))

# Testing
compute_test()
