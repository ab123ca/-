import argparse
import torch.optim as optim
import random
import numpy as np
from torch_geometric.data import Data
from src.utils import *
from Module import *
from sparse_softmax import Sparsemax
from PaperModel import Model
from torch_geometric.utils import dense_to_sparse, to_dense_adj
import os
import glob
from tensorboardX import SummaryWriter


# Training settings
from src.utils_my import *

parser = argparse.ArgumentParser()
parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
parser.add_argument('--fastmode', action='store_true', default=False, help='Validate during training pass.')
parser.add_argument('--sparse', action='store_true', default=False, help='GAT with sparse version or not.')
parser.add_argument('--seed', type=int, default=10086, help='Random seed.')
parser.add_argument('--epochs', type=int, default=10000, help='Number of epochs to train.')
parser.add_argument('--lr', type=float, default=0.005, help='Initial learning rate.')
parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
parser.add_argument('--hidden', type=int, default=512, help='Number of hidden units.')
parser.add_argument('--nb_heads', type=int, default=8, help='Number of head attentions.')
parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate (1 - keep probability).')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
parser.add_argument('--patience', type=int, default=100, help='Patience')
parser.add_argument('--k', type=int, default=400, help='k')

args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
args.num_classes = 12
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)


# 加载数据集
_ ,YanLabel = read_data('../')
YanFeature = read_x_pac('../')
args.feature_dim = YanFeature.shape[1]
args.node_nums = YanFeature.shape[0]
edge_index = torch.LongTensor(get_bestK_Edge_index('../'))
adj = to_dense_adj(edge_index)[0]
sparse = dense_to_sparse(adj)
edge_index = sparse[0]
edge_attr = sparse[1]
features, labels, idx_train, idx_test = loadMyData(YanFeature,YanLabel)
data = Data(x=features, y=labels, edge_index=edge_index, edge_attr=edge_attr).to(args.device)

data.train_mask = torch.tensor(idx_train)
data.test_mask = torch.tensor(idx_test)

# loading model
model = GCN_NET(features.shape[1], args.hidden, int(labels.max()) + 1, args.dropout)
# model = Model(args)
optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
loss_fun = torch.nn.CrossEntropyLoss()

if args.cuda:
    features = features.cuda()
    labels = labels.cuda()
    idx_train = idx_train.cuda()
    idx_test = idx_test.cuda()
    data.cuda()
    model.cuda()


def train(epoch):
    model.train()
    optimizer.zero_grad()
    # 先不管约束值
    output, loss = model(data)
    # print(f'output={output.shape},label={labels},idx_train={idx_train}')
    # print(f'labels[idx_train]={labels[idx_train].cpu().numpy()}')
    loss_train = loss_fun(output[idx_train], labels[idx_train]) # + loss
    loss_train.backward()
    optimizer.step()
    # acc_train = accuracy(output[idx_train], labels[idx_train])
    pred = output.argmax(dim=1)
    # print(f'预测的={pred[data.train_mask]},实际的={data.y[data.train_mask]}')
    acc_train = accuracy(output[idx_train], labels[idx_train])

    if not args.fastmode:
        # Evaluate validation set performance separately,
        # deactivates dropout during validation run.
        model.eval()
        output = model(data)

    # loss_val = F.nll_loss(output[idx_train], labels[idx_train])
    # acc_val = accuracy(output[idx_train], labels[idx_train])
    print('Epoch: {:04d}'.format(epoch+1),
          'loss_train: {:.4f}'.format(loss_train.data.item()),
          'acc_train: {:.4f}'.format(acc_train.data.item()))

    return loss_train.data.item(), acc_train.data.item()


def compute_test():
    model.eval()
    output, _ = model(data)
    loss_test = loss_fun(output[idx_test], labels[idx_test])
    # acc_test = accuracy(output[idx_test], labels[idx_test])
    preds = output[idx_test].max(1)[1].type_as(labels[idx_test])
    correct = preds.eq(labels[idx_test]).double()
    correct = correct.sum()
    # print(f'pred={preds.cpu().numpy()},labes={labels.cpu().numpy()}')
    # print(f'pred={preds.cpu().numpy()}')
    acc_test =  correct / len(labels[idx_test])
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
writer = SummaryWriter(os.path.join('result/bestK'), filename_suffix='{}-{}'.format(model.__class__.__name__, args.k))
best_acc = 0

for epoch in range(args.epochs):
    loss_value, acc_value = train(epoch)
    loss_values.append(loss_value)
    acc_values.append(acc_value)

    writer.add_scalar('train_loss', loss_value, global_step=epoch)
    writer.add_scalar('train_acc', acc_value, global_step=epoch)

    if epoch % 20 == 0:
        acc_test = compute_test()
        writer.add_scalar('test_acc', acc_test, global_step=epoch)
        if best_acc < acc_test:
            torch.save(model.state_dict(), '{}.pkl'.format(epoch))
            best_acc = acc_test
            best_epoch = epoch
            files = glob.glob('*.pkl')
            for file in files:
                epoch_nb = int(file.split('.')[0])
                if epoch_nb < best_epoch:
                    os.remove(file)
writer.close()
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

