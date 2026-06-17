from random import random

import numpy as np
import torch
import scipy.sparse as sp


def read_data(path):
    data_feature = np.load(path + '/../data/' + 'YanJia_Feature_X.npy')
    data_label = np.load(path + '/../data/' + 'YanJia_Label_Y.npy')
    return data_feature, data_label


def read_x_pac(path):
    data_feature = np.load(path + '/KNN/x_pac.npy')
    return data_feature


def get_bestK_Edge_index(path):
    I = np.load(path + '/KNN/pca_CosI.npy')
    originNode = []
    targetNode = []
    bestK = np.load(path + '/KNN/topK400.npy')
    for i in range(0, len(I)):
        origin = [i for x in range(bestK[i])]
        originNode.extend(origin)
        targetNode.extend([I[i][x] for x in range(bestK[i])])
    return torch.stack((torch.tensor(originNode), torch.tensor(targetNode)), dim=0)


def normalize_features(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def loadMyData(feature, label):
    features = np.array(feature)
    labels = np.array(label)
    features = normalize_features(features)
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    train_mask = [np.random.random() < 0.8 for k in range(features.shape[0])]

    test_mask = [not i for i in train_mask]
    idx_train = torch.BoolTensor(train_mask)
    idx_test = torch.BoolTensor(test_mask)
    return features, labels, idx_train, idx_test


def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    # print(f'pred={preds.cpu().numpy()},labes={labels.cpu().numpy()}')
    # print(f'pred={preds.cpu().numpy()}')
    return correct / len(labels)


# def read_train_test_data():
#     x_train = np.load('x_train.npy')
#     x_test = np.load('x_test.npy')
#     y_train = np.load('y_train.npy')
#     y_test = np.load('y_test.npy')
#     return x_train, x_test, y_train, y_test
def cos_sim(a, b, eps=1e-8):
    """
    calculate cosine similarity between matrix a and b
    """
    a_n, b_n = a.norm(dim=1)[:, None], b.norm(dim=1)[:, None]
    a_norm = a / torch.max(a_n, eps * torch.ones_like(a_n))
    b_norm = b / torch.max(b_n, eps * torch.ones_like(b_n))
    sim_mt = torch.mm(a_norm, b_norm.transpose(0, 1))
    return sim_mt
