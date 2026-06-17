#!/usr/bin/env python
# -*- coding: utf-8 -*-
import math

import torch
import torch.nn.functional as F
import torch.nn as nn
# 导入GCN层、GraphSAGE层和GAT层
from torch.nn import Parameter
from torch.nn.init import xavier_uniform_
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from src.utils_my import cos_sim




# from paperModel import GSL

class GraphSAGE_NET(torch.nn.Module):

    def __init__(self, feature, hidden, classes):
        super(GraphSAGE_NET, self).__init__()
        self.sage1 = SAGEConv(feature, hidden)  # 定义两层GraphSAGE层
        self.sage2 = SAGEConv(hidden, classes)

    def forward(self, x, edge_index):
        x = self.sage1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.sage2(x, edge_index)

        return F.log_softmax(x, dim=1)


class GCN_NET(torch.nn.Module):

    def __init__(self, features, hidden, classes, dropout_ratio):
        super(GCN_NET, self).__init__()
        self.nhid = hidden
        self.dropout_ratio = dropout_ratio
        self.num_features = features
        self.num_classes = classes
        # self.conv1 = GCNConv(data.num_features,1024)
        # self.conv2 = GCNConv(1024,256)
        # self.conv3 = GCNConv(256,64)
        # # self.linear= Linear(64,data.num_classes)
        # self.conv4 = GCNConv(64,data.num_classes)
        self.conv0 = GCNConv(features, hidden)
        self.conv1 = GCNConv(hidden, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.nlp0 = nn.Linear(hidden, hidden // 2)
        self.nlp1 = nn.Linear(hidden // 2, classes)

    def forward(self, x, edge_index):
        x1 = self.conv0(x, edge_index)

        x2 = self.conv1(x1, edge_index) + x1

        x3 = self.conv2(x2, edge_index) + x2

        x4 = F.relu(x3)

        x4 = self.bn(x4)

        x5 = self.nlp1(self.nlp0(x4))

        return x5


class GAT_NET(torch.nn.Module):
    def __init__(self, features, hidden, heads=4):
        super(GAT_NET, self).__init__()
        self.gat1 = GATConv(features, hidden, heads=4)  # 定义GAT层，使用多头注意力机制
        self.gat2 = GATConv(hidden * heads, hidden)  # 因为多头注意力是将向量拼接，所以维度乘以头数。

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gat2(x, edge_index)

        return F.log_softmax(x, dim=1)


# 待完成
class GSL_Model(torch.nn.Module):
    def __init__(self, args):
        super(GSL_Model, self).__init__()
        # 初始化参数
        self.node_num = args.node_num
        self.features_dim = args.features_dim
        self.dropout = args.dropout
        self.class_num = args.class_num
        self.hidden_dim = args.hidden_dim
        self.sim_head = args.sim_head
        self.dev = args.device
        self.global_info = True
        if self.global_info:
            self.global_node = torch.tensor(range(0, self.class_num)).to(self.dev)
            self.global_emd = nn.Embedding(self.class_num, self.hidden_dim)

        # 构建模型
        self.P = nn.Parameter(xavier_uniform_(torch.Tensor(args.features_dim, args.hidden_dim)))  # 降维

        self.decoder = GCN(self.hidden_dim, self.hidden_dim, self.class_num, self.dropout)
        # self.decoder = GAT_Classifier(self.hidden_dim, self.hidden_dim, self.class_num, self.dropout)

        # 主结构视图
        # metric_type = 'attention' | 'weighted_cosine' | 'gat_attention' | 'kernel' | 'mlp' | 'cosine' | 'parameter'
        self.gsl_w_c = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='weighted_cosine', num_pers=1)
        self.gsl_a = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='attention', num_pers=1)
        self.gsl_gat = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='gat_attention', num_pers=1)
        # self.gsl_kernel = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='kernel', num_pers=1)
        self.gsl_transformer = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='mlp', num_pers=1)
        # self.gsl_cosine =  GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='cosine', num_pers=4)
        self.g_agg = GraphChannelAttLayer(5)
        self.bn = nn.BatchNorm1d(self.hidden_dim)

        # 互补结构视图
        self.gsl_w_c_c = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='weighted_cosine', num_pers=1)
        self.gsl_a_c = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='attention', num_pers=1)
        self.gsl_gat_c = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='gat_attention', num_pers=1)
        # self.gsl_kernel = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='kernel', num_pers=1)
        self.gsl_transformer_c = GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='transformer', num_pers=1)
        # self.gsl_cosine =  GraphLearner(self.hidden_dim, self.hidden_dim, metric_type='cosine', num_pers=4)
        self.g_agg_c = GraphChannelAttLayer(5)

        self.fc_1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc_3 = nn.Linear(self.hidden_dim, self.class_num)
        # 映射头
        self.projector = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

    def forward(self, x, adj_ori, labels, idx_train):
        x = torch.matmul(x, self.P)  # 降维
        s_w_c = self.gsl_w_c(x).to(self.dev)
        s_a = self.gsl_a(x).to(self.dev)
        s_gat = self.gsl_gat(x).to(self.dev)
        # s_kernel = self.gsl_kernel(x).to(self.dev)
        s_transformer = self.gsl_transformer(x).to(self.dev)
        # s_cosine = self.gsl_cosine(x).to(self.dev)
        # 主结构视图
        new_adj = self.g_agg([adj_ori, s_w_c, s_a, s_gat, s_transformer])

        s_w_c = self.gsl_w_c_c(x).to(self.dev)
        s_a = self.gsl_a_c(x).to(self.dev)
        s_gat = self.gsl_gat_c(x).to(self.dev)
        # s_kernel = self.gsl_kernel(x).to(self.dev)
        s_transformer = self.gsl_transformer_c(x).to(self.dev)
        # s_cosine = self.gsl_cosine(x).to(self.dev)
        # 互补结构视图
        new_adj_c = self.g_agg_c([adj_ori, s_w_c, s_a, s_gat, s_transformer])

        adj_p = new_adj
        # global information
        new_adj, x_p = self.add_gloal_edge_to_adj(x, new_adj, labels, idx_train)
        new_adj = F.normalize(new_adj, dim=0)

        x_encoder = self.decoder(x_p, new_adj)
        x_c = self.decoder(x, new_adj_c)

        # 主结构视图
        x_h = F.leaky_relu(self.fc_2(F.leaky_relu(self.fc_1(x_encoder))))
        x_h = self.bn(x_h)
        x_pre = torch.tanh(self.fc_3(x_h))

        # 互补结构视图
        x_c = F.leaky_relu(self.fc_2(F.leaky_relu(self.fc_1(x_c))))
        x_c = self.bn(x_c)

        # 用于对比学习
        x_z = self.projector(x_h)
        x_c = self.projector(x_c)

        if self.training:
            return x_pre, x_z, x_c, adj_p, new_adj_c
        else:
            return x_pre[:self.node_num, :]

    def add_gloal_edge_to_adj(self, x, adj, labels, idx_train):
        # 添加global_node到x
        x_global = self.global_emd(self.global_node)
        x = torch.cat((x, x_global))
        # 添加边
        for i in range(self.class_num):
            idx_mask = (labels == i).nonzero().squeeze(1)
            idx_train_mask = idx_train.nonzero().squeeze(1)
            idx = torch.where(torch.eq(idx_mask[:, None], idx_train_mask))[0]
            # idx表示标签为i的并且为训练集的索引
            temp = torch.zeros((self.node_num + i), dtype=torch.float32).to(self.dev)
            temp[idx] = 1
            temp = F.normalize(temp, dim=0).unsqueeze(0)
            zero = torch.FloatTensor(([0])).unsqueeze(0).to(self.dev)
            #   增加行
            adj = torch.cat((adj, temp))
            #   增加列
            temp_l = torch.cat((temp, zero), dim=1).T
            adj = torch.cat((adj, temp_l), dim=1)
        return adj, x


    # def get_anchor(self, adj, labels, idx_train, topK):
    #     adj_sum = adj.sum(dim=0)
    #     index = []
    #     for i in range(self.class_num):
    #         idx_mask = (labels == i).nonzero().squeeze(1)
    #         idx_i_mask = torch.full(idx_train.shape, False).to(self.dev)
    #         idx_i_mask[idx_mask] = idx_train[idx_mask]
    #         # idx_i_mask表示标签为i的并且为训练集
    #         adj_idx = torch.where(idx_i_mask == True, adj_sum, torch.FloatTensor([0]).to(self.dev))
    #         top_idx = adj_idx.topk(2)[1]
    #         index.extend(top_idx)
    #         nei = adj[top_idx].topk(topK)[1]
    #         # 过滤掉邻居是test的样本
    #         nei = nei[idx_train[nei]]
    #         index.extend(nei)
    #         # 构建标签
    #     index = torch.unique(torch.tensor(index).to(self.dev))
    #     return index


class MetricCalcLayer(nn.Module):
    def __init__(self, nhid):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(1, nhid))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h):
        return h * self.weight


class GraphGenerator(nn.Module):
    """
    Generate graph using similarity.
    """

    def __init__(self, dim, num_head=2, threshold=0.1, dev=None):
        super(GraphGenerator, self).__init__()
        self.threshold = threshold
        self.metric_layer = nn.ModuleList()
        for i in range(num_head):
            self.metric_layer.append(MetricCalcLayer(dim))
        self.num_head = num_head
        self.dev = dev

    def forward(self, left_h, right_h):
        """

        Args:
            left_h: left_node_num * hidden_dim/feat_dim
            right_h: right_node_num * hidden_dim/feat_dim
        Returns:

        """
        if torch.sum(left_h) == 0 or torch.sum(right_h) == 0:
            return torch.zeros((left_h.shape[0], right_h.shape[0])).to(self.dev)
        s = torch.zeros((left_h.shape[0], right_h.shape[0])).to(self.dev)
        zero_lines = torch.nonzero(torch.sum(left_h, 1) == 0)
        # The ReLU function will generate zero lines, which lead to the nan (devided by zero) problem.
        if len(zero_lines) > 0:
            left_h[zero_lines, :] += 1e-8
        for i in range(self.num_head):
            weighted_left_h = self.metric_layer[i](left_h)
            weighted_right_h = self.metric_layer[i](right_h)
            s += cos_sim(weighted_left_h, weighted_right_h)
        s /= self.num_head
        s = torch.where(s < self.threshold, torch.zeros_like(s), s)
        return s


class GraphChannelAttLayer(nn.Module):

    def __init__(self, num_channel, weights=None):
        super(GraphChannelAttLayer, self).__init__()
        self.weight = nn.Parameter(torch.Tensor(num_channel, 1, 1))
        nn.init.constant_(self.weight, 0.1)  # equal weight
        # if weights != None:
        #     # self.weight.data = nn.Parameter(torch.Tensor(weights).reshape(self.weight.shape))
        #     with torch.no_grad():
        #         w = torch.Tensor(weights).reshape(self.weight.shape)
        #         self.weight.copy_(w)

    def forward(self, adj_list):
        adj_list = torch.stack(adj_list)
        # Row normalization of all graphs generated
        adj_list = F.normalize(adj_list, dim=1, p=1)
        # Hadamard product + summation -> Conv
        return torch.sum(adj_list * F.softmax(self.weight, dim=0), dim=0)


class GraphConvolution(nn.Module):  # GCN AHW
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, inputs, adj):
        support = torch.spmm(inputs, self.weight)  # HW in GCN
        output = torch.spmm(adj, support)  # AHW
        if self.bias is not None:
            return output + self.bias
        else:
            return output


class GCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nhid)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x
        # return x


class GraphLearner(nn.Module):
    def __init__(self, input_size, hidden_size, threshold=0.1, topk=None, epsilon=None, num_pers=16,
                 metric_type='attention', num_nodes=None, device=None):
        super(GraphLearner, self).__init__()
        self.device = device
        self.topk = topk
        self.epsilon = epsilon
        self.metric_type = metric_type
        self.threshold = threshold
        if metric_type == 'attention':
            self.linear_sims = nn.ModuleList([nn.Linear(input_size, hidden_size, bias=False) for _ in range(num_pers)])
            print('[ Multi-perspective {} GraphLearner: {} ]'.format(metric_type, num_pers))

        elif metric_type == 'weighted_cosine':
            self.weight_tensor = torch.Tensor(num_pers, input_size)
            self.weight_tensor = nn.Parameter(nn.init.xavier_uniform_(self.weight_tensor))
            print('[ Multi-perspective {} GraphLearner: {} ]'.format(metric_type, num_pers))


        elif metric_type == 'gat_attention':
            self.linear_sims1 = nn.ModuleList([nn.Linear(input_size, 1, bias=False) for _ in range(num_pers)])
            self.linear_sims2 = nn.ModuleList([nn.Linear(input_size, 1, bias=False) for _ in range(num_pers)])

            self.leakyrelu = nn.LeakyReLU(0.2)

            print('[ GAT_Attention GraphLearner]')

        elif metric_type == 'kernel':
            self.precision_inv_dis = nn.Parameter(torch.Tensor(1, 1))
            self.precision_inv_dis.data.uniform_(0, 1.0)
            self.weight = nn.Parameter(nn.init.xavier_uniform_(torch.Tensor(input_size, hidden_size)))

        elif metric_type == 'mlp':
            self.linear_sim1 = nn.Linear(input_size, hidden_size, bias=False)
            self.linear_sim2 = nn.Linear(input_size, hidden_size, bias=False)

        elif metric_type == 'parameter':
            self.omega = nn.Parameter(torch.randn(num_nodes, num_nodes) * 0.01)


        elif metric_type == 'cosine':
            pass

        else:
            raise ValueError('Unknown metric_type: {}'.format(metric_type))

        print('[ Graph Learner metric type: {} ]'.format(metric_type))

    def forward(self, context, ctx_mask=None):
        """
        Parameters
        :context, (batch_size, ctx_size, dim)
        :ctx_mask, (batch_size, ctx_size)

        Returns
        :attention, (batch_size, ctx_size, ctx_size)
        """
        if self.metric_type == 'attention':
            attention = 0
            for _ in range(len(self.linear_sims)):
                context_fc = torch.relu(self.linear_sims[_](context))
                attention += torch.matmul(context_fc, context_fc.transpose(-1, -2))

            attention /= len(self.linear_sims)
            markoff_value = -1e20

        elif self.metric_type == 'weighted_cosine':
            expand_weight_tensor = self.weight_tensor.unsqueeze(1)
            if len(context.shape) == 3:
                expand_weight_tensor = expand_weight_tensor.unsqueeze(1)

            context_fc = context.unsqueeze(0) * expand_weight_tensor
            context_norm = F.normalize(context_fc, p=2, dim=-1)
            attention = torch.matmul(context_norm, context_norm.transpose(-1, -2)).mean(0)
            markoff_value = 0


        elif self.metric_type == 'mlp':
            Q = self.linear_sim1(context)
            attention = torch.matmul(Q, Q.transpose(-1, -2)) / math.sqrt(Q.shape[-1])
            markoff_value = -1e20


        elif self.metric_type == 'gat_attention':
            attention = []
            for _ in range(len(self.linear_sims1)):
                a_input1 = self.linear_sims1[_](context)
                a_input2 = self.linear_sims2[_](context)
                attention.append(self.leakyrelu(a_input1 + a_input2.transpose(-1, -2)))

            attention = torch.mean(torch.stack(attention, 0), 0)
            markoff_value = -1e20


        elif self.metric_type == 'kernel':
            dist_weight = torch.mm(self.weight, self.weight.transpose(-1, -2))
            attention = self.compute_distance_mat(context, dist_weight)
            attention = torch.exp(-0.5 * attention * (self.precision_inv_dis ** 2))

            markoff_value = 0

        elif self.metric_type == 'parameter':
            attention = torch.sigmoid(self.omega)
            attention = attention * (1 - torch.eye(self.num_nodes, device=self.device))


        elif self.metric_type == 'cosine':
            context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
            attention = torch.mm(context_norm, context_norm.transpose(-1, -2)).detach()
            markoff_value = 0

        if ctx_mask is not None:
            attention = attention.masked_fill_(1 - ctx_mask.byte().unsqueeze(1), markoff_value)
            attention = attention.masked_fill_(1 - ctx_mask.byte().unsqueeze(-1), markoff_value)

        if self.epsilon is not None:
            attention = self.build_epsilon_neighbourhood(attention, self.epsilon, markoff_value)

        if self.topk is not None:
            attention = self.build_knn_neighbourhood(attention, self.topk, markoff_value)
        # 删除边，离散化
        # attention = torch.where(attention < self.threshold, torch.zeros_like(attention), attention)

        return attention

    def build_knn_neighbourhood(self, attention, topk, markoff_value):
        topk = min(topk, attention.size(-1))
        knn_val, knn_ind = torch.topk(attention, topk, dim=-1)
        weighted_adjacency_matrix = self.to_cuda(
            (markoff_value * torch.ones_like(attention)).scatter_(-1, knn_ind, knn_val), self.device)
        return weighted_adjacency_matrix

    def build_epsilon_neighbourhood(self, attention, epsilon, markoff_value):
        mask = (attention > epsilon).detach().float()
        weighted_adjacency_matrix = attention * mask + markoff_value * (1 - mask)
        return weighted_adjacency_matrix

    def compute_distance_mat(self, X, weight=None):
        if weight is not None:
            trans_X = torch.mm(X, weight)
        else:
            trans_X = X
        norm = torch.sum(trans_X * X, dim=-1)
        dists = -2 * torch.matmul(trans_X, X.transpose(-1, -2)) + norm.unsqueeze(0) + norm.unsqueeze(1)
        return dists

    def to_cuda(x, device=None):
        if device:
            x = x.to(device)
        return x


class GraphAttentionLayer(nn.Module):
    """
    Simple GAT layer, similar to https://arxiv.org/abs/1710.10903
    """

    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.zeros(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, input, adj):
        if isinstance(adj, torch.sparse.FloatTensor):
            adj = adj.to_dense()

        h = torch.mm(input, self.W)
        N = h.size()[0]

        a_input = torch.cat([h.repeat(1, N).view(N * N, -1), h.repeat(N, 1)], dim=1).view(N, -1, 2 * self.out_features)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(2))

        zero_vec = -9e15*torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, h)

        if self.concat:
            return F.elu(h_prime)
        else:
            return h_prime

    def __repr__(self):
        return self.__class__.__name__ + ' (' + str(self.in_features) + ' -> ' + str(self.out_features) + ')'


class GAT_Classifier(nn.Module):
    def __init__(self, nembed, nhid, nclass, dropout, alpha=0.2, nheads=8):
        super(GAT_Classifier, self).__init__()

        self.attentions = [GraphAttentionLayer(nembed, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in
                           range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.out_proj = nn.Linear(nhid * nheads, nhid)

        self.dropout = dropout

        self.dropout = dropout

        self.reset_parameters()

    def reset_parameters(self):
        # nn.init.normal_(self.mlp.weight, std=0.05)
        nn.init.normal_(self.out_proj.weight, std=0.05)

    def forward(self, x, adj):
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.out_proj(x))

        return x
