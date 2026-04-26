import torch
import numpy as np


def isin_numpy(tensor_a, tensor_b):
    """
    torch.isin() numpy format
    """
    a_np = tensor_a.cpu().numpy()
    b_np = tensor_b.cpu().numpy()
    mask_np = np.isin(a_np, b_np)
    mask = torch.from_numpy(mask_np)

    return mask


# def topK_lastLayer(rpn_1x1Conv_weight_fg, ratio=0.2):
#     K = torch.tensor(rpn_1x1Conv_weight_fg.size()[1] * ratio).to(torch.int64)
#     rpn_1x1Conv_weight_fg = rpn_1x1Conv_weight_fg.view(rpn_1x1Conv_weight_fg.size()[:2])
#     weight_max, _ = torch.max(rpn_1x1Conv_weight_fg, 0)
#     _, indices = torch.sort(weight_max, descending=True)
#     kernel_indices_topK = indices[:K]
#
#     return kernel_indices_topK

def topK_lastLayer_session0(weight_matrix, ratio=0.2):
    """
    inputs:
        weight_matrix([15, 512]): fasterRCNN.RCNN_rpn.RPN_cls_score.weight.detach()[15:]
    output:
    """
    K = torch.tensor(weight_matrix.size()[1] * ratio).to(torch.int64)
    # rpn cls score layer
    if len(weight_matrix.size()) > 2:
        weight_matrix = weight_matrix.view(weight_matrix.size()[:2])

    weight_max, _ = torch.max(weight_matrix, 0)
    _, indices = torch.sort(weight_max, descending=True)
    kernel_indices_topK = indices[:K]

    return kernel_indices_topK


def topK_lastLayer_session1(weight_matrix, ratio_start=0.0, ratio_end=0.2):
    """
    inputs:
        weight_matrix([30, 512, 1, 1]):
        ratio=0.2
    output:
        index_pos_topK([512*ratio,])
        index_neg_topk([512*ratio,])
    """
    numKernel, numChannel = weight_matrix.size()[:2]
    K_start = torch.tensor(numChannel * ratio_start).to(torch.int64)
    K_end = torch.tensor(numChannel * ratio_end).to(torch.int64)
    # rpn_cls_score layer
    if len(weight_matrix.size()) > 2:
        numAnchor = int(weight_matrix.size()[0] / 2)
        weight_reshape = weight_matrix.view(numAnchor, 2, -1)   # [numAnchor, 2, 512]
        # converge weights from different anchors
        weight_neg = weight_reshape[:, 0, :].max(dim=0).values  #[512,]
        weight_pos = weight_reshape[:, 1, :].max(dim=0).values  #[512,]
    # not rpn_cls_score layer
    else:
        weight_reshape = weight_matrix  # [numClass+1, 2048]
        weight_neg = weight_reshape[0, :]   # [2048,]
        weight_pos = weight_reshape[1, :]   # [2048,]

    index_sort_neg = torch.sort(weight_neg, descending=True).indices
    index_sort_pos = torch.sort(weight_pos, descending=True).indices
    index_pos_topK = index_sort_pos[K_start:K_end]
    mask_pos = ~isin_numpy(index_sort_neg, index_pos_topK)
    # index_sort_neg - index_pos_topK
    index_neg_minus_pos = index_sort_neg[mask_pos]
    index_neg_topK = index_neg_minus_pos[K_start:K_end]

    return index_neg_topK, index_pos_topK


def topK_lastLayer_session2(weight_matrix, ratio_start=0.0, ratio_end=0.2, convergeFormat='sum'):
    """
    inputs:
        weight_matrix([30, 512, 1, 1]):
        ratio=0.2
    output:
        index_pos_topK([512*ratio,])
        index_neg_topk([512*ratio,])
    """
    numKernel, numChannel = weight_matrix.size()[:2]
    K_start = torch.tensor(numChannel * ratio_start).to(torch.int64)
    K_end = torch.tensor(numChannel * ratio_end).to(torch.int64)
    # rpn_cls_score layer
    if len(weight_matrix.size()) > 2:
        numAnchor = int(weight_matrix.size()[0] / 2)
        weight_reshape = weight_matrix.view(numAnchor, 2, -1)   # [numAnchor, 2, 512]
        # converge weights from different anchors
        if convergeFormat == 'sum':
            weight_neg = weight_reshape[:, 0, :].sum(dim=0) #[512,]
            weight_pos = weight_reshape[:, 1, :].sum(dim=0) #[512,]
        elif convergeFormat == 'max':
            weight_neg = weight_reshape[:, 0, :].max(dim=0).values  # [512,]
            weight_pos = weight_reshape[:, 1, :].max(dim=0).values  # [512,]
    # not rpn_cls_score layer
    else:
        weight_reshape = weight_matrix  # [numClass+1, 2048]
        weight_neg = weight_reshape[0, :]   # [2048,]
        weight_pos = weight_reshape[1, :]   # [2048,]

    index_sort_neg = torch.sort(weight_neg, descending=True).indices
    index_sort_pos = torch.sort(weight_pos, descending=True).indices
    index_pos_topK = index_sort_pos[K_start:K_end]
    mask_pos = ~isin_numpy(index_sort_neg, index_pos_topK)
    # index_sort_neg - index_pos_topK
    index_neg_minus_pos = index_sort_neg[mask_pos]
    index_neg_topK = index_neg_minus_pos[K_start:K_end]

    return index_neg_topK, index_pos_topK


def topK_intermediateLayer_session0(conv_weight, kernel_indices, ratio=0.2):
    """
    conv_weight([512, 1024, 3, 3]): rpn conv layer weights, [numKernel, numChannel]
    """
    weight_max, _ = torch.max(conv_weight, -1)
    weight_max, _ = torch.max(weight_max, -1) # [512, 1024]
    weight_max_sum = torch.sum(weight_max[kernel_indices], 0) # [1024,]
    K = torch.tensor(weight_max_sum.size()[0] * 0.2).to(torch.int64)
    _, indices = torch.sort(weight_max_sum, descending=True)
    return indices[:K]


def topK_intermediateLayer_session1(conv_weight, index_neg, index_pos, ratio_start=0.0, ratio_end=0.2):
    """
    input:
        conv_weight([512, 1024, 3, 3]): rpn conv layer weights
        index_neg([K,]):
        index_pos([K,]):
    return:
    """
    numKernel, numChannel = conv_weight.size()[:2]
    K_start = torch.tensor(numChannel * ratio_start).to(torch.int64)
    K_end = torch.tensor(numChannel * ratio_end).to(torch.int64)
    # max
    weight_max, _ = torch.max(conv_weight.view(numKernel, numChannel, -1), -1)
    weight_max_sum_neg = torch.sum(weight_max[index_neg], 0)
    index_neg_topK = torch.sort(weight_max_sum_neg, descending=True).indices
    weight_max_sum_pos = torch.sum(weight_max[index_pos], 0)
    index_pos_topK = torch.sort(weight_max_sum_pos, descending=True).indices[K_start:K_end]
    mask_pos = ~isin_numpy(index_neg_topK, index_pos_topK)
    # index_sort_neg - index_pos_topK
    index_neg_minus_pos = index_neg_topK[mask_pos]
    index_neg_topK = index_neg_minus_pos[K_start:K_end]

    return index_neg_topK, index_pos_topK


if __name__ == '__main__':
    """
    TEST
    """
    # init data randomly
    # rpn conv layer
    weights = torch.randn(30, 512, 1, 1)
    # rcnn_cls_score layer
    # weights = torch.randn(2, 2048)
    index_anchor_selected = (torch.rand(256) * 15).int()
    # index_topK = topK_lastLayer_session0(weights, index_anchor_selected)
    index_topK = topK_lastLayer_session2(weights)