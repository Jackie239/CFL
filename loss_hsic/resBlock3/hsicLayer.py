import torch
import torch.nn as nn
import numpy as np

from loss_hsic.loss.hsic_test import HSIC
from loss_hsic.topK.utils import topK_lastLayer_session2 as topK_lastLayer
from loss_hsic.topK.utils import topK_intermediateLayer_session1 as topK_intermediateLayer


class hsicLossLayer(nn.Module):
    """
        compute hsic loss
    """
    def __init__(self, args):
        super(hsicLossLayer, self).__init__()

        self.hsic_criterion = None
        self.hsicFormat = args.hsicFormat

        self.topK2topK = args.topK2topK
        self.ratio_start = args.ratio_start
        self.ratio_end = args.ratio_end
        self.convergeFormat = args.convergeFormat
        self.sigma = args.sigma

    def init_hsic_criterion(self):
        self.hsic_criterion = HSIC(sigma_x=self.sigma, sigma_y=self.sigma)

    def forward(self, weights_last, weights_intermediate, feat_resBlock3Layer):
        """
            input:
                feat_resBlock3Layer([B, 1024, H, W]):
                weights_last([30, 512, 1, 1]): weights_last of faster-rcnn using for topK
                weights_intermediate([512, 1024, 3, 3]):
                rpn_label([B, 1, numAnchor*height, width]):
            return:
                hsic loss
        """
        # step2. compute index of topk-features of label 0 and label 1
        # indexes of last layer
        index_label0_topK, index_label1_topK = topK_lastLayer(
            weights_last, self.ratio_start, self.ratio_end, self.convergeFormat)
        # indexes of intermediate layer
        index_label0_topK, index_label1_topK = topK_intermediateLayer(
            weights_intermediate, index_label0_topK,index_label1_topK,
            self.ratio_start,self.ratio_end)
        # global average pooling
        feat2HsicLoss = feat_resBlock3Layer.mean(-1).mean(-1)
        # feat_label0_topK = feat2HsicLoss[:, index_label0_topK]
        feat_label1_topK = feat2HsicLoss[:, index_label1_topK]

        # step3. compute loss
        # batch size of hsic input > 3

        if self.topK2topK == True:
            hsicLossMatrix = torch.abs(self.hsic_criterion(feat_label1_topK, feat_label1_topK))
        else:
            mask_nonTopK = torch.ones(feat2HsicLoss.size()[1]).to(torch.bool)
            mask_nonTopK[index_label1_topK] = False
            feat_label1_nonTopK = feat2HsicLoss[:, mask_nonTopK]
            hsicLossMatrix = torch.abs(self.hsic_criterion(feat_label1_topK, feat_label1_nonTopK))

        # L_{FC}
        if self.topK2topK == True:
            # sum
            # hsic input: two same matrices
            # 0 <= i < j <= f_dim-1
            mask_HsicLoss = torch.ones(size=(hsicLossMatrix.size())).cuda()
            mask_HsicLoss = torch.triu(mask_HsicLoss, diagonal=1)
            hsicLoss = (mask_HsicLoss * hsicLossMatrix).sum()
        # L_{CC}
        elif self.hsicFormat == 'L1':
            # L_1
            hsicLoss = torch.sum(hsicLossMatrix)
        # L_{CC_std}
        elif self.hsicFormat == 'std':
            hsicLossMatrix_vec = torch.abs(hsicLossMatrix.view(-1))
            hsicLossMatrix_vec_L2 = torch.norm(hsicLossMatrix_vec, p=2)
            hsicLossMatrix_vec_std = hsicLossMatrix_vec / hsicLossMatrix_vec_L2
            # hsicLossMatrix_vec_std_L_2 = torch.norm(hsicLossMatrix_vec_std, p=2)
            # hsicLoss = 0.5 * hsicLossMatrix_vec_std_L_2
            hsicLoss = hsicLossMatrix_vec_std.mean()
        return hsicLoss

if __name__ == '__main__':
    """
        TEST
    """
    # init loss layer
    hsic_loss_layer = hsicLossLayer()
    # init data randomly
    feat = torch.randn(1, 512, 38, 71)  # rpn conv layer
    feat_resBlock3Layer = torch.randn(8, 1024, 38, 71)   # resBlock3 layer
    random_num = torch.from_numpy(np.random.permutation(1*38*71*15)).type_as(feat).long()
    rpn_keep = random_num[:256]
    weights_last = torch.randn(30, 512, 1, 1)  # rpn_cls_score layer
    weights_intermediate = torch.randn(512, 1024, 3, 3) # rpn conv layer
    rpn_label = torch.full((1, 1, 15 * 38, 71), -1)
    rpn_label = rpn_label.view(1, -1)
    rpn_label[:, rpn_keep[:128]] = 0
    rpn_label[:, rpn_keep[128:]] = 1
    rpn_label = rpn_label.view(1, 1, 15 * 38, 71)

    hsicLoss = hsic_loss_layer(weights_last.cuda(), weights_intermediate.cuda(),
                               feat_resBlock3Layer.cuda())

