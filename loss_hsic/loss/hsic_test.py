import torch
import torch.nn as nn
import numpy as np


def to_numpy(x):
    return x.clone().detach().cpu().numpy()


class HSIC(nn.Module):
    """
    batch size >3
    """
    def __init__(self, sigma_x, sigma_y=None, algorithm='unbiased',
                 reduction=None):
        super(HSIC, self).__init__()
        # device, cpu or gpu
        self.device = None
        # bandwidth
        if sigma_y is None:
            sigma_y = sigma_x
        self.sigma_x = sigma_x
        self.sigma_y = sigma_y
        # estimator
        if algorithm == 'biased':
            self.estimator = self.biased_estimator
        elif algorithm == 'unbiased':
            self.estimator = self.unbiased_estimator
        else:
            raise ValueError('invalid estimator: {}'.format(algorithm))

    def _kernel(self, X, sigma):
        # X = X.view(len(X), -1)
        # XX = X @ X.t()
        # X_sqnorms = torch.diag(XX)
        # X_L2 = -2 * XX + X_sqnorms.unsqueeze(1) + X_sqnorms.unsqueeze(0)
        # gamma = 1 / (2 * sigma ** 2)

        # kernel_XX = torch.exp(-gamma * X_L2)
        # return kernel_XX
        # (C, B)
        X = X.transpose(0, 1)
        # (C, B, 1)
        X = torch.unsqueeze(X, 2)
        # (C, B, B)
        XX = torch.matmul(X, torch.transpose(X, 1, 2))
        # X_sqnorms = XX[:,
        #             torch.arange(XX.size()[-1]).to(torch.int),
        #             torch.arange(XX.size()[-1]).to(torch.int)]
        # (C, B)
        X_sqnorms = XX[:,
                    torch.arange(XX.size()[-1]),
                    torch.arange(XX.size()[-1])]
        # (C, B, B)
        X_L2 = -2 * XX + X_sqnorms.unsqueeze(2) + X_sqnorms.unsqueeze(1)
        gamma = 1 / (2 * sigma ** 2)
        # (C, B, B)
        kernel_XX = torch.exp(-gamma * X_L2)

        return kernel_XX

    def _kernel_x(self, X):
        return self._kernel(X, self.sigma_x)

    def _kernel_y(self, Y):
        return self._kernel(Y, self.sigma_y)

    def unbiased_estimator(self, input1, input2):
        # input: (B, C)
        # (C, B, B)
        kernel_XX = self._kernel_x(input1)
        kernel_YY = self._kernel_y(input2)

        # tK = U, tL = V
        # tK, tL关于主对角线对称，主对角线元素为0
        # tK = kernel_XX - torch.diag(kernel_XX)
        # tL = kernel_YY - torch.diag(kernel_YY)
        # (C, B, B)
        tK = kernel_XX - kernel_XX[:,
                         torch.arange(kernel_XX.size()[-1]),
                         torch.arange(kernel_XX.size()[-1])].unsqueeze(1)
        # (C, B, B)
        tL = kernel_YY - kernel_YY[:,
                         torch.arange(kernel_YY.size()[-1]),
                         torch.arange(kernel_YY.size()[-1])].unsqueeze(1)

        N = len(input1)

        # hsic = (
        #         torch.trace(tK @ tL)
        #         + (torch.sum(tK) * torch.sum(tL) / (N - 1) / (N - 2))
        #         - (2 * torch.sum(tK, 0).dot(torch.sum(tL, 0)) / (N - 2))
        # )

        # after reshape:
        #     tK: [F_dim, 1, bs, bs]
        #     tL: [1, F_dim, bs, bs]
        # (C, 1, B, B)
        tK = tK.unsqueeze(1)
        # (1, C, B, B)
        tL = tL.unsqueeze(0)

        # trace_mask = torch.diag(torch.ones(N)).cuda()
        trace_mask = torch.diag(torch.ones(N)).to(self.device)
        # (C, C, B, B)
        temp1 = (torch.matmul(tK, tL) * trace_mask).sum((-2, -1))
        temp2 = tK.sum((-2, -1)) * tL.sum((-2, -1)) / (N - 1) / (N - 2)
        temp3 = (torch.matmul(2 * tK.sum(2).unsqueeze(2), tL.sum(2).unsqueeze(3)) / (N - 2)).squeeze()
        hsic = temp1 + temp2 - temp3
        return hsic / (N * (N - 3))

    def forward(self, input1, input2, **kwargs):
        self.device = input1.device
        return self.estimator(input1, input2)


if __name__ == '__main__':
    """load data"""
    feat1 = np.loadtxt('../jupyter/cache/feat1.txt')
    feat1 = torch.from_numpy(feat1)

    feat2 = np.loadtxt('../jupyter/cache/feat2.txt')
    feat2 = torch.from_numpy(feat2)

    feat1 = feat1[0: 64, :96].cuda()
    feat2 = feat2[0: 64, 96:].cuda()
    sigma_x = 1
    sigma_y = 1
    hsic_metric = HSIC(sigma_x, sigma_y).cuda()
    hsic_indep = hsic_metric(feat1, feat2)


    # def mean_for_same_number(input1, input2):
    #     """
    #     sample size difference is n, calculate mean sample vector of last n+1
    #     samples of input1, instead last n+1 sample of mean sample vector.
    #     args:
    #         input1: tensor, tensor.float
    #             feature matrix with more samples
    #         input2: tensor, tensor.float
    #             feature matrix with less samples
    #     return:
    #         input1: after meaning
    #         input2：do nothing
    #     """
    #     input1_temp = torch.zeros(size=(input2.size())).cuda()
    #     input1_temp[:input2.size()[0] - 1] = input1[:input2.size()[0] - 1]
    #     mean_tensor = input1[input2.size()[0] - 1:].mean(dim=0)
    #     input1_temp[input2.size()[0] - 1] = mean_tensor
    #     input1 = input1_temp
    #
    #     return input1, input2
    #
    #
    # # load uavdt data
    # feat_resBlock4 = torch.load('../jupyter/cache/feat_resBlock4_1.pth').cuda()
    # rois_label = torch.load('../jupyter/cache/rois_label_1.pth').cuda()
    #
    # fg_Num = rois_label.sum()
    # bg_Num = len(rois_label) - fg_Num
    # print('fg sample: {}\nbg sample: {}'.format(fg_Num, bg_Num))
    # print('bs: {}\nf_dim: {}'.format(feat_resBlock4.size()[0], feat_resBlock4.size()[1]))
    #
    # fg_samples = feat_resBlock4[:rois_label.sum()]
    # bg_samples = feat_resBlock4[rois_label.sum():]
    #
    # if fg_samples.size()[0] > bg_samples.size()[0]:
    #     fg_samples, bg_samples = mean_for_same_number(fg_samples, bg_samples)
    # elif fg_samples.size()[0] < bg_samples.size()[0]:
    #     bg_samples, fg_samples = mean_for_same_number(bg_samples, fg_samples)
    #
    # sigma_x = 1
    # sigma_y = 1
    # hsic_metric = HSIC(sigma_x, sigma_y).cuda()
    # hsic_indep = hsic_metric(fg_samples, bg_samples)