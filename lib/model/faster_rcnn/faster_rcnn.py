import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision.models as models
from torch.autograd import Variable
import numpy as np
from model.utils.config import cfg
from model.rpn.rpn import _RPN
import pdb
from model.roi_layers import ROIAlign, ROIPool

# from model.roi_pooling.modules.roi_pool import _RoIPooling
# from model.roi_align.modules.roi_align import RoIAlignAvg

from model.rpn.proposal_target_layer_cascade import _ProposalTargetLayer
import time
import pdb
from model.utils.net_utils import _smooth_l1_loss, _crop_pool_layer, _affine_grid_gen, _affine_theta

import warnings
warnings.filterwarnings('ignore')

class _fasterRCNN(nn.Module):
    """ faster RCNN """
    def __init__(self, classes, class_agnostic):
        super(_fasterRCNN, self).__init__()
        self.classes = classes
        self.n_classes = len(classes)
        self.class_agnostic = class_agnostic
        # loss
        self.RCNN_loss_cls = 0
        self.RCNN_loss_bbox = 0

        # define rpn
        self.RCNN_rpn = _RPN(self.dout_base_model)
        self.RCNN_proposal_target = _ProposalTargetLayer(self.n_classes)

        # self.RCNN_roi_pool = _RoIPooling(cfg.POOLING_SIZE, cfg.POOLING_SIZE, 1.0/16.0)
        # self.RCNN_roi_align = RoIAlignAvg(cfg.POOLING_SIZE, cfg.POOLING_SIZE, 1.0/16.0)

        self.RCNN_roi_pool = ROIPool((cfg.POOLING_SIZE, cfg.POOLING_SIZE), 1.0/16.0)
        self.RCNN_roi_align = ROIAlign((cfg.POOLING_SIZE, cfg.POOLING_SIZE), 1.0/16.0, 0)

    def CrossEntropy(self, outputs, targets, temperature=2.0):
        log_softmax_outputs = F.log_softmax(outputs/temperature, dim=1)
        softmax_targets = F.softmax(targets/temperature, dim=1)
        return -(log_softmax_outputs * softmax_targets).sum(dim=1).mean()

    def forward(self, im_data, im_info, gt_boxes, num_boxes):
        batch_size = im_data.size(0)

        im_info = im_info.data
        gt_boxes = gt_boxes.data
        num_boxes = num_boxes.data
        # feed image data to base model to obtain base feature map
        #base_feat = self.RCNN_base(im_data)
        # distillation
        start_feat = im_data
        for i in range(4):
            start_feat = self.RCNN_base[i](start_feat)

        layer1 = self.RCNN_base[4](start_feat)
        layer2 = self.RCNN_base[5](layer1)
        base_feat = self.RCNN_base[6](layer2)

        #Distillation
        dill_layer1 = self.attention1(layer1)
        dill_layer1 = dill_layer1 * layer1
        scale_layer1 = self.scale1(dill_layer1)
        dill_layer2 = self.attention2(layer2)
        dill_layer2 = dill_layer2 * layer2
        scale_layer2 = self.scale2(dill_layer2)
        dill_layer3 = self.attention3(base_feat)
        scale_layer3 = dill_layer3 * base_feat

        # domain invariant
        base_feat_di = self.di(base_feat)
        # domain specific
        base_feat_ds = self.ds(base_feat)

        #Sequential Once
        base_ii = self.di(base_feat_di)
        base_is = self.ds(base_feat_di)
        
        base_si = self.di(base_feat_ds)
        base_ss = self.ds(base_feat_ds)
        
        #pdb.set_trace()
        zero_loss_di_p = F.normalize(base_ii) * F.normalize(base_feat_di)
        zero_loss_di_n = F.normalize(base_is) * F.normalize(base_feat_di)
        
        zero_loss_di_p = torch.exp(torch.sum(zero_loss_di_p, dim=1))
        zero_loss_di_n = torch.exp(torch.sum(zero_loss_di_n, dim=1))
        
        log_result_di = torch.log(zero_loss_di_p / (zero_loss_di_p + zero_loss_di_n)) * -1.0
        zero_loss_di = torch.mean(log_result_di)
        
        zero_loss_ds_n = F.normalize(base_si) * F.normalize(base_feat_ds)
        zero_loss_ds_p = F.normalize(base_ss) * F.normalize(base_feat_ds)
        
        zero_loss_ds_p = torch.exp(torch.sum(zero_loss_ds_p, dim=1))
        zero_loss_ds_n = torch.exp(torch.sum(zero_loss_ds_n, dim=1))
        
        log_result_ds = torch.log(zero_loss_ds_p / (zero_loss_ds_p + zero_loss_ds_n)) * -1.0
        zero_loss_ds = torch.mean(log_result_ds)

        zero_loss = [zero_loss_di, zero_loss_ds]
        
        # feed base feature map tp RPN to obtain rois
        rois, rpn_loss_cls, rpn_loss_bbox = self.RCNN_rpn(base_feat_di, im_info, gt_boxes, num_boxes)

        # if it is training phrase, then use ground trubut bboxes for refining
        if self.training:
            roi_data = self.RCNN_proposal_target(rois, gt_boxes, num_boxes)
            rois, rois_label, rois_target, rois_inside_ws, rois_outside_ws = roi_data

            rois_label = Variable(rois_label.view(-1).long())
            rois_target = Variable(rois_target.view(-1, rois_target.size(2)))
            rois_inside_ws = Variable(rois_inside_ws.view(-1, rois_inside_ws.size(2)))
            rois_outside_ws = Variable(rois_outside_ws.view(-1, rois_outside_ws.size(2)))
        else:
            rois_label = None
            rois_target = None
            rois_inside_ws = None
            rois_outside_ws = None
            rpn_loss_cls = 0
            rpn_loss_bbox = 0

        rois = Variable(rois)
        # do roi pooling based on predicted rois

        if cfg.POOLING_MODE == 'align':
            pooled_feat = self.RCNN_roi_align(base_feat, rois.view(-1, 5))
            pooled_feat_di = self.RCNN_roi_align(base_feat_di, rois.view(-1, 5))

            pooled_feat_ii = self.RCNN_roi_align(base_ii, rois.view(-1, 5))
            pooled_feat_is = self.RCNN_roi_align(base_is, rois.view(-1, 5))

            box_di = torch.mean(pooled_feat_di.reshape(pooled_feat_di.shape[0], pooled_feat_di.shape[1], pooled_feat_di.shape[2] * pooled_feat_di.shape[3]), -1)
            box_ii = torch.mean(pooled_feat_ii.reshape(pooled_feat_ii.shape[0], pooled_feat_ii.shape[1], pooled_feat_ii.shape[2] * pooled_feat_ii.shape[3]), -1)
            box_is = torch.mean(pooled_feat_is.reshape(pooled_feat_is.shape[0], pooled_feat_is.shape[1], pooled_feat_is.shape[2] * pooled_feat_is.shape[3]), -1)

            zero_loss_di_p = F.normalize(box_ii) * F.normalize(box_di)
            zero_loss_di_n = F.normalize(box_is) * F.normalize(box_di)
            
            zero_loss_di_p = torch.exp(torch.sum(zero_loss_di_p, dim=1))
            zero_loss_di_n = torch.exp(torch.sum(zero_loss_di_n, dim=1))
            
            log_result_di = torch.log(zero_loss_di_p / (zero_loss_di_p + zero_loss_di_n)) * -1.0
            box_loss_di = torch.mean(log_result_di)
        elif cfg.POOLING_MODE == 'pool':
            pooled_feat = self.RCNN_roi_pool(base_feat, rois.view(-1,5))
            pooled_feat_di = self.RCNN_roi_align(base_feat_di, rois.view(-1, 5))

        dill_box1 = self.RCNN_roi_align(scale_layer1, rois.view(-1, 5))
        dill_box2 = self.RCNN_roi_align(scale_layer2, rois.view(-1, 5))
        dill_box3 = self.RCNN_roi_align(scale_layer3, rois.view(-1, 5))

        dill_box1_mean = torch.mean(dill_box1.reshape(dill_box1.shape[0], dill_box1.shape[1], dill_box1.shape[2] * dill_box1.shape[3]), -1)
        dill_box2_mean = torch.mean(dill_box2.reshape(dill_box2.shape[0], dill_box2.shape[1], dill_box2.shape[2] * dill_box2.shape[3]), -1)
        dill_box3_mean = torch.mean(dill_box3.reshape(dill_box3.shape[0], dill_box3.shape[1], dill_box3.shape[2] * dill_box3.shape[3]), -1)

        cls_score_box1 = self.RCNN_cls_score1(dill_box1_mean)
        #cls_prob_box1 = F.softmax(cls_score_box1, 1)

        cls_score_box2 = self.RCNN_cls_score2(dill_box2_mean)
        #cls_prob_box2 = F.softmax(cls_score_box2, 1)

        cls_score_box3 = self.RCNN_cls_score3(dill_box3_mean)
        #cls_prob_box3 = F.softmax(cls_score_box3, 1)

        # feed pooled features to top model
        pooled_feat = self._head_to_tail(pooled_feat)
        pooled_feat_di = self._head_to_tail(pooled_feat_di)

        # compute bbox offset
        bbox_pred = self.RCNN_bbox_pred(pooled_feat)
        bbox_pred_di = self.RCNN_bbox_pred(pooled_feat_di)
        if self.training and not self.class_agnostic:
            # select the corresponding columns according to roi labels
            bbox_pred_view = bbox_pred.view(bbox_pred.size(0), int(bbox_pred.size(1) / 4), 4)
            bbox_pred_select = torch.gather(bbox_pred_view, 1, rois_label.view(rois_label.size(0), 1, 1).expand(rois_label.size(0), 1, 4))
            bbox_pred = bbox_pred_select.squeeze(1)
            # select the corresponding columns according to roi labels
            bbox_pred_view = bbox_pred_di.view(bbox_pred_di.size(0), int(bbox_pred_di.size(1) / 4), 4)
            bbox_pred_select = torch.gather(bbox_pred_view, 1, rois_label.view(rois_label.size(0), 1, 1).expand(rois_label.size(0), 1, 4))
            bbox_pred_di = bbox_pred_select.squeeze(1)

        # compute object classification probability
        cls_score = self.RCNN_cls_score(pooled_feat)
        cls_prob = F.softmax(cls_score, 1)

        # compute object classification probability
        cls_score_di = self.RCNN_cls_score(pooled_feat_di)
        cls_prob_di = F.softmax(cls_score_di, 1)

        teacher_output = cls_score_di.detach()
        teacher_feature = base_feat_di.detach()

        RCNN_loss_cls = 0
        RCNN_loss_bbox = 0

        RCNN_loss_cls_di = 0
        RCNN_loss_bbox_di = 0

        Dill_loss = 0.0
        if self.training:
            # classification loss
            RCNN_loss_cls = F.cross_entropy(cls_score, rois_label)

            # bounding box regression L1 loss
            RCNN_loss_bbox = _smooth_l1_loss(bbox_pred, rois_target, rois_inside_ws, rois_outside_ws)

            # classification loss
            RCNN_loss_cls_di = F.cross_entropy(cls_score_di, rois_label)

            # bounding box regression L1 loss
            RCNN_loss_bbox_di = _smooth_l1_loss(bbox_pred_di, rois_target, rois_inside_ws, rois_outside_ws)

            # distillation loss
            Dill_loss = F.cross_entropy(cls_score_box1, rois_label) + F.cross_entropy(cls_score_box2, rois_label) + F.cross_entropy(cls_score_box3, rois_label)
            Dill_loss = Dill_loss * 0.3 * 0.5
            Dill_loss += (self.CrossEntropy(cls_score_box1, teacher_output) + self.CrossEntropy(cls_score_box2, teacher_output) + self.CrossEntropy(cls_score_box3, teacher_output)) * 0.3 * 0.5

            Dill_feat1 = torch.dist(self.transform_layer1(scale_layer1), teacher_feature) / (teacher_feature.shape[2] * teacher_feature.shape[3])
            Dill_feat2 = torch.dist(self.transform_layer2(scale_layer2), teacher_feature) / (teacher_feature.shape[2] * teacher_feature.shape[3])
            Dill_feat3 = torch.dist(self.transform_layer3(scale_layer3), teacher_feature) / (teacher_feature.shape[2] * teacher_feature.shape[3])

            Dill_loss += (Dill_feat1 + Dill_feat2 + Dill_feat3) * 0.3 * 0.5


        cls_prob_base = cls_prob.view(batch_size, rois.size(1), -1)
        bbox_pred_base = bbox_pred.view(batch_size, rois.size(1), -1)

        cls_prob_di = cls_prob_di.view(batch_size, rois.size(1), -1)
        bbox_pred_di = bbox_pred_di.view(batch_size, rois.size(1), -1)

        cls_prob = [cls_prob_base, cls_prob_di]
        bbox_pred = [bbox_pred_base, bbox_pred_di]

        zero_loss.append(RCNN_loss_cls_di)
        zero_loss.append(RCNN_loss_bbox_di)
        zero_loss.append(box_loss_di)
        zero_loss.append(Dill_loss)

        return rois, cls_prob, bbox_pred, rpn_loss_cls, rpn_loss_bbox, RCNN_loss_cls, RCNN_loss_bbox, rois_label, zero_loss

    def _init_weights(self):
        def normal_init(m, mean, stddev, truncated=False):
            """
            weight initalizer: truncated normal and random normal.
            """
            # x is a parameter
            if truncated:
                m.weight.data.normal_().fmod_(2).mul_(stddev).add_(mean) # not a perfect approximation
            else:
                m.weight.data.normal_(mean, stddev)
                m.bias.data.zero_()

        normal_init(self.RCNN_rpn.RPN_Conv, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_rpn.RPN_cls_score, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_rpn.RPN_bbox_pred, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_cls_score, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_bbox_pred, 0, 0.001, cfg.TRAIN.TRUNCATED)

    def create_architecture(self):
        self._init_modules()
        self._init_weights()
