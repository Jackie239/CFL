# UAV Cross-Domain Detection in IoT-Enabled Environments via Class-Aware Correlation-Controlled Feature Learning

Implementation of the paper:
```
@ARTICLE{11301718,
  author={Feng, Guohao and Wang, Pengda and Xie, Yiran and Shen, Wenzhong and Zeng, Jundong and Shao, Jie},
  journal={IEEE Internet of Things Journal}, 
  title={UAV Cross-Domain Detection in IoT-Enabled Environments via Class-Aware Correlation-Controlled Feature Learning}, 
  year={2026},
  volume={13},
  number={5},
  pages={9177-9191},
  keywords={Correlation;Feature extraction;Autonomous aerial vehicles;Object detection;Road transportation;Kernel;Computational modeling;Representation learning;Predictive models;Training;Cross-domain;domain generalization (DG);feature correlation;uncrewed aerial vehicle (UAV) detection},
  doi={10.1109/JIOT.2025.3645096}}
```

## Preparation

### Create folders

```
cd CFL && mkdir models
```
```
cd CFL && mkdir output
```

### Prerequisites

- torch==1.4.0
- torchvision==0.5.0

Additional dependencies are listed in `requirements.txt`

### Datasets

1. Download the UAVDT dataset from the official site: [[Download link](https://sites.google.com/view/grli-uavdt/%E9%A6%96%E9%A1%B5)]
2. Dataset split information is located at: `data\UAVDT_Faster\ImageSets\Main`

### Pretrained Model

1. Download the pretrained models from: [[Download link](https://pan.baidu.com/s/1W9oDi4VMU3YCfY7S4QvNMw?pwd=ceu2)]
2. Pretrained weights are stored in: `data\pretrained_model`

### Compilation

Compile the cuda dependencies using following simple commands:
```
cd lib
python setup.py build develop
```

## Training

```
python trainval_net_fpn.py --dataset uavdt_2017 --net res101 \
        --epochs 5 \
        --bs 4 \
        --nw 12 \
        --lr 0.001 \
        --lr_decay_step 8 \
        --cuda \
        --useHsic
```
> Note: Batch size must be ≥ 4

## Evaluation

```
python test_net_fpn.py --dataset uavdt_2017 --net res101 \
        --checksession $SESSION \
        --checkepoch $EPOCH \
        --checkpoint $CHECKPOINT \
        --dataset_test uavdt_2017 \
        --cuda
```

## CC Loss & TOPK

CC Loss implementation: `loss_hsic/resBlock3`

TopK selection implementation: `loss_hsic/topK`