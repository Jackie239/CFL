import argparse


"""
Parse input arguments
"""
parser = argparse.ArgumentParser(description='Train a Fast R-CNN network')
parser.add_argument('--dataset', dest='dataset',
                  help='training dataset, uavdt_2017 or visDrone_2019',
                  default='uavdt_2017', type=str)
parser.add_argument('--net', dest='net',
                help='res50, res101, res152, etc',
                default='res50', type=str)
parser.add_argument('--start_epoch', dest='start_epoch',
                  help='starting epoch',
                  default=1, type=int)
parser.add_argument('--epochs', dest='max_epochs',
                  help='number of epochs to train',
                  default=20, type=int)
parser.add_argument('--disp_interval', dest='disp_interval',
                  help='number of iterations to display',
                  default=100, type=int)

parser.add_argument('--save_dir', dest='save_dir',
                  help='directory to save models', default="models",
                  nargs=argparse.REMAINDER)
parser.add_argument('--nw', dest='num_workers',
                  help='number of worker to load data',
                  default=0, type=int)
parser.add_argument('--cuda', dest='cuda',
                  help='whether use CUDA',
                  action='store_true')
parser.add_argument('--mGPUs', dest='mGPUs',
                  help='whether use multiple GPUs',
                  action='store_true')
parser.add_argument('--lscale', dest='lscale',
                  help='whether use large scale',
                  action='store_true')
parser.add_argument('--bs', dest='batch_size',
                  help='batch_size',
                  default=4, type=int)
parser.add_argument('--cag', dest='class_agnostic',
                  help='whether perform class_agnostic bbox regression',
                  action='store_true')

# config optimization
parser.add_argument('--o', dest='optimizer',
                  help='training optimizer',
                  default="sgd", type=str)
parser.add_argument('--lr', dest='lr',
                  help='starting learning rate',
                  default=0.001, type=float)
parser.add_argument('--lr_decay_step', dest='lr_decay_step',
                  help='step to do learning rate decay, unit is epoch',
                  default=5, type=int)
parser.add_argument('--lr_decay_gamma', dest='lr_decay_gamma',
                  help='learning rate decay ratio',
                  default=0.1, type=float)

# set training session
parser.add_argument('--s', dest='session',
                  help='training session',
                  default=1, type=int)

# resume trained model
parser.add_argument('--r', dest='resume',
                  help='resume checkpoint or not',
                  default=False, type=bool)
parser.add_argument('--checksession', dest='checksession',
                  help='checksession to load model',
                  default=1, type=int)
parser.add_argument('--checkepoch', dest='checkepoch',
                  help='checkepoch to load model',
                  default=1, type=int)
parser.add_argument('--checkpoint', dest='checkpoint',
                  help='checkpoint to load model',
                  default=0, type=int)
# log and diaplay
parser.add_argument('--use_tfboard', dest='use_tfboard',
                  help='whether use tensorflow tensorboard',
                  action='store_true')
# >>> extra >>>
# HSIC
parser.add_argument('--useHsic',
                    action='store_true', help='Enable HSIC loss')
parser.add_argument('--lambda_hsic', help='balance loss_at and loss_fpn',
                  default=0.001, type=float)
parser.add_argument('--hsicFormat', help='std or L1',
                  default="L1", type=str)
parser.add_argument('--sigma', help='hsic bandwidth',
                    default=1, type=int)
parser.add_argument('--idx_select',
                    help='the level index of rpn_feature_maps input into HSIC',
                    default="[0,1,2,3]", type=str)
# topK
parser.add_argument('--topK2topK', default=False, type=bool,
                    help='input format of hsic')
parser.add_argument('--ratio_start', default=0.0, type=float,
                    help='start index of topK interval')
parser.add_argument('--ratio_end', default=0.2, type=float,
                    help='end index of topK interval')
parser.add_argument('--convergeFormat', default='max', type=str,
                    help='converge format of last layer weight of topK, '
                         'sum or max')

# data augmentation
parser.add_argument('--augFormat', default="perlinNoise", type=str,
                    help='default or perlinNoise')

# <<< extra <<<