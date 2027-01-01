import random
import torch
import numpy as np
from model import *
from epochs.epoch import *
from loss.icgd import *
from utils.parser import parse
from utils.lrScheduler import getScheduler
from utils.datasets.data import *
from utils.datasets.ntu60 import *
from utils.datasets.scut import *
from utils.datasets.tiny import *
from utils.datasets.soli import *
from utils.optimizer import getOptimizer

args = parse()

if(args.reproducibility == 1):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False

if(args.trackMetrics == 1):
    wandb.init(project='dgbqaCodebase',name=args.exp_name)

if(args.dataset == 'soli'):
    input_dim = 32
    patch_size = (5,5,5)
    T = 40
    H = 32
    W = 32
    C = 4
    d_model = args.d_model
    dff = args.dff
    num_heads = args.res3dvivit_heads
    num_encoders = args.num_encoders
    rate = 0.1
    G = 11
    I = 10
    if(args.unseenQuants == 1):
        G=(int(G/2)+1)

if(args.dataset == 'tiny'):
    T = 5
    H = 32
    W = 492
    C = 2
    I = 26
    G = 11
    if(args.unseenQuants == 1):
        G=(int(G/2)+1)

if(args.dataset == 'scut'):
    T = args.scut_numFrames
    H = args.scut_sizeH
    W = args.scut_sizeW
    C = 3
    I = 143
    G = 6
    if(args.unseenQuants == 1):
        G=int(G/2)

if(args.dataset in ['ntu_60', 'ntu_120']):
    T = args.ntu_numFrames
    H = None
    W = None
    C = None

    if(args.dataset == 'ntu_60'):
        G = 6
    if(args.unseenQuants == 1):
        G=int(G/2)
        I = 40

    if(args.dataset == 'ntu_120'):
        G = 4
        I = 69

if(args.unseenQuants == 0):
    train_dataLoader, test_dataLoader = dataLoader(args)

if(args.unseenQuants == 1):

    if(args.dataset == 'ntu_60'):
        trainDataset = ntu60Dataset(mode='train',
                                    numFrames=args.ntu_numFrames,
                                    randomState=args.seed)
        testDataset = ntu60Dataset(mode='val',
                                   numFrames=args.ntu_numFrames,
                                   randomState=args.seed)
    if(args.dataset == 'scut'):
        trainDataset = scutDataset(mode='train',
                                   numFrames=args.scut_numFrames,
                                   sample=args.scut_sample,
                                   randomState=args.seed)
        testDataset = scutDataset(mode='val',
                                  numFrames=args.scut_numFrames,
                                  sample=args.scut_sample,
                                  randomState=args.seed)
    if(args.dataset == 'tiny'):
        trainDataset = tinyDataset(mode='train',
                                   randomState=args.seed)
        testDataset = tinyDataset(mode='val',
                                  randomState=args.seed)

    if(args.dataset == 'soli'):
        trainDataset = soliDataset(mode='train',
                                   randomState=args.seed)
        testDataset = soliDataset(mode='val',
                                  randomState=args.seed)
        
    train_dataLoader = torch.utils.data.DataLoader(trainDataset,
                                                   batch_size=args.batch_size,
                                                   shuffle=True,
                                                   drop_last=False)
    test_dataLoader = torch.utils.data.DataLoader(testDataset,
                                                  batch_size=args.batch_size,
                                                  shuffle=True,
                                                  drop_last=False)

model = quantModel(args,
                   T=T,
                   H=H,
                   W=W,
                   C=C,
                   G=G,
                   I=I)

if(args.multi_gpu == 0):
    device = torch.device(args.device)
criterion_hgr = torch.nn.CrossEntropyLoss()
criterion_id = torch.nn.CrossEntropyLoss()
criterion_icgd = icgdLossIterator(G,I)
criterion_icgd.requires_grad_ = False

model = model.to(device)
if(args.trackMetrics == 1):
    wandb.watch(model,criterion_id,log="all",log_freq=1)

optimizer = getOptimizer(args, model)
scheduler = getScheduler(optimizer,args)

train_metrics, val_metrics = train_val(train_dataLoader,
                                       test_dataLoader,
                                       model,
                                       optimizer,
                                       criterion_hgr,
                                       criterion_id,
                                       criterion_icgd,
                                       args,
                                       scheduler)

np.savez_compressed('./_store/modelHistory/'+args.exp_name+'_trainMetrics.npz',np.array(train_metrics))
np.savez_compressed('./_store/modelHistory/'+args.exp_name+'_valMetrics.npz',np.array(val_metrics))
 