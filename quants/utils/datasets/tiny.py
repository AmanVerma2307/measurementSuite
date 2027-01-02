import sys
sys.path.insert(1,'./')

import gc
import torch
import einops
import numpy as np
from sklearn.utils import shuffle

class tinyDataset(torch.utils.data.Dataset):

    """
    Dataset class for TinyRadar dataset
    """

    def __init__(self,
                 dataDir='./_data/tinyradar',
                 mode='train',
                 splitSize=0.2,
                 randomState=42):

        self.dataDir = dataDir # Path to the data directory
        self.mode = mode # mode: ['train','val','test']
        self.splitSize = splitSize # splitSize
        self.randomState = randomState # The randomState/randomSeed to be used for actionLabel division
        self.totalGestures = 11 # Total number of gestures

        frame_len = 5
        doppler_size = 32
        range_size = 492
        total_instances = 105

        people = ['0_1','1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','23','24','25']
        gestureLabels = ["PinchIndex", 
                         "PalmTilt", 
                         "FingerSlider", 
                         "PinchPinky", 
                         "SlowSwipeRL", 
                         "FastSwipeRL", 
                         "Push", 
                         "Pull", 
                         "FingerRub", 
                         "Circle", 
                         "PalmHold"]

        gestureLabels = shuffle(gestureLabels,
                                random_state=self.randomState)
        gestureTrainLabels = gestureLabels[:int(self.totalGestures/2)+1]
        gestureTestLabels = gestureLabels[int(self.totalGestures/2)+1:]

        self.collector = []
        self.y = []
        self.yid = []

        if(self.mode == 'train'):
            for gdx, gesture_name in enumerate(gestureTrainLabels):
                for pdx, person in enumerate(people):
                    print('Processing Gesture: '+str(gdx)+' & ID: '+str(pdx))
                    path = self.dataDir+"/"+"p"+person+"/"+gesture_name+"_"+"1s_"+"wl32_doppl.npy"
                    gestureSeq = np.load(path)
                    for numInstance, instance in enumerate(gestureSeq):
                        if((numInstance+1) < (1-self.splitSize)*total_instances):
                            self.collector.append(einops.rearrange(instance,'t h w c -> c t h w'))
                            self.y.append(gdx)
                            self.yid.append(pdx)
                        else:
                            break  

        if(self.mode == 'val'):
            for gdx, gesture_name in enumerate(gestureTrainLabels):
                for pdx, person in enumerate(people):
                    print('Processing Gesture: '+str(gdx)+' & ID: '+str(pdx))
                    path = self.dataDir+"/"+"p"+person+"/"+gesture_name+"_"+"1s_"+"wl32_doppl.npy"
                    gestureSeq = np.load(path)
                    for numInstance, instance in enumerate(gestureSeq):
                        if((numInstance+1) < (1-self.splitSize)*total_instances):
                            pass
                        else:
                            self.collector.append(einops.rearrange(instance,'t h w c -> c t h w'))
                            self.y.append(gdx)
                            self.yid.append(pdx)

        if(self.mode == 'test'):
            for gdx, gesture_name in enumerate(gestureTestLabels):
                for pdx, person in enumerate(people):
                    print('Processing Gesture: '+str(gdx)+' & ID: '+str(pdx))
                    path = self.dataDir+"/"+"p"+person+"/"+gesture_name+"_"+"1s_"+"wl32_doppl.npy"
                    gestureSeq = np.load(path)
                    for numInstance, instance in enumerate(gestureSeq):
                        self.collector.append(einops.rearrange(instance,'t h w c -> c t h w'))
                        self.y.append(gdx)
                        self.yid.append(pdx)

        if(self.mode in ['train','val']):
            self.collector, self.y, self.yid = shuffle(self.collector,
                                                       self.y,
                                                       self.yid,
                                                       random_state=self.randomState)
    
    def __len__(self):
        return len(self.collector)
    
    def __getitem__(self, idx):
        return {'data':torch.Tensor(self.collector[idx]),
                'catLabel':torch.tensor(self.y[idx]).type(torch.LongTensor),
                'idLabel':torch.tensor(self.yid[idx]).type(torch.LongTensor)}
    
    def __getLabels__(self):
        return np.array(self.y), np.array(self.yid)


if __name__ == "__main__":

    dataset = tinyDataset(mode='train')
    print(dataset.__len__())
    del(dataset)
    gc.collect()

    dataset = tinyDataset(mode='val')
    print(dataset.__len__())
    del(dataset)
    gc.collect()

    dataset = tinyDataset(mode='test')
    print(dataset.__len__())

    dataLoader = torch.utils.data.DataLoader(dataset,
                                             batch_size=8,
                                             shuffle=True,
                                             drop_last=False)
    device = torch.device('cuda:0')
    for batch_idx, data in enumerate(dataLoader):
        if(batch_idx < 2):
            print(data['data'].to(device).size(),
                    data['catLabel'].to(device).size(),
                    data['idLabel'].to(device).size())
            print(data['idLabel'].detach().cpu().numpy())

