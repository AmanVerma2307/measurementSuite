import sys
sys.path.insert(1,'./')

import gc
import torch
import numpy as np
from sklearn.utils import shuffle


class soliDataset(torch.utils.data.Dataset):

    """
    Soli dataset class for unseen category quantification
    """

    def __init__(self,
                 mode='train',
                 splitSize=0.2,
                 randomState=42):

        self.mode = mode # mode: ['train','val','test']
        self.splitSize = splitSize # splitSize
        self.randomState = randomState # The randomState/randomSeed to be used for actionLabel division
        self.totalGestures = 11 # Total number of gestures
        self.totalSubjects = 10 # Total number of subjects
        self.totalInstances = 25 # Total number of instances

        X_train = np.transpose(np.load('./_data/soli/data/X_train_DGBQA-Seen_SOLI.npz')['arr_0'],(0,4,1,2,3))
        X_dev = np.transpose(np.load('./_data/soli/data/X_dev_DGBQA-Seen_SOLI.npz')['arr_0'],(0,4,1,2,3))
        y_train = np.load('./_data/soli/data/y_train_DGBQA-Seen_SOLI.npz')['arr_0']
        y_dev = np.load('./_data/soli/data/y_dev_DGBQA-Seen_SOLI.npz')['arr_0']
        y_train_id = np.load('./_data/soli/data/y_train_id_DGBQA-Seen_SOLI.npz')['arr_0']
        y_dev_id = np.load('./_data/soli/data/y_dev_id_DGBQA-Seen_SOLI.npz')['arr_0']

        X = list(X_train)+list(X_dev)
        y = list(y_train)+list(y_dev)
        yid = list(y_train_id)+list(y_dev_id)
        del(X_train,X_dev,y_train,y_dev,y_train_id,y_dev_id)
        gc.collect()

        xArranged = []
        yArranged = []
        yidArranged = []

        for gid in range(self.totalGestures):
            for id in range(self.totalSubjects):
                for currIdx, gestureSeq in enumerate(X):
                    if(y[currIdx]==gid and yid[currIdx]==id):
                        xArranged.append(gestureSeq)
                        yArranged.append(gid)
                        yidArranged.append(id)

        gestureLabels = shuffle(np.arange(self.totalGestures),random_state=self.randomState)
        gestureTrainLabels = gestureLabels[:int(self.totalGestures/2)+1]
        gestureTestLabels = gestureLabels[int(self.totalGestures/2)+1:]

        self.collector = []
        self.y = []
        self.yid = []

        if(self.mode=='train'):
            for gIdx, gVal in enumerate(gestureTrainLabels):
                for Idx in range(self.totalSubjects):
                    print('Processing Gesture: '+str(gIdx)+' & ID: '+str(Idx))
                    instanceCntr=0 # To track the number of instances
                    for currIdx, gestureSeq in enumerate(xArranged):
                        if(yArranged[currIdx]==gVal and yidArranged[currIdx]==Idx):
                            if(instanceCntr <= int(self.totalInstances*(1-self.splitSize))):
                                self.collector.append(gestureSeq)
                                self.y.append(gIdx)
                                self.yid.append(Idx)
                            else:
                                break

        if(self.mode=='val'):
            for gIdx, gVal in enumerate(gestureTrainLabels):
                for Idx in range(self.totalSubjects):
                    print('Processing Gesture: '+str(gIdx)+' & ID: '+str(Idx))
                    instanceCntr=0 # To track the number of instances
                    for currIdx, gestureSeq in enumerate(xArranged):
                        if(yArranged[currIdx]==gVal and yidArranged[currIdx]==Idx):
                            instanceCntr=instanceCntr+1
                            if(instanceCntr > int(self.totalInstances*(1-self.splitSize))):
                                self.collector.append(gestureSeq)
                                self.y.append(gIdx)
                                self.yid.append(Idx)
                                instanceCntr=instanceCntr+1
                            else:
                                pass

        if(self.mode=='test'):
            for gIdx, gVal in enumerate(gestureTestLabels):
                for Idx in range(self.totalSubjects):
                    print('Processing Gesture: '+str(gIdx)+' & ID: '+str(Idx))
                    for currIdx, gestureSeq in enumerate(xArranged):
                        if(yArranged[currIdx]==gVal and yidArranged[currIdx]==Idx):
                            self.collector.append(gestureSeq)
                            self.y.append(gIdx)
                            self.yid.append(Idx)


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
