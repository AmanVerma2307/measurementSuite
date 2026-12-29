import sys
sys.path.insert(1,'./')

import gc
import pickle
import torch
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from _data.ntu_rgb.utils.tools import *

class ntu60Dataset(torch.utils.data.Dataset):

    """
    Dataset class for unseen categories for NTU-60
    """

    def __init__(self,
                 dataDir='./_data/ntu_rgb/data/',
                 reqFiles='./_data/ntu_rgb/utils/reqFiles',
                 mode='train',
                 splitSize=0.2,
                 numFrames=120,
                 randomState=42
                 ):

        self.dataDir = dataDir # Path to the data directory
        self.mode = mode # mode: ['train','val,'test']
        self.splitSize = splitSize # Splitting ratio of val-to-train data
        self.numFrames = numFrames # Total number of frames to be used
        self.randomState = randomState # Random state to be used for seeding

        with open(reqFiles,"rb") as file:
            reqFiles = pickle.load(file)
        
        self.collector = [] # List to store processed
        self.y = [] # List to store action labels
        self.yid = [] # List to store ID labels

        dataDict =  makeDict()
        self.actionLabels = list(dataDict['ntu_60']['action'].keys())
        self.idLabels = list(dataDict['ntu_60']['id'].keys())

        self.actionLabels = shuffle(self.actionLabels,random_state=self.randomState)
        self.actionLabelsTrain = self.actionLabels[:(int(len(self.actionLabels)/2))]
        self.actionLabelsTest = self.actionLabels[(int(len(self.actionLabels)/2)):]

        if(self.mode == 'train' or self.mode == 'val'):
            for actionIdx, actionVal in enumerate(self.actionLabelsTrain): # Iteration over actions 
                for subjectIdx, subjectVal in enumerate(self.idLabels): # Iteration over subjects

                    print('Processing ActionIdx: '+str(actionIdx+1)+' & SubjectIdx: '+str(subjectIdx+1))
                    
                    for fileIdx, fileName in enumerate(reqFiles):

                        if(fileName in ['S005C002P010R001A049.skeleton', 
                                        'S005C002P018R001A028.skeleton',
                                        'S007C003P027R002A007.skeleton',
                                        'S008C003P007R001A028.skeleton',
                                        'S008C003P025R002A049.skeleton',
                                        'S009C002P017R001A028.skeleton',
                                        'S019C002P042R001A098.skeleton',
                                        'S019C002P042R001A099.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S028C003P046R001A102.skeleton',
                                        'S028C003P046R001A102.skeleton',
                                        'S019C002P042R001A102.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S024C002P067R001A102.skeleton',
                                        'S028C003P046R002A069.skeleton',
                                        'S031C002P067R001A069.skeleton',
                                        'S031C003P082R002A069.skeleton'
                                        ]):
                            pass
                        else:
                            if((actionVal in fileName) and (subjectVal in fileName)):
                                self.collector.append(torch.Tensor(processSkeleton(self.dataDir+str(fileName),
                                                                                   numFrames=self.numFrames)))
                                self.y.append(actionIdx)
                                self.yid.append(subjectIdx)
        
            self.collector, self.y, self.yid = shuffle(self.collector, self.y, self.yid, random_state=randomState)
            self.collector, self.collectorVal, self.y, self.yVal, self.yid, self.yidVal = train_test_split(self.collector,
                                                                                                           self.y,
                                                                                                           self.yid,
                                                                                                           test_size=self.splitSize,
                                                                                                           random_state=randomState)
            if(self.mode == 'val'):
                self.collector = self.collectorVal
                self.y = self.yVal
                self.yid = self.yidVal

                del(self.collectorVal, self.yVal, self.yidVal)
                gc.collect()

        if(mode == 'test'):
            for actionIdx, actionVal in enumerate(self.actionLabelsTest): # Iteration over actions 
                for subjectIdx, subjectVal in enumerate(self.idLabels): # Iteration over subjects

                    print('Processing ActionIdx: '+str(actionIdx+1)+' & SubjectIdx: '+str(subjectIdx+1))
                    
                    for fileIdx, fileName in enumerate(reqFiles):

                        if(fileName in ['S005C002P010R001A049.skeleton', 
                                        'S005C002P018R001A028.skeleton',
                                        'S007C003P027R002A007.skeleton',
                                        'S008C003P007R001A028.skeleton',
                                        'S008C003P025R002A049.skeleton',
                                        'S009C002P017R001A028.skeleton',
                                        'S019C002P042R001A098.skeleton',
                                        'S019C002P042R001A099.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S028C003P046R001A102.skeleton',
                                        'S028C003P046R001A102.skeleton',
                                        'S019C002P042R001A102.skeleton',
                                        'S024C002P067R001A099.skeleton',
                                        'S024C002P067R001A102.skeleton',
                                        'S028C003P046R002A069.skeleton',
                                        'S031C002P067R001A069.skeleton',
                                        'S031C003P082R002A069.skeleton'
                                        ]):
                            pass
                        else:
                            if((actionVal in fileName) and (subjectVal in fileName)):
                                self.collector.append(torch.Tensor(processSkeleton(self.dataDir+str(fileName),
                                                                                    numFrames=self.numFrames)))
                                self.y.append(actionIdx)
                                self.yid.append(subjectIdx)

    def __len__(self):
        return len(self.collector)

    def __getitem__(self,idx):
        return {'data':self.collector[idx],
                'catLabel':self.y[idx],
                'idLabel':self.yid[idx]}

    def __getLabels__(self):
        return np.array(self.y), np.array(self.yid)


if __name__ == "__main__":
    dataset = ntu60Dataset(mode='val')
    print(dataset.__len__())
    device = torch.device('cuda:0')

    dataLoader = torch.utils.data.DataLoader(dataset,
                                             batch_size=8,
                                             shuffle=True,
                                             drop_last=False)

    for batch_idx, data in enumerate(dataLoader):
        if(batch_idx < 2):
            print(data['data'].to(device).size(),
                  data['catLabel'].to(device).size(),
                  data['idLabel'].to(device).size())
            print(data['idLabel'].detach().cpu().numpy())