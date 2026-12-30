import sys
sys.insert.path(1,'./')

import os
import gc
import torch
import numpy as np
import skimage.io as skio
from sklearn.utils import shuffle
from skimage.transform import resize


def processFrame(img_path, 
                 H=128, 
                 W=128):

    """
    Function to Read the Frame and Preprocess them.

    INPUTS:-
    1) img_path: Path to the image

    OUTPUTS:-
    1) frame: Preprocessed image of Dimensions - (3xHxW)
    """
    if(H != 200 and W != 200):
        frame = np.transpose(resize(skio.imread(img_path),(H,W)),(2,0,1))
    else:
        frame = np.transpose(skio.imread(img_path),(2,0,1))
    return (frame-np.min(frame,axis=(1,2),keepdims=True))/(np.max(frame,axis=(1,2),keepdims=True)-np.min(frame,axis=(1,2),keepdims=True))


def processFolder(folderPath,
                  numFrames=64,
                  sample=0,
                  H=128,
                  W=128):

    """
    Function to process entire gesture sample stored inside a folder

    INPUTS:-
    1) folderPath: Path to the folder
    2) numFrames: Total number of frames in the input video (Default fixed @ 64 frames)
    3) sample: If 1 then sampling, else full video
    4) sampleMethod: Sampling method
    5) H: Resizing height
    6) W: Resizing width
    7) transform: Transformation to be applied over frames

    OUTPUTS:-
    1) gestTensor: Torch tensor of shape [3 x numFrames x 200 x 200] (Channel as the first dimension)
    """

    gestTensor = []
    totalFrames = 64 # Total number of frames

    if(sample == 0):
        for frameIdx, frameName in enumerate(sorted(os.listdir(folderPath))):
            gestTensor.append(processFrame(folderPath+'/'+frameName,H=H,W=W))

    if(sample == 1):
        frameNames = sorted(os.listdir(folderPath))
        frameNumbers = list(np.int32(np.round(np.linspace(0,totalFrames-1,numFrames))))

        for idx in frameNumbers:
            gestTensor.append(processFrame(folderPath+'/'+frameNames[idx],H=H,W=W))

    return torch.Tensor(np.transpose(np.array(gestTensor),(1,0,2,3)))


class scutDataset(torch.utils.data.Dataset):

    """
    Dataset class for SCUT-DHGA
    """

    def __init__(self,
                 dataDir='./_data/scut-dhga',
                 mode='train',
                 splitSize=0.2,
                 numFrames=64,
                 sample=0,
                 H=128,
                 W=128,
                 randomState=42):
        
        self.dataDir = dataDir # Path to the data directory
        self.mode = mode # mode: ['train','val','test']
        self.splitSize = splitSize # splitSize
        self.randomState = randomState # The randomState/randomSeed to be used for actionLabel division
        self.totalGestures = 6 # Total number of gestures

        assert not(self.mode == 'val' and self.splitSize == 0.0), "No validation split"

        self.numFrames = numFrames # Total frames to be used
        self.sample = sample # Perform sampling is sample=1
        self.H = H # Height of the rescaled input frame
        self.W = W # Width of the rescaled input frame

        self.folderList = [] # List to store path of data folders
        self.y_id = [] # List to store subject IDs
        self.y_gid = [] # List to store gesture IDs

        gestureLabels = shuffle(np.arange(0,self.totalGestures),
                                random_state=self.randomState)
        gestureTrainLabels = gestureLabels[:int(self.totalGestures/2)]
        gestureTestLabels = gestureLabels[int(self.totalGestures/2):]
 
        if(self.mode == 'train'):
            numSubjects = 143
            numInstances = 10
            for subject_id in range(numSubjects):

                print('--------------------------------------------')
                print('Processing train subject: '+str(subject_id))
                    
                for gesture_id, gesture_val in enumerate(gestureTrainLabels):
                    for instance_id in range(int(numInstances-splitSize*numInstances)): # Train split
                        folderName = self.dataDir + '/1_1_'+str(subject_id)+'_'+str(gesture_val)+'_'+str(instance_id)+'/' # Name of the folder
                        self.folderList.append(processFolder(folderName,
                                                             numFrames=self.numFrames,
                                                             sample=self.sample,
                                                             H=self.H,
                                                             W=self.W))
                        self.y_id.append(subject_id)
                        self.y_gid.append(gesture_id)  


        if(self.mode == 'val'):
            numSubjects = 143
            numInstances = 10
            for subject_id in range(numSubjects):    

                print('--------------------------------------------')
                print('Processing validation subject: '+str(subject_id))
                
                for gesture_id, gesture_val in enumerate(gestureTrainLabels):
                    for instance_id in range(int(numInstances-splitSize*numInstances),numInstances): # Validation split
                        folderName = self.dataDir + '/1_1_'+str(subject_id)+'_'+str(gesture_val)+'_'+str(instance_id) # Name of the folder
                        self.folderList.append(processFolder(folderName,
                                                            numFrames=self.numFrames,
                                                            sample=self.sample,
                                                            H=self.H,
                                                            W=self.W))
                        self.y_id.append(subject_id)
                        self.y_gid.append(gesture_id)


        if(self.mode == 'test'):
            numSubjects = 50
            numInstances = 10
            numSessions = 2
            for subject_id in range(numSubjects):

                print('--------------------------------------------')
                print('Processing testing subject: '+str(subject_id))
                
                for gesture_id, gesture_val in enumerate(gestureTrainLabels):
                    for sessionID in [1,2]:
                        for instance_id in range(numInstances):
                            folderName = self.dataDir + '/2_'+str(sessionID)+'_'+str(subject_id)+'_'+str(gesture_val)+'_'+str(instance_id) # Name of the folder                       
                            self.folderList.append(processFolder(folderName,
                                                                numFrames=self.numFrames,
                                                                sample=self.sample,
                                                                H=self.H,
                                                                W=self.W))
                            self.y_id.append(subject_id)
                            self.y_gid.append(gesture_id)


        if(self.mode != 'test'):
            self.folderList, self.y_id, self.y_gid = shuffle(self.folderList,
                                                             self.y_id,
                                                             self.y_gid,
                                                             random_state=42) # shuffling
    
    def __len__(self):
        return len(self.folderList)
    
    def __getitem__(self, idx):
        return {'data':torch.Tensor(self.folderList[idx]),
                'catLabel':torch.tensor(self.y_gid[idx]).type(torch.LongTensor),
                'idLabel':torch.tensor(self.y_id[idx]).type(torch.LongTensor)}
    
    def __getLabels__(self):
        return np.array(self.y_gid), np.array(self.y_id)


if __name__ == "__main__":
    dataset = scutDataset(mode='train',
                          sample=1,
                          numFrames=3)
    print(dataset.__len__())
    del(dataset)
    gc.collect()

    dataset = scutDataset(mode='val',
                          sample=1,
                          numFrames=3)
    print(dataset.__len__())
    del(dataset)
    gc.collect()

    dataset = scutDataset(mode='test',
                          sample=1,
                          numFrames=3)
    print(dataset.__len__())
    del(dataset)
    gc.collect()