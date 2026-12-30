import argparse
import numpy as np
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument('--valRatio',
                    type=float,
                    default=0.2,
                    help='Amount of training samples to be used for validation, to be selected from two values: [0.2, 0.4]')
parser.add_argument('--testingIDratio',
                    type=float,
                    default=0.5,
                    help='If test h old out is False, then the ratio of testing identities to total identites')
args = parser.parse_args()

####### Defining Essentials
def dataGenerator(args):

    ###### Defining Variables and Constants
    X_train = []
    y_train = []
    y_train_id = []
    X_test_ns = []
    y_test_ns = []
    y_test_id_ns = []

    dataset_path = './Datasets//TinyRadar/data_feat'

    frame_len = 5 # Number of Frames in the Input
    doppler_size = 32
    range_size = 492
    total_instances = 105

    people = ['0_1','1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','23','24','25']
    gestures = ["PinchIndex", "PalmTilt", "FingerSlider", "PinchPinky", "SlowSwipeRL", "FastSwipeRL", "Push", "Pull", "FingerRub", "Circle", "PalmHold"]

    train_people = people[:int((1-args.testingIDratio)*len(people))]
    test_people = people[-int((args.testingIDratio)*len(people)):]

    ####### Iterating over the Dataset
    print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')

    for gdx, gesture_name in enumerate(gestures): # Iterating over different gestures

        for pdx, person in enumerate(people): # Iterating over different users

            path = dataset_path+"/"+"p"+person+"/"+gesture_name+"_"+"1s_"+"wl32_doppl.npy" # Defining Gesture feature file's path
            Gesture_Sequences = np.load(path) # Current Gesture
            Gesture_Sequences = shuffle(Gesture_Sequences) # Shuffling the gesture instances to get a random

            g_count = 0 # For Counting Number of appended gestures
            for gesture_instance in Gesture_Sequences:

                ##### Training Storage
                if(person in train_people): # Considering 60% of the data of a person in training 

                    X_train.append(gesture_instance)
                    y_train.append(gdx)
                    y_train_id.append(pdx)
                    g_count = g_count+1

                ##### Testing Storage
                else: # Considering the remaining 40% of the data of a person in testing
                    X_test_ns.append(gesture_instance)
                    y_test_ns.append(gdx)
                    y_test_id_ns.append(pdx - len(train_people)) # Index counting starting from 0
                    g_count = g_count+1

            print('Gesture '+str(gesture_name)+' done for person: '+person)
        
        print('++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')

    ######## Creating the Dataset

    ##### Train and validation set
    X_train, y_train, y_train_id = shuffle(np.array(X_train),np.array(y_train),np.array(y_train_id))
    X_train, X_dev, y_train, y_dev, y_train_id, y_dev_id = train_test_split(X_train,
                                                                            y_train,
                                                                            y_train_id,
                                                                            test_size=args.valRatio,
                                                                            random_state=42)

    ##### Test Set
    X_test_ns = np.array(X_test_ns)
    y_test_ns = np.array(y_test_ns)
    y_test_id_ns = np.array(y_test_id_ns)

    X_test, y_test, y_test_id = shuffle(X_test_ns,y_test_ns,y_test_id_ns)

    print(X_train.shape)
    print(X_dev.shape)
    print(X_test.shape)
    print(y_train.shape)
    print(y_dev.shape)
    print(y_test.shape)
    print(y_train_id.shape)
    print(y_dev_id.shape)
    print(y_test_id.shape)

    ######## Saving the Dataset
    np.savez_compressed('./Datasets/tiny-idf/x_train_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',X_train)
    np.savez_compressed('./Datasets/tiny-idf/y_train_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_train)
    np.savez_compressed('./Datasets/tiny-idf/y_train_id_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_train_id)

    np.savez_compressed('./Datasets/tiny-idf/x_dev_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',X_dev)
    np.savez_compressed('./Datasets/tiny-idf/y_dev_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_dev)
    np.savez_compressed('./Datasets/tiny-idf/y_dev_id_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_dev_id)

    np.savez_compressed('./Datasets/tiny-idf/x_test_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',X_test)
    np.savez_compressed('./Datasets/tiny-idf/y_test_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_test)
    np.savez_compressed('./Datasets/tiny-idf/y_test_id_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_test_id)

    np.savez_compressed('./Datasets/tiny-idf/x_test_ns_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',X_test_ns)
    np.savez_compressed('./Datasets/tiny-idf/y_test_ns_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_test_ns)
    np.savez_compressed('./Datasets/tiny-idf/y_test_id_ns_idf-pt'+str(int(args.testingIDratio*10))+'-pt'+str(int(args.valRatio*10))+'_tiny.npz',y_test_id_ns)

if __name__ == "__main__":
    dataGenerator(args)
    dataGenerator(args)