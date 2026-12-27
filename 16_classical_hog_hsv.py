"""Runnable Classical ML baseline: HOG + HSV histogram + class-weighted RBF-SVM.
Uses the packaged, fixed dataset/train and dataset/test folders. No CNN or epochs.
"""
from pathlib import Path
import csv, json
import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2hsv
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report

BASE=Path(__file__).resolve().parent; DATA=BASE/'dataset'; OUT=BASE/'outputs'/'classical_hog_hsv'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['A negative','A positive','AB negative','AB positive','B negative','B positive','O negative','O positive']

def extract(path):
    im=Image.open(path).convert('RGB').resize((128,128)); rgb=np.asarray(im,dtype=np.float32)/255.0
    gray=np.asarray(im.convert('L'),dtype=np.float32)/255.0
    h=hog(gray,orientations=9,pixels_per_cell=(8,8),cells_per_block=(2,2),block_norm='L2-Hys',feature_vector=True)
    hsv=rgb2hsv(rgb); hist=[]
    for ch,bins,rng in [(0,16,(0,1)),(1,8,(0,1)),(2,8,(0,1))]:
        v,_=np.histogram(hsv[:,:,ch],bins=bins,range=rng); hist.extend((v/(v.sum()+1e-12)).tolist())
    return np.concatenate([h,np.asarray(hist,dtype=np.float32)])

def load(split):
    X=[]; y=[]
    for i,c in enumerate(CLASSES):
        folder=DATA/split/c
        if not folder.exists(): raise FileNotFoundError(folder)
        for p in sorted(folder.glob('*')):
            if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'):
                X.append(extract(p)); y.append(i)
    return np.asarray(X),np.asarray(y)

def main():
    Xtr,ytr=load('train'); Xte,yte=load('test')
    model=Pipeline([('scale',StandardScaler()),('svm',SVC(kernel='rbf',C=1.0,class_weight='balanced'))]); model.fit(Xtr,ytr); pred=model.predict(Xte)
    cm=confusion_matrix(yte,pred,labels=np.arange(8))
    result={'experiment':'Classical HOG + HSV + RBF-SVM','classifier':'RBF-SVM','C':1.0,'feature_dimensions':int(Xtr.shape[1]),'train_samples':len(ytr),'test_samples':len(yte),'accuracy_percent':round(100*accuracy_score(yte,pred),2),'balanced_accuracy_percent':round(100*balanced_accuracy_score(yte,pred),2),'macro_precision_percent':round(100*precision_score(yte,pred,average='macro',zero_division=0),2),'macro_recall_percent':round(100*recall_score(yte,pred,average='macro',zero_division=0),2),'macro_f1_percent':round(100*f1_score(yte,pred,average='macro',zero_division=0),2),'confusion_matrix':cm.tolist(),'classification_report':classification_report(yte,pred,labels=np.arange(8),target_names=CLASSES,zero_division=0,output_dict=True)}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with open(OUT/'predictions.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['true_label_id','predicted_label_id']); w.writerows(zip(yte,pred))
    print('Classical HOG + HSV complete:',result['accuracy_percent'],'accuracy,',result['macro_f1_percent'],'macro-F1')
    print('Saved:',OUT)
if __name__=='__main__': main()
