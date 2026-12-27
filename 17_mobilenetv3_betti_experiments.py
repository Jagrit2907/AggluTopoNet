"""Runnable MobileNetV3-Small frozen-feature experiments.
Runs (1) CNN-only and (2) CNN + Betti curves + persistence entropy.
Pretrained backbone is frozen; RBF-SVM is fitted on train features (C=10).
"""
from pathlib import Path
import json,csv,random
import numpy as np, torch, gudhi
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
BASE=Path(__file__).resolve().parent; DATA=BASE/'dataset'; OUT=BASE/'outputs'/'mobilenetv3_betti'; OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['A negative','A positive','AB negative','AB positive','B negative','B positive','O negative','O positive']; SEED=42; DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
def seed():
 random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
def topo_features(fmap,bins=12):
 a=fmap.detach().float().cpu().numpy().mean(axis=0).astype(np.float64); a=(a-a.min())/(a.max()-a.min()+1e-12)
 cc=gudhi.CubicalComplex(top_dimensional_cells=(1-a).ravel(),dimensions=a.shape); cc.persistence(homology_coeff_field=2,min_persistence=0.0); grid=np.linspace(0,1,bins); out=[]
 for dim in (0,1):
  ints=cc.persistence_intervals_in_dimension(dim); finite=[(float(b),float(d)) for b,d in ints if np.isfinite(d) and d>b]
  out.extend([float(sum(b<=t<d for b,d in finite)) for t in grid]); life=np.array([d-b for b,d in finite],dtype=float)
  if len(life) and life.sum()>0:
   p=life/life.sum(); ent=float(-(p*np.log(p+1e-12)).sum()); total=float(life.sum()); mx=float(life.max())
  else: ent=total=mx=0.0
  out.extend([ent,total,mx,float(len(finite))])
 return np.asarray(out,dtype=np.float32)
class Extractor(nn.Module):
 def __init__(self):
  super().__init__(); net=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT); self.features=net.features; self.pool=nn.AdaptiveAvgPool2d((1,1))
  for p in self.parameters(): p.requires_grad=False
  self.eval()
 @torch.inference_mode()
 def forward(self,x):
  fmap=self.features(x); cnn=self.pool(fmap).flatten(1); topo=np.stack([topo_features(z) for z in fmap]); return cnn.cpu().numpy(),topo

def collect(ds,model):
 loader=DataLoader(ds,batch_size=8,shuffle=False,num_workers=0); cs=[];ts=[];ys=[]
 for x,y in loader:
  c,t=model(x.to(DEVICE));cs.append(c);ts.append(t);ys.extend(y.numpy().tolist())
 return np.concatenate(cs),np.concatenate(ts),np.asarray(ys)
def run(name,a,b,ytr,yte):
 clf=Pipeline([('scale',StandardScaler()),('svm',SVC(kernel='rbf',C=10.0,class_weight='balanced'))]);clf.fit(a,ytr);pred=clf.predict(b);cm=confusion_matrix(yte,pred,labels=np.arange(8))
 r={'experiment':name,'backbone':'MobileNetV3-Small pretrained, frozen','classifier':'RBF-SVM','C':10.0,'feature_dimensions':int(a.shape[1]),'train_samples':len(ytr),'test_samples':len(yte),'accuracy_percent':round(100*accuracy_score(yte,pred),2),'balanced_accuracy_percent':round(100*balanced_accuracy_score(yte,pred),2),'macro_precision_percent':round(100*precision_score(yte,pred,average='macro',zero_division=0),2),'macro_recall_percent':round(100*recall_score(yte,pred,average='macro',zero_division=0),2),'macro_f1_percent':round(100*f1_score(yte,pred,average='macro',zero_division=0),2),'confusion_matrix':cm.tolist(),'classification_report':classification_report(yte,pred,labels=np.arange(8),target_names=CLASSES,zero_division=0,output_dict=True)}
 key=name.lower().replace(' ','_').replace('+','plus');(OUT/f'{key}_metrics.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
 with open(OUT/f'{key}_predictions.csv','w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['true_label_id','predicted_label_id']);w.writerows(zip(yte,pred))
 return r
def main():
 seed(); tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);tr=datasets.ImageFolder(DATA/'train',transform=tf);te=datasets.ImageFolder(DATA/'test',transform=tf)
 if tr.classes!=te.classes or tr.classes!=CLASSES: raise ValueError(f'Unexpected class order: {tr.classes}')
 model=Extractor().to(DEVICE).eval();print(f'Extracting MobileNetV3-Small features on {DEVICE}; train={len(tr)}, test={len(te)}')
 c1,t1,y1=collect(tr,model);c2,t2,y2=collect(te,model);np.savez_compressed(OUT/'features.npz',cnn_train=c1,topo_train=t1,y_train=y1,cnn_test=c2,topo_test=t2,y_test=y2)
 rs=[run('MobileNetV3 CNN Baseline',c1,c2,y1,y2),run('MobileNetV3 + Betti Curves + Persistence Entropy',np.hstack([c1,t1]),np.hstack([c2,t2]),y1,y2)]
 with open(OUT/'comparison.csv','w',newline='',encoding='utf-8') as f:
  fields=['experiment','feature_dimensions','accuracy_percent','balanced_accuracy_percent','macro_f1_percent'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rs])
 for r in rs: print(f"{r['experiment']}: Accuracy={r['accuracy_percent']}%, Macro-F1={r['macro_f1_percent']}%")
 print('Saved:',OUT)
if __name__=='__main__':main()
