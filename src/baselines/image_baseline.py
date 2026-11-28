from pathlib import Path
import json, random
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TO_ID = {c:i for i,c in enumerate(CLASSES)}
DIM = 768

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def encode_labels(labels):
    labels = [str(x) for x in labels]
    unknown = sorted(set(labels) - set(TO_ID))
    if unknown: raise ValueError(f"Unknown diagnosis labels: {unknown}")
    return np.asarray([TO_ID[x] for x in labels], dtype=np.int64)

def load_partition(root: Path, part: str):
    feat = root / "image_features"
    X = np.load(feat / f"dinov2_{part}_embeddings.npy")
    idx = pd.read_csv(feat / f"dinov2_{part}_index.csv")
    src = pd.read_csv(root / f"{part}.csv")
    for name, df in (("index", idx), ("split", src)):
        if not {"image_id","dx"}.issubset(df.columns):
            raise ValueError(f"{part} {name} CSV must contain image_id and dx")
    if X.shape != (len(idx), DIM): raise ValueError(f"{part}: invalid embedding shape {X.shape}")
    if idx.image_id.duplicated().any(): raise ValueError(f"{part}: duplicate image IDs")
    if not np.isfinite(X).all(): raise ValueError(f"{part}: non-finite embeddings")
    joined = idx[["image_id","dx"]].merge(src[["image_id","dx"]], on="image_id",
        how="outer", suffixes=("_feature","_source"), indicator=True, validate="one_to_one")
    if not (joined._merge == "both").all(): raise ValueError(f"{part}: image ID mismatch")
    if not (joined.dx_feature == joined.dx_source).all(): raise ValueError(f"{part}: label mismatch")
    if "lesion_id" not in idx.columns: raise ValueError(f"{part}: lesion_id missing from feature index")
    return X.astype(np.float32), idx.reset_index(drop=True)

def metrics(y, pred):
    return {
      "accuracy": float(accuracy_score(y,pred)),
      "balanced_accuracy": float(balanced_accuracy_score(y,pred)),
      "macro_precision": float(precision_score(y,pred,average="macro",zero_division=0)),
      "macro_recall": float(recall_score(y,pred,average="macro",zero_division=0)),
      "macro_f1": float(f1_score(y,pred,average="macro",zero_division=0)),
      "weighted_f1": float(f1_score(y,pred,average="weighted",zero_division=0)),
      "confusion_matrix": confusion_matrix(y,pred,labels=np.arange(7)).tolist(),
      "classification_report": classification_report(y,pred,labels=np.arange(7),
          target_names=CLASSES,output_dict=True,zero_division=0)
    }

class MLP(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM,hidden),nn.ReLU(),nn.Dropout(.3),
            nn.Linear(hidden,hidden//2),nn.ReLU(),nn.Dropout(.2),nn.Linear(hidden//2,7))
    def forward(self,x): return self.net(x)

def train_mlp(X, y, Xv, yv, out, epochs=100, batch_size=128, patience=12, lr=1e-3, hidden=256, seed=42):
    seed_everything(seed)
    model=MLP(hidden)
    counts=np.bincount(y,minlength=7).astype(np.float32)
    if np.any(counts==0): raise ValueError("Every class must occur in training data")
    weights=len(y)/(7*counts)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    ds=TensorDataset(torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.long))
    loader=DataLoader(ds,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(seed))
    xv=torch.tensor(Xv,dtype=torch.float32)
    best=-1.; best_state=None; best_epoch=0; wait=0; history=[]
    for ep in range(1,epochs+1):
        model.train(); total=0.
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(xb),yb); loss.backward(); opt.step()
            total += loss.item()*len(yb)
        model.eval()
        with torch.inference_mode(): pred=model(xv).argmax(1).numpy()
        score=float(f1_score(yv,pred,average="macro",zero_division=0))
        history.append({"epoch":ep,"train_loss":total/len(y),"validation_macro_f1":score})
        if score>best:
            best=score; best_epoch=ep; wait=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            wait+=1
            if wait>=patience: break
    if best_state is None: raise RuntimeError("No MLP checkpoint produced")
    model.load_state_dict(best_state); model.eval()
    with torch.inference_mode(): pred=model(xv).argmax(1).numpy()
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":best_state,"hidden_dim":hidden,"class_names":CLASSES,
        "best_epoch":best_epoch,"best_validation_macro_f1":best},out/"mlp_best.pt")
    (out/"mlp_history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    return pred, {"best_epoch":best_epoch,"best_validation_macro_f1":best,"epochs_run":len(history)}

def run(project_root, out, models="all", epochs=100, batch_size=128, patience=12, lr=1e-3, hidden=256, seed=42):
    root=Path(project_root)/"data"/"processed"/"HAM10000"
    Xt,it=load_partition(root,"train"); Xv,iv=load_partition(root,"validation")
    if set(it.image_id)&set(iv.image_id): raise ValueError("Train/validation image overlap")
    if set(it.lesion_id)&set(iv.lesion_id): raise ValueError("Train/validation lesion overlap")
    y=encode_labels(it.dx); yv=encode_labels(iv.dx)
    scaler=StandardScaler()
    Xt=scaler.fit_transform(Xt).astype(np.float32); Xv=scaler.transform(Xv).astype(np.float32)
    out=Path(out); out.mkdir(parents=True,exist_ok=True); joblib.dump(scaler,out/"embedding_scaler.joblib")
    result={}
    if models in ("all","linear"):
        clf=LogisticRegression(max_iter=2000,class_weight="balanced",solver="lbfgs",random_state=seed)
        clf.fit(Xt,y); pred=clf.predict(Xv); joblib.dump(clf,out/"linear_probe.joblib")
        result["linear_probe"]=metrics(yv,pred)
        pd.DataFrame({"image_id":iv.image_id,"y_true":[CLASSES[i] for i in yv],
            "y_pred":[CLASSES[i] for i in pred]}).to_csv(out/"linear_probe_validation_predictions.csv",index=False)
    if models in ("all","mlp"):
        pred,info=train_mlp(Xt,y,Xv,yv,out,epochs,batch_size,patience,lr,hidden,seed)
        result["mlp"]=metrics(yv,pred); result["mlp"]["training"]=info
        pd.DataFrame({"image_id":iv.image_id,"y_true":[CLASSES[i] for i in yv],
            "y_pred":[CLASSES[i] for i in pred]}).to_csv(out/"mlp_validation_predictions.csv",index=False)
    if models not in ("all","linear","mlp"): raise ValueError("models must be all, linear, or mlp")
    report={"experiment":"frozen_dinov2_image_only_baseline","model_id":"facebook/dinov2-base",
      "representation":"last_hidden_state CLS token","feature_dimension":DIM,"classes":CLASSES,
      "seed":seed,"training_rows":len(y),"validation_rows":len(yv),
      "test_partition_used_for_training_or_tuning":False,"models":result}
    (out/"validation_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return result
