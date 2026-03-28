import pandas as pd, joblib, numpy as np, cv2
from extract_features import run

def tta_predict(models,X):
    preds=[]
    for m in models:
        preds.append(m.predict(X))
    return np.mean(preds,axis=0)

run("data/test_images")
models=joblib.load("models/classifier/models.pkl")

df=pd.read_csv("data/features.csv")
X=df.drop(columns=["image"])

preds=tta_predict(models,X)

df["label"]=np.round(preds)
df[["image","label"]].to_csv("outputs/submission.csv",index=False)
