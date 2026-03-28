import pandas as pd, joblib, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier

df=pd.read_csv("data/features.csv")
y=df["label"]
X=df.drop(columns=["label","image"])

kf=StratifiedKFold(5,shuffle=True,random_state=42)
models=[]

for tr,va in kf.split(X,y):
    m=GradientBoostingClassifier()
    m.fit(X.iloc[tr],y.iloc[tr])
    models.append(m)

joblib.dump(models,"models/classifier/models.pkl")
