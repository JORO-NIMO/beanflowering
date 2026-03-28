from ultralytics import YOLO
import pandas as pd, os, numpy as np
from embeddings import get_embedding

det = YOLO("models/detector/best.pt")

def run(dir):
    rows=[]
    for img in os.listdir(dir):
        p=os.path.join(dir,img)
        r=det(p)[0]
        b=r.boxes.xyxy.cpu().numpy()
        c=len(b)
        a=sum((x2-x1)*(y2-y1) for x1,y1,x2,y2 in b)
        d=c/(a+1e-6)
        emb=get_embedding(p)
        rows.append([img]+np.concatenate([[c,a,d],emb]).tolist())
    pd.DataFrame(rows).to_csv("data/features.csv",index=False)

if __name__=="__main__":
    run("data/raw/images")
