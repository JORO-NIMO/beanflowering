# Optional pseudo-labeling step
import pandas as pd

df=pd.read_csv("outputs/submission.csv")
confident=df[df["label"]>0]  # example filter
confident.to_csv("data/pseudo.csv",index=False)
