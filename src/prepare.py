import ast
import numpy as np
import pandas as pd
import wfdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = "data/raw/ptb-xl/1.0.3/"
db = pd.read_csv(root + "ptbxl_database.csv", index_col="ecg_id")
db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
st = pd.read_csv(root + "scp_statements.csv", index_col=0)
st = st[st["diagnostic"] == 1]
classes = ["NORM", "MI", "STTC", "CD", "HYP"]


def lab(d):
    out = set()
    for k in d:
        if k in st.index:
            out.add(st.loc[k, "diagnostic_class"])
    return sorted(out)


db["labels"] = db["scp_codes"].apply(lab)
print("records", len(db))
print("records with no superclass label", (db["labels"].str.len() == 0).sum())

db = db[db["labels"].str.len() > 0].copy()
for c in classes:
    db[c] = db["labels"].apply(lambda x: int(c in x))

print("records kept", len(db), "patients", db["patient_id"].nunique())
print(db[classes].sum())
print("labels per record", round(db[classes].sum(axis=1).mean(), 2))
print(db.groupby("strat_fold").size())
print("patients spanning folds", (db.groupby("patient_id")["strat_fold"].nunique() > 1).sum())
print(db["age"].describe())
print("age over 120", (db["age"] > 120).sum())

X = np.zeros((len(db), 1000, 12), dtype="float32")
i = 0
for f in db["filename_lr"]:
    sig, info = wfdb.rdsamp(root + f)
    X[i] = sig
    i += 1
    if i % 3000 == 0:
        print("loaded", i)

print(X.shape, "nan values", int(np.isnan(X).sum()))
print("lead names", info["sig_name"])

np.save("data/X100.npy", X)
keep = ["patient_id", "age", "sex", "strat_fold", "validated_by_human"] + classes
db[keep].to_csv("data/meta.csv")

fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for a, j, n in zip(ax, [0, 1, 6], ["I", "II", "V1"]):
    a.plot(X[0, :, j])
    a.set_ylabel(n)
plt.savefig("figs/ecg_example.png", dpi=120)
print("done")