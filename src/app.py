import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from model import Net

st.set_page_config(page_title="Reading a 12-lead ECG", page_icon="🫀", layout="wide")
st.markdown("<style>.block-container{padding-top:2.2rem;max-width:1200px}</style>", unsafe_allow_html=True)

INK = "#1F2933"
ACCENT = "#B23A48"
PAPER = "#FAF7F2"
GRID = "#E6DDD0"
MUTED = "#C9BFB2"
ATT = LinearSegmentedColormap.from_list("att", [PAPER, ACCENT])

plt.rcParams.update({"font.family": "serif", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

classes = ["NORM", "MI", "STTC", "CD", "HYP"]
names = {"NORM": "Normal", "MI": "Myocardial infarction", "STTC": "ST/T change", "CD": "Conduction disturbance", "HYP": "Hypertrophy"}
share = {"NORM": 0.446, "MI": 0.255, "STTC": 0.241, "CD": 0.230, "HYP": 0.121}
leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
faithful = {"NORM": True, "CD": True, "HYP": True, "MI": False, "STTC": False}
short = {"Typical normal recording": "Normal", "Labeled myocardial infarction": "Infarction", "Labeled ST/T change": "ST/T change", "Labeled conduction disturbance": "Conduction", "Labeled hypertrophy": "Hypertrophy", "Two labeled findings": "Two findings", "Where the model gets it wrong": "A miss"}


def callout(text):
    st.markdown("<div style='border-left:4px solid " + ACCENT + ";background:#F0E9DF;padding:0.5rem 0.9rem;margin:0.3rem 0 1rem 0'>" + text + "</div>", unsafe_allow_html=True)


def small(text):
    st.markdown("<span style='font-size:0.9rem'>" + text + "</span>", unsafe_allow_html=True)


@st.cache_resource
def load():
    net = Net()
    w = torch.load(os.path.join(here, "..", "models", "resnet1d.pt"), map_location="cpu")
    net.load_state_dict(w)
    net.eval()
    nz = np.load(os.path.join(here, "..", "app_data", "norm.npz"))
    s = np.load(os.path.join(here, "..", "app_data", "samples.npz"))
    return net, nz["mu"], nz["sd"], {k: s[k] for k in s.files}


net, mu, sd, S = load()


def prep(sig):
    return np.clip((sig - mu) / sd, -10, 10).T.astype("float32")


def score(sig):
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(prep(sig)[None])))[0].numpy()


def attention(sig, j):
    f = net.features(torch.tensor(prep(sig)[None])).detach().requires_grad_(True)
    o = net.head(f)[:, j].sum()
    g = torch.autograd.grad(o, f)[0]
    w = g.mean(2, keepdim=True)
    c = Fn.relu((w * f).sum(1, keepdim=True))
    c = Fn.interpolate(c, size=1000, mode="linear", align_corners=False)[0, 0]
    c = c / (c.max() + 1e-8)
    return c.detach().numpy()


def plot12(sig):
    t = np.arange(1000) / 100
    order = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]
    m = float(np.clip(np.abs(sig).max() * 1.1, 1.5, 4.0))
    fig, ax = plt.subplots(3, 4, figsize=(12, 5.4), sharex=True, sharey=True)
    fig.patch.set_facecolor(PAPER)
    for r in range(3):
        for c in range(4):
            k = order[r][c]
            a = ax[r, c]
            a.set_facecolor("#FFFDF9")
            a.plot(t, sig[:, k], color=INK, lw=0.7)
            a.set_xlim(0, 10)
            a.set_ylim(-m, m)
            a.set_xticks(range(0, 11, 2))
            a.set_yticks([-1, 0, 1])
            a.grid(color=GRID, lw=0.6)
            a.tick_params(labelsize=8, length=0)
            for s in a.spines.values():
                s.set_color(GRID)
            a.text(0.02, 0.93, leads[k], transform=a.transAxes, fontsize=10, fontweight="bold", color=ACCENT, va="top")
    fig.supxlabel("seconds", fontsize=9, color=INK)
    fig.supylabel("millivolts", fontsize=9, color=INK)
    fig.tight_layout()
    return fig


def plot_scores(p):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    y = np.arange(5)[::-1]
    ax.barh(y, p, color=[ACCENT if v >= 0.5 else MUTED for v in p], height=0.55)
    for yi, v, c in zip(y, p, classes):
        ax.plot([share[c], share[c]], [yi - 0.38, yi + 0.38], color=INK, lw=1.6)
        ax.text(1.03, yi, f"{v:.2f}", va="center", ha="left", fontsize=10, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([names[c] for c in classes], fontsize=10, color=INK)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("model score", fontsize=9, color=INK)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    fig.tight_layout()
    return fig


def plot_attention(x, c):
    t = np.arange(1000) / 100
    lo = float(x.min()) - 0.2
    hi = float(x.max()) + 0.2
    fig, ax = plt.subplots(figsize=(12, 2.6))
    fig.patch.set_facecolor(PAPER)
    ax.imshow(c[None, :], aspect="auto", extent=[0, 10, lo, hi], cmap=ATT, alpha=0.65, vmin=0, vmax=1)
    ax.plot(t, x, color=INK, lw=0.9)
    ax.set_xlim(0, 10)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("seconds", fontsize=9, color=INK)
    ax.set_ylabel("mV", fontsize=9, color=INK)
    ax.tick_params(labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
    fig.tight_layout()
    return fig


def show(sig, truth, key):
    with st.spinner("Scoring the recording..."):
        p = score(sig)
    top = int(np.argmax(p))
    lab = "not available"
    if truth is not None:
        lab = ", ".join([c for c, v in zip(classes, truth) if v == 1])
    m1, m2, m3 = st.columns(3)
    m1.metric("Highest score: " + names[classes[top]], f"{p[top]:.2f}")
    m2.metric("Label in the dataset", lab)
    m3.metric("Recording", "10 s, 12 leads")

    fig = plot12(sig)
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns([5, 4])
    with left:
        fig = plot_scores(p)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**How to read the scores**")
        st.markdown("- Each bar is the network's score for one diagnostic group. A recording can carry more than one.\n- The black tick marks how common that label is across the dataset, for scale.\n- Scores are not calibrated probabilities. A score of 0.80 does not mean an 80% chance.")

    st.subheader("Where the model looked")
    a, b = st.columns(2)
    cls = a.selectbox("Diagnosis", classes, index=top, format_func=lambda c: names[c], key="cls" + key)
    ld = b.selectbox("Lead to display", leads, index=1, key="ld" + key)
    c = attention(sig, classes.index(cls))
    fig = plot_attention(sig[:, leads.index(ld)], c)
    st.pyplot(fig)
    plt.close(fig)
    if faithful[cls]:
        small("Darker red means more attention from the network. In my deletion test, hiding the highlighted stretch lowered this score more than hiding a random stretch of the same length, so the highlight carries information.")
    else:
        small("Darker red means more attention from the network. For this diagnosis my deletion test showed no clear effect, so treat the highlight as an illustration, not evidence. It shows time only: the first layer mixes all twelve leads, so the lead above is just for context.")


st.title("Reading a 12-lead ECG")
st.markdown("A convolutional network trained on 21,388 hospital recordings scores each ECG for five diagnostic groups. Pick a recording, see what the network says, and compare it with the label in the dataset.")
callout("Research prototype built on the public PTB-XL dataset. Not a medical device and not for diagnosis.")

tab1, tab2, tab3 = st.tabs(["Explore a recording", "Upload your own", "What I found"])

with tab1:
    titles = [str(x) for x in S["title"]]
    pick = st.radio("Recording", list(range(len(titles))), format_func=lambda i: short.get(titles[i], titles[i]), horizontal=True)
    if titles[pick].startswith("Where"):
        pp = score(S["X"][pick])
        yy = S["Y"][pick]
        n_lab = int(yy.sum())
        n_hit = int(((pp >= 0.5) & (yy == 1)).sum())
        n_extra = int(((pp >= 0.5) & (yy == 0)).sum())
        msg = "The dataset lists " + str(n_lab) + " finding" + ("" if n_lab == 1 else "s") + " for this recording. The network scored " + str(n_hit) + " of them at 0.5 or above"
        if n_extra > 0:
            msg += " and raised " + str(n_extra) + " that the dataset does not list"
        msg += ". I kept this recording in on purpose."
        callout(msg)
    age = int(S["age"][pick])
    small("Age " + ("90 or older" if age >= 90 else str(age)) + ". Diagnostic labels come from the dataset's reports.")
    show(S["X"][pick], S["Y"][pick], "s" + str(pick))

with tab2:
    callout("Do not upload real patient information. This is a research demo.")
    st.write("Upload a CSV with 12 columns named I, II, III, aVR, aVL, aVF, V1 to V6: one row per sample, 100 samples per second, values in millivolts, at least 10 seconds (1,000 rows). Only the first 1,000 rows are used.")
    ex = pd.DataFrame(S["X"][0], columns=leads)
    st.download_button("Download an example file", ex.to_csv(index=False), file_name="example_ecg.csv", mime="text/csv")
    up = st.file_uploader("Your recording (CSV)", type=["csv"])
    if up is not None:
        d = None
        try:
            d = pd.read_csv(up)
        except Exception:
            st.error("This file could not be read as a CSV.")
        if d is not None:
            d.columns = [str(c).strip().upper() for c in d.columns]
            want = [l.upper() for l in leads]
            miss = [l for l in leads if l.upper() not in d.columns]
            if len(miss) > 0:
                st.error("Missing columns: " + ", ".join(miss))
            else:
                d = d[want].apply(pd.to_numeric, errors="coerce")
                if d.isna().any().any():
                    st.error("Some values are empty or not numbers.")
                elif len(d) < 1000:
                    st.error("Found " + str(len(d)) + " rows. At least 1,000 are needed (10 seconds at 100 samples per second).")
                else:
                    sig = d.values[:1000].astype("float32")
                    if np.abs(sig).max() > 20:
                        st.warning("Some values are very large. The network expects millivolts, so check your units.")
                    show(sig, None, "up")

with tab3:
    st.markdown("I compared several models on the same patient-level split of PTB-XL: folds 1 to 8 to train, fold 9 to tune, and fold 10 to test (2,158 recordings from 1,877 patients). The intervals come from resampling the test patients 1,000 times.")
    rows = [
        ["Age and sex only", "0.683", "0.668 to 0.699", "0.399", "0.383 to 0.418"],
        ["Logistic regression, hand-built features", "0.869", "0.858 to 0.878", "0.699", "0.678 to 0.721"],
        ["XGBoost, hand-built features", "0.913", "0.905 to 0.921", "0.791", "0.772 to 0.809"],
        ["Neural network, 12 leads (this app)", "0.924", "0.916 to 0.931", "0.820", "0.803 to 0.836"],
        ["Neural network, 8 leads", "0.923", "0.915 to 0.930", "0.819", "0.802 to 0.835"],
        ["Neural network, 6 limb leads", "0.896", "0.887 to 0.904", "0.757", "0.739 to 0.776"],
        ["Neural network, lead II only", "0.862", "0.851 to 0.871", "0.683", "0.663 to 0.702"],
        ["Neural network, lead I only", "0.839", "0.827 to 0.849", "0.660", "0.640 to 0.682"],
    ]
    md = "| Model | AUROC | 95% interval | AUPRC | 95% interval |\n|---|---|---|---|---|\n"
    for r in rows:
        if "this app" in r[0]:
            r = ["**" + x + "**" for x in r]
        md += "| " + " | ".join(r) + " |\n"
    st.markdown(md)
    st.markdown("**Reading the table.** Both scores are averaged over the five diagnostic groups. AUROC asks: take one recording with a finding and one without, and how often does the model score the first one higher? A coin flip gets 0.50 and a perfect model gets 1.00. AUPRC asks how precise the model's top-ranked recordings are, averaged over cutoffs. A model that guesses scores about the share of recordings that have the finding, which averages roughly 0.26 here.")
    st.markdown("**What the numbers say**")
    st.markdown("- The recording itself does the work: hand-built ECG features reach 0.913, against 0.683 for age and sex alone.\n- The network beats the best feature-based model by a small margin, about 0.01 AUROC (interval 0.006 to 0.016).\n- Eight leads match twelve on this test set: the difference lies between -0.006 and 0.003.\n- Lead I alone beats the age-and-sex baseline by 0.14 to 0.17 AUROC.")
    st.markdown("**What I would not claim**")
    st.markdown("- That any of this carries over to wearables. These are clinical 12-lead recordings, so a single lead here is only a rough stand-in for a one-lead device.\n- That the margins are settled. There is one test fold and one training run per model.\n- That every label is solid. Roughly a third of the training labels were not checked by a human, while all test labels were.\n- That the scores are probabilities. They are not calibrated.\n- That the attention maps explain the diagnosis. They passed my deletion test for normal, conduction and hypertrophy, but not clearly for infarction and ST/T change.\n- That it works on other hospitals' data. I did not test a second dataset.")

st.divider()
small("Data: PTB-XL, Wagner et al., Scientific Data, 2020 (open access). [Source code](https://github.com/vishwajeet-web12/ecg-classification-ptbxl)")