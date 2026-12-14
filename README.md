# Reading a 12-lead ECG

**Five diagnostic groups, three kinds of model, and an honest account of what worked.**

> Research prototype built on a public dataset. Not a medical device and not for diagnosis.

**Live demo:** [ecg-classification-ptbxl.streamlit.app](https://ecg-classification-ptbxl.streamlit.app/)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ecg-classification-ptbxl.streamlit.app/)

*Free hosting puts the app to sleep when nobody has visited for a while. If you see a "wake up" button, press it and give it a moment.*

![The app on a normal recording](figs/app_explore.png)

## The short version

I trained models to read 10-second, 12-lead ECG recordings and score them for five diagnostic groups: normal, myocardial infarction, ST/T change, conduction disturbance and hypertrophy. I then compared a simple baseline, hand-built features with XGBoost, and a neural network on raw waveforms, and I tried to find out where each one breaks.

| | |
|---|---|
| Data | 21,388 recordings from 18,617 patients (PTB-XL, 100 Hz) |
| Test set | 2,158 recordings from 1,877 patients, none of them seen during training |
| Neural network (12 leads) | macro AUROC **0.924** (95% interval 0.916 to 0.931) |
| XGBoost on hand-built features | 0.913 (0.905 to 0.921) |
| Age and sex alone | 0.683 (0.668 to 0.699) |
| Fewer leads | 8 leads match 12 (difference -0.006 to 0.003). Lead II alone reaches 0.862 |
| Biggest surprise | The highlight maps for infarction and ST/T change failed my own faithfulness test |

## Why this project

My first healthcare project predicted sepsis in ICU patients using classical models ([repo](https://github.com/vishwajeet-web12/icu-sepsis-early-warning)). The natural next question was how deep learning compares, and how much better it really is than well-built features.

ECGs suit that question. A 12-lead recording can be described by hand, through heart rate, wave heights and the shape of a typical beat, and it can also be fed raw into a neural network. The dataset is large, open to anyone, and comes with patient-level splits, so I could make the comparison fair and put confidence intervals on it. I also wanted to know how much of the signal a model needs. If one lead carries most of it, that matters for devices that record a single lead.

I cared less about building the highest-scoring model than about finding out where each approach holds up and where it doesn't, and saying so plainly. The "Problems I ran into" and "What I would not claim" sections are part of the result, not an afterthought.

## What I found

All scores are averaged over the five diagnostic groups and measured on the same held-out test fold. The intervals come from resampling the test patients 1,000 times (patients, not recordings, because one patient can have several ECGs).

| Model | AUROC | 95% interval | AUPRC | 95% interval |
|---|---|---|---|---|
| Age and sex only | 0.683 | 0.668 to 0.699 | 0.399 | 0.383 to 0.418 |
| Logistic regression, hand-built features | 0.869 | 0.858 to 0.878 | 0.699 | 0.678 to 0.721 |
| XGBoost, hand-built features | 0.913 | 0.905 to 0.921 | 0.791 | 0.772 to 0.809 |
| **1D ResNet, 12 leads (used in the app)** | **0.924** | **0.916 to 0.931** | **0.820** | **0.803 to 0.836** |
| 1D ResNet, 8 leads | 0.923 | 0.915 to 0.930 | 0.819 | 0.802 to 0.835 |
| 1D ResNet, 6 limb leads | 0.896 | 0.887 to 0.904 | 0.757 | 0.739 to 0.776 |
| 1D ResNet, lead II only | 0.862 | 0.851 to 0.871 | 0.683 | 0.663 to 0.702 |
| 1D ResNet, lead I only | 0.839 | 0.827 to 0.849 | 0.660 | 0.640 to 0.682 |

AUROC asks how often the model scores a recording that has a finding above one that doesn't (0.50 is a coin flip, 1.00 is perfect). AUPRC measures how precise the top-ranked recordings are. A random guesser scores roughly 0.26 on it here, the average share of recordings carrying each label.

**What the comparison says**
- **The ECG itself does most of the work.** Hand-built features reach 0.913 against 0.683 for age and sex. Age alone separates normal from abnormal strongly in this dataset, which is why I built that baseline.
- **The neural network beats XGBoost by a small margin.** About 0.01 AUROC (interval 0.006 to 0.016) and 0.03 AUPRC (0.018 to 0.039).
- **Averaging the network and XGBoost adds almost nothing** over the network alone (AUROC difference 0.000 to 0.005, AUPRC interval includes zero).
- **Eight leads match twelve** on this test set. The four dropped leads (III, aVR, aVL, aVF) can be computed from leads I and II, so this is expected.
- **Per-group AUROC, 12-lead network:** normal 0.947, infarction 0.923, ST/T change 0.932, conduction 0.915, hypertrophy 0.904.

### How many leads does it need?

| AUROC by group | Lead I | Lead II | 6 limb leads | 8 leads | 12 leads |
|---|---|---|---|---|---|
| Normal | 0.891 | 0.906 | 0.930 | 0.946 | 0.947 |
| Infarction | 0.792 | 0.827 | 0.885 | 0.934 | 0.923 |
| ST/T change | 0.873 | 0.884 | 0.918 | 0.930 | 0.932 |
| Conduction | 0.824 | 0.880 | 0.891 | 0.906 | 0.915 |
| Hypertrophy | 0.813 | 0.812 | 0.855 | 0.899 | 0.904 |

A single lead beats the age-and-sex baseline by 0.14 to 0.17 AUROC. Infarction and hypertrophy lose the most without the chest leads. These are clinical 12-lead recordings, so a single lead here is only a rough stand-in for a one-lead wearable (see Limitations).

### How fragile is the 12-lead network?

Tested by changing the test recordings. Clean score: 0.924.

| Change | Macro AUROC |
|---|---|
| Added noise, 0.05 to 0.2 (standardized units) | 0.924 |
| Added noise, 0.4 / 0.8 | 0.919 / 0.902 |
| Baseline drift (0.3 Hz), amplitude 1.0 / 2.0 | 0.920 / 0.907 |
| One lead zeroed: V5 / V1 / any other | 0.899 / 0.916 / 0.917 to 0.923 |
| 4 / 6 / 8 random leads zeroed (average of 5 draws) | 0.874 / 0.840 / 0.725 |

The network tolerates moderate noise and drift but depends on the chest leads, V5 most of all. Noise levels are relative to the training data's spread, not physical units.

## Can I trust the explanations?

I produced two kinds, and tested one of them.

**SHAP on the feature model.** For four of the five groups, 71 to 76% of the importance sat on the median-heartbeat features, and rhythm features (heart rate and variability) carried only 1 to 3%. Hypertrophy leaned on amplitude statistics instead: the maximum voltage in V5 was its top feature, which fits how voltage criteria work. That is my reading of the output, not something a clinician has checked.

**Grad-CAM on the network** highlights the stretches of time that pushed a score up. Highlights can look convincing and still be wrong, so I ran a deletion test: remove the highlighted 20% of the recording and compare the drop in score with removing a random 20%.

| Group | Original | Highlight removed | Random removed | Verdict |
|---|---|---|---|---|
| Normal | 0.851 | 0.517 | 0.748 | Informative |
| Conduction | 0.697 | 0.553 | 0.636 | Moderately informative |
| Hypertrophy | 0.502 | 0.203 | 0.313 | Informative |
| Infarction | 0.662 | 0.633 | 0.694 | Weak |
| ST/T change | 0.614 | 0.596 | 0.639 | Weak |

For infarction and ST/T change, removing the highlighted stretch changed the score no more than removing a random one, so the app tells the user to treat those highlights as illustrations. The maps also show time only: the first layer mixes all twelve leads.

![Attention examples](figs/gradcam_examples.png)

![SHAP importance by lead](figs/shap_leads.png)

## Using the app

```
pip install -r requirements.txt
streamlit run src/app.py
```

Then open http://localhost:8501. Tested on Windows with Python 3.13. The trained network, sample recordings and normalization values are in the repo, so nothing needs to be downloaded.

**Explore a recording.** Pick one of seven test recordings: a normal one, one each for infarction, ST/T change, conduction disturbance and hypertrophy, one with two labeled findings, and one the model gets wrong. You see the 12 leads in the standard clinical layout, the model's score for each group next to how common that group is in the dataset, and the label from the dataset's reports. Below that, choose a diagnosis and a lead to see where the network looked.

**Upload your own.** Use a CSV with 12 columns named I, II, III, aVR, aVL, aVF, V1 to V6, one row per sample, 100 samples per second, values in millivolts, at least 1,000 rows (the first 1,000 are used). A button downloads an example file in that format. Do not upload real patient data. The app checks for missing columns, empty values and too-short files and says what is wrong.

**What I found.** The results table and the list of things I would not claim.

![A recording the model gets wrong](figs/app_miss.png)

I kept the "gets it wrong" recording on purpose. The dataset lists three findings for it, and the network scored one of them (conduction disturbance, 1.00) and gave the other two 0.04 and 0.17. Scores are not calibrated probabilities, so 0.80 does not mean an 80% chance.

## How it was built

1. **Data.** PTB-XL at 100 Hz: 10 seconds, 12 leads, 1,000 samples per lead. Report codes were mapped to five diagnostic groups. 411 recordings with no diagnostic label were dropped, leaving 21,388 recordings and 18,617 patients. A recording can carry several labels (1.3 on average), so each group is its own yes/no prediction.
2. **Splits.** The dataset's recommended folds: 1 to 8 train (17,084), 9 tune (2,146), 10 test (2,158). I checked that no patient appears in more than one fold. All test labels were human-reviewed, while 65 to 69% of the training labels were.
3. **Checks before modeling.** No missing values, 1 recording with a flat lead, 23 above 10 mV, annotator noise flags compared across folds, class balance per fold, age and sex differences by group. Ages above 89 are stored as 300 for privacy (285 recordings), so I treated them as 90.
4. **Hand-built features (330 per recording).** Age and sex, heart rate and two variability measures from beat detection on lead II, summary statistics for each of the 12 leads (84), and a median heartbeat per lead compressed to 20 points (240). XGBoost (depth 4, up to 800 trees with early stopping on the tuning fold) and logistic regression (regularization strength chosen on the tuning fold), one model per group.
5. **Neural network.** A 1D ResNet: an input convolution, 8 residual blocks (64 to 256 channels), mean and max pooling over time, and a five-output layer. Inputs are standardized per lead with training-fold statistics and clipped at ±10. Training used 30 epochs, AdamW, a one-cycle learning-rate schedule, mixed precision, random amplitude scaling, light noise and random time shifts. The best epoch on the tuning fold was kept.
6. **Evaluation.** Per-group and macro AUROC and AUPRC, patient-level bootstrap intervals, and paired differences between models.
7. **Lead subsets.** The same network retrained from scratch on lead I, lead II, six limb leads and eight leads.
8. **Explanations and robustness.** SHAP, Grad-CAM with a deletion test, noise, drift and lead-removal tests.

## Problems I ran into

| Problem | What happened | What I did |
|---|---|---|
| Download failed partway | A DNS error (`getaddrinfo failed`) stopped the 43,600-file download | Rewrote the downloader to retry failed files in rounds and skip files already on disk |
| Training silently ran on the CPU | My first lead-subset run printed `device cpu`. Each epoch took about 2,750 seconds, so 30 epochs would have taken roughly 23 hours | Added a check that stops the notebook if no GPU is found. On the GPU an epoch takes about 12 seconds, more than 200 times faster |
| Colab reset wiped my work | Changing the runtime type deletes the cloned repo, and several commands failed with "file not found" | Wrote one setup cell that mounts Drive, clones the repo, restores the cached arrays and refuses to start without a GPU |
| A wrong assumption about speed | I expected single-lead networks to train much faster. They took about as long per epoch as the 12-lead one | Measured instead of guessing: roughly 12 seconds per epoch for every lead subset |
| Convincing but unreliable maps | Highlights for infarction and ST/T change looked plausible | Built the deletion test, found they were no better than random, and made the app say so |
| Easy-looking baseline was hiding something | Age separates normal from abnormal so strongly that a model could look good without reading the ECG | Added an age-and-sex-only baseline, which scored 0.683 against 0.913 for the ECG features |
| Messy labels | 415 recordings are labeled both normal and conduction disturbance, and about a third of training labels were not human-checked | Reported it, kept all labels as given, and evaluated only on the fully reviewed fold |

Smaller stumbles included separate virtual environments missing packages, a Git remote pointing at a repository name that didn't exist, and a Streamlit server from an earlier version still running while I tested the new one.

## What I would not claim

- **That this works for wearables.** These are clinical 12-lead recordings with controlled electrode placement. Single-lead results here are a rough stand-in, not a test of any device.
- **That the margins are settled.** There is one test fold, and each model was trained once with one random seed. The intervals reflect test-set resampling, not variation between training runs.
- **That it works at other hospitals.** I tested on one dataset. A second dataset for external validation is the most important missing step.
- **That the scores are probabilities.** They are not calibrated.
- **That the attention maps explain a diagnosis.** See the deletion test above.
- **That the labels are ground truth.** They come from reports, some generated by the recording device's automatic interpretation. Roughly a third of the training labels were not human-checked.
- **Anything clinical.** Nothing here has been reviewed by a clinician.

**What I would do next:** repeat training with several random seeds, validate on a second public ECG dataset, test band-pass filtering (I applied none), calibrate the scores, and try training on noisier single-lead data.

## Reproducing the results

Run from the project folder, in this order. Steps marked Colab need a GPU; I used a free T4.

```
python src/download_data.py
python src/prepare.py
python src/checks.py
python src/features.py
python src/train_ml.py
python src/train_dl.py          # Colab
python src/train_leads.py II    # Colab, repeat for I, I_II, limb6, lead8
python src/evaluate.py
python src/explain_ml.py
python src/robust_dl.py         # Colab
python src/make_app_data.py
```

The data and the large intermediate arrays are not committed. `download_data.py` fetches PTB-XL from its public bucket and `prepare.py` rebuilds the arrays.

## Repository layout

```
src/
  download_data.py   download PTB-XL (100 Hz) with retries
  prepare.py         labels, splits, signal array
  checks.py          data quality and label checks
  features.py        330 hand-built features
  train_ml.py        baselines and XGBoost
  model.py           the 1D ResNet
  train_dl.py        train the 12-lead network
  train_leads.py     train on lead subsets
  evaluate.py        bootstrap intervals and paired differences
  explain_ml.py      SHAP
  robust_dl.py       noise, drift, missing leads, Grad-CAM, deletion test
  make_app_data.py   sample recordings and normalization for the app
  app.py             the Streamlit app
models/              trained network and feature models
app_data/            sample recordings and normalization values
figs/                figures used in this README
.streamlit/          app theme
```

## Data and references

- Wagner P, Strodthoff N, Bousseljot R-D, et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 2020. Open access on PhysioNet.
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 2000.

## About me

Vishwajeet, B.Tech Computer Science Engineering student. · [GitHub](https://github.com/vishwajeet-web12)