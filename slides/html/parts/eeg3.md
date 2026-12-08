@section{EEG foundation models in practice}{Frozen encoders, linear probes, and open questions}

---

# Protocol: frozen encoder, linear probe

@card[accent]{Question}{Does one frozen EEG foundation model, read by a linear probe, reach the specialist of each task?}

@img[height=210px, center]{img/eeg_protocol.svg}

@small{
- Three EEG FMs (LaBraM, CBraMod, REVE) against the specialist of each task.
- Evaluated across subjects. Seizures are detected without labels.
}

<p class="sources">LaBraM @cite{labram} · CBraMod @cite{cbramod} · REVE @cite{reve}</p>

---

# Foundation models vs. specialists

@img[height=260px, center]{img/eeg/tasks.svg}

@tiny{@muted{Mean ± std over folds (sleep, age), test subjects (BCI) or recordings (Siena). Dashed: best task-specific baseline. Notebook 03, part 2.}}

@small{
- On sleep and age, the best FM **matches** the specialist.
- Band power is better on seizures, and EEGNet is @alert{13 points} ahead on motor imagery.
- The practical gain is a single encoder for all four tasks.
}

---

# Attention across electrodes

@card[accent]{Question}{The EEG FMs attend across electrodes. Do they use the relations between them?}

@cols[1.3fr 1fr]{
  @small
  - Same frozen model, same read-out: one token per electrode.
  - Only the input changes: **all electrodes at once**, or @alert{each electrode alone}.
  - Motor imagery, left vs right hand, with 22 electrodes (9 subjects) and with 64 electrodes over the whole head (105 subjects).
}{
  @img[height=260px, center]{img/eeg/all_vs_one.svg}
}

---

# Attention across electrodes: results

@img[height=280px, center]{img/eeg/spatial_attention.svg}

@tiny{@muted{Left vs right hand. Same frozen weights, same read-out (one slot per electrode). No Euclidean alignment, as it mixes channels. Notebook 03, B5.}}

@small{
- Seeing all electrodes at once adds @alert{4 to 10 points} for REVE, −1 to 6 for LaBraM.
- So far, only REVE makes real use of spatial context.
}

---

<!-- .slide: class="spread" -->
# Data alignment

@card[accent]{Question}{The FM papers feed raw signals. Does the classic alignment of each task still help a frozen FM?}

@small{
- Motor imagery: **Euclidean alignment**, the trials of each subject are whitened by their mean spatial covariance. Each subject is left out in turn.
- Sleep: **CMMN**, the spectrum of each night is mapped to the mean spectrum of the training subjects. Train on young subjects, test on subjects over 65.
- Both are unsupervised: no label of the test subject is used.
- Same frozen encoders and probes, with and without alignment, next to EEGNet and CSP.
}

---

# Data alignment: results

@img[height=270px, center]{img/eeg/alignment.svg}

@tiny{@muted{Both unsupervised, no test label. Euclidean alignment (He & Wu, 2019), CMMN (Gnassounou et al., 2023), mean over 10 splits. Notebook 03, B2, B3.}}

@small{
- None of the FM papers align the data, yet LaBraM and CBraMod gain @alert{4 to 6 points} with it.
- REVE gains 1 point: its per-window z-score already removes part of the shift.
}

---

<!-- .slide: class="spread" -->
# Which layer to probe

@card[accent]{Question}{The probe reads the last block by default. Is it the best one?}

@small{
- The features after **every block** of each model, read by the same linear probe.
- The block and the regularisation are chosen by cross-validation on the **training subjects only**, then scored once on the test subjects.
- Sleep staging (6 training, 4 test subjects) and motor imagery (each subject left out in turn).
}

---

# Which layer to probe: results

@img[height=260px, center]{img/eeg/depth.svg}

@tiny{@muted{Block and regularisation chosen by cross-validation on the training subjects only (nested), scored once on the test subjects. Notebook 03, B6.}}

@small{
- Early blocks beat the last one by @alert{3 to 5 points} for CBraMod, 1 to 3 for LaBraM.
- For REVE the last block is as good as any. On BCI, no block reaches a trained EEGNet.
- The block is a hyperparameter to tune on validation subjects, as for TSFMs (Odonnat et al., 2026).
}

<p class="sources">Layers and modules @cite{odonnat} · CBraMod @cite{cbramod} · LaBraM @cite{labram} · REVE @cite{reve}</p>

---

<!-- .slide: class="spread" -->
# Label efficiency

@card[accent]{Question}{Do frozen features need fewer labelled subjects than a model trained from scratch? And does alignment help when labels are few?}

@small{
- Train on **1, 2, 4 or 8** labelled subjects, drawn at random, and test on held-out subjects.
- Sleep staging: 40 subjects, young to old. Motor imagery: each of the 9 subjects left out in turn, 3 draws per size.
- FM probes against EEGNet trained from scratch, and on motor imagery CSP and a Riemannian baseline.
}

---

# Label efficiency: results

@img[height=260px, center]{img/eeg/label_efficiency.svg}

@tiny{@muted{Mean over draws of the training subjects (and over the 9 left-out subjects for BCI). Notebook 03, B7.}}

@small{
- On sleep, with 1 or 2 training subjects, FM probes beat EEGNet by @alert{6 to 8 points}. The gap closes by 8 subjects.
- On motor imagery, FMs do not help with few labels: Riemann is best with 1 subject, then EEGNet.
}

---

# Generic TSFM vs EEG FMs

@card[accent]{Question}{Is pretraining on EEG needed? How does a generic time series model compare?}

@small{
| Model | Pretraining |
|---|---|
| <span style="color:#9c968a">●</span> **EEG FMs**: LaBraM, CBraMod, REVE | on EEG, all electrodes at once |
| <span style="color:#8a4f9e">◆</span> **Mantis V2**: generic TSFM | on synthetic series, @alert{no EEG}, one channel at a time |
| <span style="color:#8a4f9e">◇</span> **Mantis V1**: generic TSFM | on 7M real series, some EEG among them |
}

@small{
- Same protocol for all models: frozen encoder, one token per electrode, linear probe.
- Same four tasks and splits as the first comparison.
- For both Mantis, we read the 3rd of their 6 blocks, as their authors advise.
}

<p class="sources">Mantis @cite{mantis} · MantisV2 @cite{mantisv2}</p>

---

# Generic TSFM vs EEG FMs: results

@img[height=270px, center]{img/eeg/mantis_vs_eeg_fm.svg}

@tiny{@muted{Same frozen-encoder and linear-probe protocol for all models. Mean ± std over folds, subjects or recordings. Mantis V1: the Mantis-8M checkpoint, whose pretraining corpus includes Sleep-EDF. MantisPlus, the V1 architecture pretrained on the synthetic data, also beats Mantis-8M on the four tasks. Notebook 03, part 2, B1, B5.}}

@small{
- Mantis V2 is above every EEG FM on the four tasks, within the spread on two of them.
- Mantis V1 is **below Mantis V2** on every task, although it has seen sleep EEG.
}

---

# Take-home messages

@small{
1. EEG FMs are **good feature extractors** for many tasks, but they do not yet replace the specialist.
2. A few improvements help: **alignment** and **early blocks**.
3. The main benefit of spatial strategies is **robustness**, not accuracy.
4. A generic TSFM can beat EEG FMs, even without EEG pretraining. Is **simulation enough** to learn useful features?
}

> EEG FMs are a good starting point for many tasks, but they are not yet a silver bullet.
