<!-- .slide: class="part-slide" -->

<div class="part-num">Part 3</div>

# Foundation models for EEG

One signal, many tasks, and what pretraining buys.

---

@section{Challenges in EEG}{One signal, many tasks, and what makes them hard}

---

<!-- .slide: class="even-cards" -->

# One signal, many tasks

@small{
@cols{
  @card{Sleep staging}{@alert{Classification}

  @img[height=80px, center]{img/eeg/snippet_sleep.svg}

  30 s, 2 channels ↓ W, N1, N2, N3, REM}
}{
  @card{Brain age}{@alert{Regression}

  @img[height=80px, center]{img/eeg/snippet_age.svg}

  a whole night ↓ age in years}
}{
  @card{Seizures}{@alert{Anomaly detection}

  @img[height=80px, center]{img/eeg/snippet_seizure.svg}

  hours, 29 channels ↓ when is the seizure?}
}{
  @card{Motor imagery}{@alert{Decoding}

  @img[height=80px, center]{img/eeg/snippet_mi.svg}

  4 s, 22 channels ↓ left or right hand}
}

@muted{Also: abnormal EEG screening, apnoea, emotion, mental workload, P300 spellers…}
}

---

# Sleep staging

@img[height=280px, center]{img/eeg/sleep_staging.svg}

@small{
- Classification of 30 s windows into **5 classes**, from a few channels.
- Highly unbalanced: N1 and N3 are rare, so **balanced accuracy**.
- Each window has context: the stages follow each other through the night.
}

---

# Motor imagery

@img[height=290px, center]{img/eeg/motor_imagery.svg}

@small{
- Classification of a few seconds after a cue into **2 classes**: left or right hand.
- Many sensors: the information is **spatial**, mu power drops on the opposite side.
- Small effect that varies between subjects.
}

---

# Seizure detection

@img[height=290px, center]{img/eeg/seizure.svg}

@small{
- Detection of seizures in hours of continuous recording, many sensors.
- Highly unbalanced: seizures fill @alert{less than 1%} of the time, so **AUROC**.
- Rare and patient-specific: scored as **anomalies**, and artefacts look just as unusual.
}

---

# Age regression

@img[height=250px, center]{img/eeg/age.svg}

@small{
- Regression: **one value per subject**, from a whole night of recording.
- Few labels: predict each window, average over the night, score with **MAE**.
- With age, deep sleep shrinks and spindles weaken.

@muted{Age also changes the signal of every other task.}
}

---

# Heterogeneous datasets

@img[height=265px, center]{img/eeg/montages.svg}

@small{
- Motor imagery: **22 to 128 electrodes**, 160 to 500 Hz.
}

> How to combine datasets with different montages? **Spatial interpolation** or **channel selection**.

---

# Few labels, variable subjects

@cols[1.1fr 1fr]{
  @img[width=100%]{img/eeg/subject_spectra.svg}
}{
  @small
  - Labels need experts: a night is 1100 epochs scored by hand.
  - EEG datasets are often **small**.
  - **High variance**: spectral power varies between subjects and shifts with age.
}

> Foundation models promise to pretrain without labels and adapt with few.
