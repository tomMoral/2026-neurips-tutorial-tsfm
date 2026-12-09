@section{TimeEE}{From linear probing to in-context learning}

---

# From Mantis embeddings to in-context learning

@small{
**Mantis + linear probe**

<ul class="marks">
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M2 8.5l4 4 8-9" fill="none" stroke="#14e01b" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Rich pretrained embeddings from signal, differences and patch statistics.</li>
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M2 8.5l4 4 8-9" fill="none" stroke="#14e01b" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Lightweight classifier on labelled embeddings to obtain test predictions.</li>
<li><svg viewBox="0 0 16 16" style="height: .9em; width: .9em; vertical-align: -.1em; margin: 0 .35em 0 0"><path d="M3 3l10 10M13 3L3 13" fill="none" stroke="#b8140b" stroke-width="2.6" stroke-linecap="round"/></svg>Frozen encoder doesn't leverage train labels.</li>
</ul>

**An alternative: in-context learning**

- Like tabular foundation models: provide labelled examples as context.
- Predict queries without fitting a new classifier.

$$z=f_\theta(x),\ \hat y=g_\phi(z) \quad\longrightarrow\quad \hat y=F_\theta(\{(x_i,y_i)\},x)$$
}

> Can we generate meaningful synthetic tasks without manual annotation?

---

# How can we generate labelled time-series tasks?

**Start with a dynamical system:** vector autoregression with exogenous input (VARX).

$$y_t = \underbrace{\colorbox{#d2e2da}{$\displaystyle\sum_{k=1}^{p} A_k y_{t-k}$}}_{\text{past dynamics}} + \underbrace{\colorbox{#d4e2ea}{$\displaystyle\sum_{j=0}^{s} B_j x_{t-j}$}}_{\text{external input}} + \underbrace{\colorbox{#f0e1c9}{$\displaystyle\epsilon_t$}}_{\text{noise}}, \qquad \epsilon_t\sim\mathcal N(0,\Sigma)$$

@small{
- $y_t$: generated multivariate signal. $x_t$: external driving signal.
- $A_k,B_j$: weighted dependencies at different time lags.
- Choose a class-specific regime, then simulate many recordings.
}

---

# Synthetic classes from different dependency graphs

@cols[1fr 1.1fr]{
  @img[height=330px, center]{img/classif/timee-generation-graphs.svg}
}{
  **Structural variation**

  - Start from a shared dependency graph.
  - Drop different edges to define classes.
  - Simulate many signals per class.

  @small{Graph topology = class label}
}

<p class="sources">TimeEE @cite{timee}</p>

> Class membership is determined by the graph topology.

---

# Synthetic classes from variations in the input

@cols[1.45fr 1fr]{
  <div class="gen-row">
    <span>Shared graph</span><span></span><span>Class-dependent signals</span>
    <img src="img/classif/timee-generation-shared.svg"><span class="gen-arrow">⟶</span><img src="img/classif/timee-generation-signals.svg">
  </div>
}{
  **Signal variation**

  - Graph fixed.
  - Warp inputs at different speeds.
  - Speed range defines class.
}

<p class="sources">TimeEE @cite{timee}</p>

> Class membership is determined by variations in the input.

---

# TimeEE architecture

@cols{
  **1. Tokenization and label conditioning**

  @img[height=320px, center]{img/classif/timee-arch-top.svg}
}{
  @uncover<2->{
  **2. Encoder and in-context prediction**

  @img[height=320px, center]{img/classif/timee-arch-bottom.svg}
  }
}

<p class="sources">TimeEE @cite{timee}</p>

---

# In-context pretraining

<div style="width: 70%; margin: 0 auto">

@svg{img/classif/icl-pretraining.svg}

</div>

$$\mathcal L(\theta)=-\sum_{q\in Q}\log\hat p_\theta(c_q\mid S,x_q)$$

@small{
- **Support labels**: model inputs that define the current task.
- **Query labels**: hidden from the input, targets for cross-entropy.
- **Pretraining**: update weights, repeat over new synthetic tasks.
}

> Supervised pre-training that gives test labels directly

---

# What changes compared with Mantis?

- **Cross-series attention**: let the model attend to the labelled training set.
- **Class embeddings**: inject known train labels into patch features.
- **ICL module**: combine labelled train and test representations to predict.

---

# Are HAR centroids close to their class-embeddings?

@img[width=88%, center]{img/classif/har-timee-class-embeddings.svg}

<p style="text-align: center; font-size: .8em; color: var(--tm-muted)">● HAR class centroids &emsp; △ learned class embeddings</p>

> Class embeddings are not class prototypes!

---

# Effect of shuffled support labels

@img[height=320px, center]{img/classif/har-timee-support-control.svg}

> Shuffled support labels affect both embedding quality and ICL predictions.

---

# TimeEE: temporal attention across heads

@img[width=100%, center]{img/classif/har-timee-temporal-heads.svg}

@tiny{@muted{Block 1, fixed WALKING query. Orange: P4 row. C = CLS, P = patch. Independent logarithmic color scales per head.}}

> Different heads attend to class embeddings and/or patches.

---

# From TimeEE patches to in-context predictions

@img[height=270px, center]{img/classif/har-timee-stage-accuracy.svg}

@tiny{@muted{TimeEE probes: 60 supports + 360 probe labels; raw probe: 360 only.<br>Probes concatenate channels; ICL: 60 supports, averaged probabilities.}}

> The compressed-CLS probe gives the highest accuracy here.

---

<!-- .slide: class="code-opener" -->

<h1 style="text-align: center; font-size: 2.6em; border: 0; margin-top: 30%">Quick code walkthrough</h1>

---

<div class="code-small">

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("data/UCI HAR Dataset")
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
LABELS = ["WALKING", "UPSTAIRS", "DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]

if not DATA_DIR.is_dir():
    raise FileNotFoundError(
        "UCI-HAR is missing. Download the dataset linked above and "
        "extract UCI HAR Dataset into data/."
    )
```

</div>

---

<div class="code-small">

```python
def load_split(split):
    signals = DATA_DIR / split / "Inertial Signals"
    X = np.stack([np.loadtxt(signals / f"{s}_{split}.txt") for s in SIGNALS], axis=1)
    y = np.loadtxt(DATA_DIR / split / f"y_{split}.txt").astype(int) - 1
    return X.astype(np.float32), y

X_train, y_train = load_split("train")
X_test, y_test = load_split("test")
print(f"Training: {X_train.shape}; test: {X_test.shape}  (windows, channels, time)")
```

```text
Training: (7352, 9, 128); test: (2947, 9, 128)  (windows, channels, time)
```

</div>

---

<div class="code-small">

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import classification_utils as cu

support_idx, probe_idx, test_idx = cu.har_comparison_indices(y_train, y_test)
```

```python
import torch
import torch.nn.functional as F
from mantis.architecture import MantisV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = 128
network = MantisV2(device=DEVICE, output_token="combined").from_pretrained(
    "paris-noah/MantisV2"
).eval()
```

</div>

---

<div class="code-small">

```python
@torch.no_grad()
def mantis_embed(X, batch_size=256):
    n, C, _ = X.shape
    x = torch.from_numpy(X).reshape(n * C, 1, -1)
    x = F.interpolate(x, size=SEQ_LEN, mode="linear", align_corners=False)
    feats = []
    for i in range(0, len(x), batch_size):
        cls_token, patch_mean = network(x[i:i + batch_size].to(DEVICE)).chunk(2, dim=1)
        pooled = (cls_token + network.num_patches * patch_mean) / (network.num_patches + 1)
        feats.append(pooled.cpu())
    return torch.cat(feats).reshape(n, -1).numpy()

Z_train = mantis_embed(X_train[probe_idx])
Z_test = mantis_embed(X_test[test_idx])
print(Z_train.shape)
```

```text
(360, 2304)
```

</div>

---

<div class="code-small">

```python
mantis_probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
mantis_probe.fit(Z_train, y_train[probe_idx])
mantis_prediction = mantis_probe.predict(Z_test)
print(f"Mantis + linear probe test accuracy: {accuracy_score(y_test[test_idx], mantis_prediction):.2%}")
```

```text
Mantis + linear probe test accuracy: 90.00%
```

</div>

---

<div class="code-small">

```python
from timee import TimeeClassifier
from tools import classification_utils as cu

timee = TimeeClassifier.from_pretrained(device=DEVICE, use_ensemble=False)
timee_prediction, _ = cu.timee_predict_batched(
    timee, X_train[support_idx], y_train[support_idx], X_test[test_idx], batch_size=32
)
print(f"TimeEE test accuracy: {accuracy_score(y_test[test_idx], timee_prediction):.2%}")
```

```text
TimeEE test accuracy: 80.42%
```

</div>

---

<div class="code-small">

```python
# Four unlabeled, single-channel training windows, resized to length 512.
torch.manual_seed(0)
channel = SIGNALS.index("total_acc_x")
batch = torch.from_numpy(X_train[:4, channel:channel + 1]).to(DEVICE)
batch = F.interpolate(batch, size=512, mode="linear", align_corners=False)

def random_view(x):
    crop_fraction = torch.empty(1).uniform_(0, 0.2).item()
    crop_length = int(x.shape[-1] * (1 - crop_fraction))
    start = torch.randint(0, x.shape[-1] - crop_length + 1, (1,)).item()
    return F.interpolate(x[..., start:start + crop_length], size=512,
                         mode="linear", align_corners=False)

view1, view2 = random_view(batch), random_view(batch)
```

</div>

---

<div class="code-small">

```python
# A fresh model with the pretraining projection head; not the classifier above.
pretrain_model = MantisV2(device=DEVICE, pre_training=True).train()
optimizer = torch.optim.AdamW(pretrain_model.parameters(), lr=2e-3, weight_decay=0.05)

z1, z2 = pretrain_model(view1), pretrain_model(view2)
logits = F.normalize(z1, dim=1) @ F.normalize(z2, dim=1).T / 0.1
loss = F.cross_entropy(logits, torch.arange(len(batch), device=DEVICE))
optimizer.zero_grad()
loss.backward()
optimizer.step()

print(f"Views: {tuple(view1.shape)} each")
print(f"Projected embeddings: {tuple(z1.shape)} each")
print(f"Contrastive loss: {loss.item():.4f}")
print("One optimizer update completed.")
```

```text
Views: (4, 1, 512) each
Projected embeddings: (4, 256) each
Contrastive loss: 1.3825
One optimizer update completed.
```

</div>
