@section{Open challenges}{True zero-shot, meaningful benchmarks, and time-series-native ideas}

---

# True zero-shot: can TSFMs work CLIP-style?

<div style="width: 82%; margin: 0 auto">

@svg{img/classif/tsclip.svg}

</div>

$$\hat y=\arg\max_c p(c\mid x)$$

<p class="sources">CLIP @cite{clip}</p>

> Match a new signal to class text.

---

# Do UCR/UEA benchmarks let foundation models shine?

1. **UCR/UEA** are the most widely used time-series classification benchmarks.
2. **MultiRocket** is among their top-performing methods.
   - Fixed random convolution kernels, pooled features, linear classifier.
   - Top-tier performance arrived only recently, using classic ROCKET-style tricks.

<div style="text-align: center; margin-top: .8em;">

**Does this mean time-series classification is easy?**

@muted{or}

**Current benchmarks do not measure the true difficulty of TSC?**

</div>

<p class="sources">UCR @cite{ucr} · MultiRocket @cite{multirocket}</p>

---

# Inventing for time series, or reusing tabular FM tricks?

<div style="position: relative; width: fit-content; margin: 0 auto; font-family: Impact, 'Anton', 'Arial Black', sans-serif; color: white; text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000, 0 0 2px #000; line-height: 1; text-align: center;">
<img src="img/classif/meme_ts_tfm.png" style="height: 400px; margin: 0; display: block;">
<span style="position: absolute; left: 26%; bottom: 84%; transform: translate(-50%, 50%); font-size: 16px;">INNOVATING<br>FOR TIME<br>SERIES</span>
<span style="position: absolute; left: 64%; bottom: 84%; transform: translate(-50%, 50%); font-size: 16px;">REUSING<br>TABULAR FM<br>TRICKS</span>
</div>

> We should be looking for genuinely novel time-series-native ideas

---

# References and implementation sources

@small{
- Survey of classification TSFMs @cite{tscfmsurvey}
- MantisV2 @cite{mantisv2}
- CauKer @cite{cauker}
- TimeEE @cite{timee}
- MultiRocket @cite{multirocket}
- UCI HAR @cite{ucihar}
}

[Mantis code](https://github.com/vfeofanov/mantis) · [TimeEE code](https://github.com/automl/timee) · [Tutorial notebook](https://github.com/tomMoral/2026-neurips-tutorial-tsfm/blob/main/02-classification.ipynb)

---

# Your turn: follow a sensor window all the way to tokens

@tiny{
| Notebook stop | What to inspect | What to check |
|---|---|---|
| §0: Mantis tokenizer | one HAR channel, every branch | exact forward-pass agreement |
| §1a: frozen features | probe and depth curve | training / validation / test roles |
| §1b: TimeEE | support, queries, ensemble | label budget and fixed batches |
}

@small{
1. **Task**: whole-window labels are not future values.
2. **Mantis**: reusable features. Preserve shape, changes, and scale.
3. **TimeEE**: labelled examples define the task inside the forward pass.

<div style="text-align: center; color: var(--tm-primary); font-weight: 600;">Open <code>02-classification.ipynb</code>: start at Section 0.</div>
}
