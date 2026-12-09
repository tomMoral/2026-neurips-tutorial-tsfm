<!-- .slide: class="part-slide" -->

<div class="part-num">Conclusion</div>

# Which model, for which task?

What we take home, and how to keep checking it.

---

<!-- .slide: class="even-cards" -->

# Foundation models: one pretraining, many tasks?

@cols{
  @card{Forecasting}{
  - Forecasts are good on average, and keep improving on GIFT-Eval and fev-bench.
  - Still open: long contexts and unhelpful covariates.
  }
}{
  @card[accent]{Classification}{
  - Tokens adapted to time series are key.
  - Synthetic pretraining nearly matches real data.
  - Most ideas come from tabular FMs.
  }
}{
  @card{EEG}{
  - Spatial information enables cross-subject generalization.
  - Results are uneven across tasks.
  - A generic TSFM beats every EEG FM.
  }
}

> Pretrain once, but check on your own task.

---

<!-- .slide: class="fig-mid" -->

# TSRadar: no model leads on every task

@svg[steps=fc|cl|eeg|takeaway|c3]{img/tsradar.svg}

@uncover<5->{
> <span class="fragment strike" data-fragment-index="5">The best forecaster is not the best classifier</span>: benchmark the task you need.
}

<p class="sources">GIFT-Eval @cite{gifteval} · fev-bench @cite{fevbench} · UCR @cite{ucr} · Timestral @cite{timestral} · TimesFM 3 @cite{timesfm3} · t0 @cite{t0} · Chronos-3 @cite{chronos3} · TimEE @cite{timee} · Mantis @cite{mantis} · REVE @cite{reve} · CBraMod @cite{cbramod} · EEGNet @cite{eegnet} · Jean Zay run of 7 December, EEG axis: 8 datasets</p>

---

# TSRadar: every model, every task, one protocol

@img[width=74%, center]{img/benchopt_add.svg}

@uncover<2->{@small{In TSRadar: GIFT-Eval, fev-bench, UCR and EEG as data, 18 models, a leakage check.<br>We are adding datasets, and two tasks: event and anomaly detection.}}

@uncover<3->{
> A benchmark you can run on your data beats a leaderboard you can only read.
}

<p class="sources">Benchopt @cite{benchopt} · GIFT-Eval @cite{gifteval} · fev-bench @cite{fevbench} · UCR @cite{ucr}</p>

---

<!-- .slide: class="vcenter" -->

# Join TSRadar: bring your model, your data, your task

@cols[1.5fr 1fr]{
  - **Your model**: one solver file, and it runs on every task it supports.
  - **Your data**: one dataset file, for a domain the suites miss.
  - **Your task**: anomaly and event detection are opening now.
  - **Your compute**: run a suite, share the results.
}{
  @img[height=150px, center]{img/benchmark_qr.svg}

  <p style="text-align: center; font-size: .6em; margin: .2em 0">github.com/benchopt/benchmark_tsfm<br><span style="color: var(--tm-muted)">benchmark_tsfm today, TSRadar soon<br>21 contributors so far</span></p>

  <p style="text-align: center; margin: .3em 0 0; font-size: .7em; color: #a8680f; font-weight: 600"><svg viewBox="0 0 24 24" style="height: 1em; width: 1em; vertical-align: -.12em; margin: 0"><path d="M12 2l2.9 6.9 7.1.6-5.4 4.7 1.7 7.3L12 17.6 5.7 21.5l1.7-7.3L2 9.5l7.1-.6z" fill="#a8680f"/></svg> Star it on GitHub</p>

  @img[height=60px, center]{img/benchopt_logo.svg}
}

> Benchmarks are built by their community: come build this one with us.
