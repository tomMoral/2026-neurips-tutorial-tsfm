<!-- .slide: class="part-slide" -->

<div class="part-num">Part 1 · Wrap-up</div>

# What the bikes said

Back from the notebook.

---

# On the bikes, covariates help where the series alone cannot know

@cols[1.2fr 1fr]{
  - Weeks with a public holiday (notebook §7): Timestral 0.98 to 0.86 MASE with the public and school holidays.
  - Past weather (notebook §8), over 10 streets: t0 0.902 to 0.883 MASE. A shuffled weather gives 0.906: the small gain is the weather.
}{
  @card[muted]{Not always}{In the t0 report, known-future covariates hurt 11 of 30 tasks. Models do not yet ignore a useless covariate.}
}

> Test a covariate with a placebo before trusting it.

---

# On the bikes, a long context beats learning across sites

@cols[1.2fr 1fr]{
  - Both directions of a street, forecast jointly (notebook §6): no gain, within ±0.005 MASE over 10 streets.
  - 118 counters with almost no missing hours (notebook §9), Chronos-2 with cross-learning: 0.962 to 0.941 with 2048 steps of context.
  - A longer context alone, from one week to 2048 steps: 1.079 to 0.962.
}{
  @card[muted]{Where it should help}{Short histories: a counter just installed. The Chronos-2 report also finds only modest gains from cross-learning.}
}

> Joint and cross-series modelling is the weakest evidence of the recipe.
