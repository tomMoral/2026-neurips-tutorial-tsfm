<!-- .slide: class="part-slide" -->

<div class="part-num">Background</div>

# What is a time series?

Order, seasonality, drift, and what comes with a series.

---

# Paris counts its bikes to plan its lanes before they jam

@cols[1fr 1fr]{
  @img[height=225px, center]{img/bike_jam.jpg}

  <p style="text-align: center; margin: .2em 0 0; font-size: .6em">Riding to NeurIPS from the Concorde.<br><span style="color: var(--tm-muted); font-size: .7em">Photo: Pexels</span></p>
}{
  - Bike traffic on Bd Sébastopol nearly doubled from 2020 to 2025.
  - The city counts bikes at about 130 sites, every hour, to decide where to widen or open a lane.
  - Each counter turns bikes into one number per hour: a time series.
}

@uncover<2->{
> A time series is a quantity that evolves with time,<br>observed at successive times.
}

---

<!-- .slide: class="tm-video" data-background-video="img/anim/Shuffle_0000_order.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/Shuffle_0001_shuffle.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

# Time series are everywhere, at every scale of time

| Example | Series | Sampling |
|---|---|---|
| Sleep stages, brain-computer interfaces | EEG | 1 ms |
| Grid balancing | Electricity load | 15 min |
| The Paris counters of this tutorial | Bike counts | 1 hour |
| Stock planning | Retail sales | 1 day |
| Mauna Loa since 1958 | Atmospheric CO$_2$ | 1 month |
| Light curves of telescopes | Variable stars | irregular |

> Sampling frequencies span about ten orders of magnitude.

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0000_day.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0001_week.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0002_year.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0003_years.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0004_events.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/TimeScales_0005_changes.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->
