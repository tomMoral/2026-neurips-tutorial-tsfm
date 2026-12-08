<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0000_counter.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0001_covariates.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0002_bike_forecast.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0003_bike_classification.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0004_bike_anomaly.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0005_bike_event.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0006_city.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0007_electrodes.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0008_eeg_forecast.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0009_eeg_classification.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0010_eeg_anomaly.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

<!-- .slide: class="tm-video" data-background-video="img/anim/BikesToEEG_0011_eeg_event.mp4" data-background-video-muted data-background-size="contain" data-background-color="#f5f0e4" data-transition="none" data-background-transition="none" -->

---

# One time series, many tasks to solve

| Task | Input | Output | Example |
|---|---|---|---|
| @alert{Forecasting} | the past of a series | its future | bikes tomorrow |
| @alert{Classification} | a whole series | a label | sleep stage of an EEG epoch |
| Regression | a whole series | a number | age from an ECG |
| Event detection | a series | when events happen | a strike day |
| Anomaly detection | a series | flagged times | a broken counter |
| Clustering | many series | groups | commute or leisure counters |

> Part 1 covers forecasting, part 2 classification, part 3 the EEG modality.
