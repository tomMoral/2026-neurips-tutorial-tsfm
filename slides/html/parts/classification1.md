<!-- .slide: class="part-slide" -->

<div class="part-num">Part 2</div>

# Foundation models for classification

From frozen embeddings to in-context learning.

---

# Roadmap

<div style="height: 300px; display: flex; justify-content: center">

@svg{img/classif/roadmap.svg}

</div>

---

# Classification is also an important task

<div style="position: relative; width: fit-content; margin: 0 auto; font-family: Impact, 'Anton', 'Arial Black', sans-serif; color: white; text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000, 0 0 2px #000; line-height: 1; text-align: center;">
<img src="img/classif/meme_classification_raw_top.png" style="height: 430px; margin: 0; display: block;">
<span style="position: absolute; left: 24%; bottom: 26%; transform: translate(-50%, 50%); font-size: 23px;">PAPER ON<br>CLASSIFICATION TSFM</span>
<span style="position: absolute; left: 81%; bottom: 61%; transform: translate(-50%, 50%); font-size: 33px;">ACCEPTED<br>AT NEURIPS</span>
</div>

---

# Classification is also an important task

<div style="position: relative; width: fit-content; margin: 0 auto; font-family: Impact, 'Anton', 'Arial Black', sans-serif; color: white; text-shadow: -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000, 1px 1px 0 #000, 0 0 2px #000; line-height: 1; text-align: center;">
<img src="img/classif/meme_classification_raw_bottom.png" style="height: 430px; margin: 0; display: block;">
<span style="position: absolute; left: 14%; bottom: 48%; transform: translate(-50%, 50%); font-size: 18px;">REVIEWER<br>ASKING "DOES<br>IT WORK<br>FOR FORECASTING"</span>
<span style="position: absolute; left: 49%; bottom: 38%; transform: translate(-50%, 50%); font-size: 20px;">PAPER ON<br>CLASSIFICATION TSFM</span>
<span style="position: absolute; left: 88%; bottom: 70%; transform: translate(-50%, 50%); font-size: 25px;">ACCEPTED<br>AT<br>NEURIPS</span>
</div>

---

# Two types of tasks

@small{
@cols{
  @card[accent]{Generative}{Model possible data from the input}

  | Domain | Task | Models |
  |---|---|---|
  | Language | continue text | [GPT-5](https://openai.com/gpt-5/)<br>[Claude Opus 4.5](https://www.anthropic.com/news/claude-opus-4-5) |
  | Vision | complete image | [FLUX.1 Fill](https://docs.bfl.ml/flux_1_fill)<br>[SDXL Inpainting](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) |
}{
  @uncover<2->{
  @card{Discriminative}{Classify into a known category}

  | Domain | Task | Models |
  |---|---|---|
  | Language | sentiment classification | [DeBERTaV3](https://arxiv.org/abs/2111.09543)<br>[RoBERTa](https://arxiv.org/abs/1907.11692) |
  | Vision | image classification | [DINOv3](https://arxiv.org/abs/2508.10104)<br>[PEcore](https://arxiv.org/abs/2504.13181) |
  }
}
}

@uncover<2->{
> (Often) different pre-training objectives, but similar backbones.
}

---

# Classification foundation models timeline

<div style="position: relative; width: 100%;">
<img src="img/classif/classification-tsfm-timeline-transparent.png" style="width: 100%; margin: 0; display: block;">
<svg viewBox="0 0 1000 1000" preserveAspectRatio="none" style="position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none;"><path d="M128,575 C146,575 145,560 145,500" fill="none" stroke="#7ABBA8" stroke-opacity=".65" stroke-width="1.2" vector-effect="non-scaling-stroke"/></svg>
<a href="https://arxiv.org/abs/2302.11939" style="position: absolute; left: 10.3%; bottom: 42.5%; transform: translate(-50%, 50%); padding: 1px 5px; border: 1px solid #7ABBA8; border-radius: 3px; background: #E8F4F0; color: #24221d; font-family: 'Times New Roman', 'TeX Gyre Termes', serif; font-weight: bold; font-size: 12px; line-height: 1.2;">GPT4TS</a>
</div>

<p class="sources">Survey and figure @cite{tscfmsurvey} · GPT4TS @cite{gpt4ts}</p>

---

# Overview of learning paradigms

@svg{img/adapt.svg}

---

# Human activity recognition task

@small{
<u>Data for today</u>: UCI Human Activity Recognition dataset.

**Multivariate time series**: 9 total-acceleration axes measured using a smartphone.
}

@img[height=310px, center]{img/classif/har-data.svg}

<p class="sources">UCI HAR @cite{ucihar}</p>
