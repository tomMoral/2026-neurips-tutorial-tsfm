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
  | Language | continue text | [Claude Fable 5.2](https://arena.ai/leaderboard/chat/text/creative-writing)<br>[Gemini 4 Argon](https://arena.ai/leaderboard/chat/text/creative-writing) |
  | Vision | complete image | [GPT-Image-2.5 Sunburst](https://arena.ai/leaderboard/image-edit)<br>[Qwen-Image-2.1](https://arena.ai/leaderboard/image-edit) |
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

@uncover<3->{
> (Often) different pre-training objectives, but similar backbones.
}

---

# Classification foundation models timeline

@img[width=92%, center]{img/classif_timeline.svg}

<p class="sources">Survey @cite{tscfmsurvey} · GPT4TS @cite{gpt4ts}</p>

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
