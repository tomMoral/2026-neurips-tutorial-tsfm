<!-- .slide: class="part-slide" -->

<div class="part-num">Background</div>

# What is a foundation model?

Everywhere in language and vision nowadays.

---

# One pretrained model, many tasks, in every modality

<div class="paper-pile">
  <figure style="left: 10px; top: 0px; rotate: -1.5deg"><figcaption><b>BERT</b>, 2018: one encoder, fine-tuned for 11 tasks</figcaption><img src="img/fm/1810.04805.png"></figure>
  <figure class="fragment" data-fragment-index="1" style="left: 70px; top: 28px; rotate: 1deg"><figcaption><b>GPT-3</b>, 2020: new tasks from a prompt</figcaption><img src="img/fm/2005.14165.png"></figure>
  <figure class="fragment" data-fragment-index="2" style="left: 130px; top: 56px; rotate: -0.5deg"><figcaption><b>Foundation models</b>, 2021: the name</figcaption><img src="img/fm/2108.07258.png"></figure>
  <figure class="fragment" data-fragment-index="3" style="left: 190px; top: 84px; rotate: 1.5deg"><figcaption><b>CLIP</b>, 2021: zero-shot image classification</figcaption><img src="img/fm/2103.00020.png"></figure>
  <figure class="fragment" data-fragment-index="4" style="left: 250px; top: 112px; rotate: -1.5deg"><figcaption><b>TabPFN</b>, 2022: trained on synthetic tables only</figcaption><img src="img/fm/2207.01848.png"></figure>
  <figure class="fragment" data-fragment-index="5" style="left: 310px; top: 140px; rotate: 1deg"><figcaption><b>Segment Anything</b>, 2023: one model, any object</figcaption><img src="img/fm/2304.02643.png"></figure>
  <figure class="fragment" data-fragment-index="6" style="left: 370px; top: 168px; rotate: -0.5deg"><figcaption><b>DINOv2</b>, 2023: frozen features for vision</figcaption><img src="img/fm/2304.07193.png"></figure>
  <figure class="fragment" data-fragment-index="7" style="left: 430px; top: 196px; rotate: 1.5deg"><figcaption><b>TabICLv2</b>, 2026: tables in context</figcaption><img src="img/fm/2602.11139.png"></figure>
  <div class="pile-veil fragment" data-fragment-index="8"></div>
  <div class="pile-box fragment" data-fragment-index="8">A foundation model is trained once on broad data, then adapted to many tasks.</div>
</div>

<p class="sources">BERT @cite{bert} · GPT-3 @cite{gpt3} · CLIP @cite{clip} · Foundation models @cite{bommasani} · Segment Anything @cite{sam} · DINOv2 @cite{dinov2} · TabPFN @cite{tabpfnv1} · TabICLv2 @cite{tabicl2}</p>

---

# Pretrain once, then learn the task with a few labels or in context

@svg[steps=ft|icl]{img/adapt.svg}

<p class="sources">BERT @cite{bert} · DINOv2 @cite{dinov2} · Mantis @cite{mantis} · GPT-3 @cite{gpt3} · TabICLv2 @cite{tabicl2}</p>

---

# Time series foundation models: three years, three kinds of tasks

@img[width=96%, center]{img/history.svg}

> A young field still expanding fast: the recipe is not settled yet.
