// tm: start a reveal.js deck with the tm defaults, include parts, draw <tm-flow> diagrams.
const tm = (() => {
  const vendor = new URL("../vendor/", document.currentScript.src).href;
  const SVG = "http://www.w3.org/2000/svg";

  const html = attrs => Object.entries(attrs).filter(([, v]) => v != null).map(([k, v]) => ` ${k}="${v}"`).join("");
  const comment = (kind, attrs) => `<!-- .${kind}:${html(attrs)} -->`;

  // Commands over markdown: @name<overlay>[options]{arg}{arg}..., backslashes stay for math
  //   @cols[1.1fr 1fr]{left}{right}          columns, widths optional, more arguments wrap to new rows
  //   @card[accent]{Title}{body}             titled card, [hot=2] lights it up at step 2
  //   @stack{a}{b}                           arguments on top of each other, for @only
  //   @only<2>{...} @uncover<2->{...}        beamer overlays (1 is before any click), also on any command
  //   @small{...} @tiny @large @huge         sizes, alone on a line for the rest of the block
  //   @pause                                 alone on a line: the rest of the block on the next click
  //   @img[height=220px, center]{path}       image with a size
  //   @alert{...} @muted{...}                inline: accent colour, grey and smaller
  //   @theorem[Name]{...} @lemma @definition @remark @algorithm @proof   numbered blocks
  //   @fig[height=300px]{path}{caption}      figure with a caption
  //   @svg[steps=a+a_label|b]{path}          inline SVG, its elements with these ids shown step by step
  //   @cite{key1,key2} @references            citations from the .bib given to tm.start, floated right in a title
  //   @section[refs=key1 key2]{Title}{subtitle}   numbered section opener, references listed below
  //   @photo[left, width=40%]{path}{statement}    image filling one side of the slide, text on the other
  //   + item                                 list item on the next click, +1. for numbered lists, +<3> from step 3
//   -- alone on a line (in a part)          the next slide goes below this one, reached with the down arrow
  const ARITY = { card: 2, fig: 2, section: 2, photo: 2, cols: Infinity, stack: Infinity, references: 0 };
  const LABELS = { theorem: "Theorem", lemma: "Lemma", definition: "Definition", remark: "Remark", algorithm: "Algorithm", proof: "Proof" };
  const counters = {}, bib = {}, cited = [];
  const BLOCK = {
    cols: (o, args) => wrap("div", { class: "cols", style: `--cols: ${o.positional ?? `repeat(${args.length}, 1fr)`}` }, args.map(a => block("div", {}, a)).join("")),
    card: (o, [title, body]) => block("tm-card", { heading: title.trim(), tone: o.accent ? "accent" : o.muted ? "muted" : null }, body),
    stack: (o, args) => wrap("div", { class: "r-stack" }, args.map(a => block("div", {}, a)).join("")),
    only: (o, [body]) => block("div", {}, body),
    uncover: (o, [body]) => block("div", {}, body),
    img: (o, [src]) => `\n\n<img src="${src.trim()}"${html({ style: ["width", "height"].filter(k => o[k]).map(k => `max-${k}: ${o[k]}; ${k}: ${o[k]}`).join("; ") || null, class: o.center ? "center" : null })}>\n\n`,
    ...Object.fromEntries(["tiny", "small", "large", "huge"].map(size => [size, (o, [body]) => block("div", { class: size }, body)])),
    // Numbered when the block is written, so the copies of a slide in the PDF keep the same number
    ...Object.fromEntries(Object.entries(LABELS).map(([kind, label]) => [kind, (o, [body]) => {
      const number = kind === "proof" ? "" : ` ${counters[kind] = (counters[kind] ?? 0) + 1}`;
      return block("div", { class: `tm-block ${kind}`, "data-label": `${label}${number}${o.raw ? ` (${o.raw})` : ""}` }, body);
    }])),
    fig: (o, [src, caption]) => wrap("figure", {}, BLOCK.img(o, [src]) + `<figcaption>${expand(caption)}</figcaption>`),
    svg: (o, [src]) => `\n\n<tm-svg src="${src.trim()}" steps="${o.steps ?? ""}"></tm-svg>\n\n`,
    references: () => wrap("ol", { class: "references" }, cited.map(key => `<li>${reference(bib[key])}</li>`).join("")),
    section: (o, [title, body]) => {
      const refs = (o.refs ?? "").split(/\s+/).filter(Boolean);
      for (const key of refs) if (!cited.includes(key)) cited.push(key);
      return wrap("div", { class: "tm-section" },
        wrap("div", { class: "tm-section-head" }, `<span class="tm-num">${counters.section = (counters.section ?? 0) + 1}</span>\n\n${expand(title)}`)
        + (body ? block("div", { class: "tm-section-body" }, body) : "")
        + (refs.length ? wrap("div", { class: "tm-section-refs" }, `<p>References</p><ol class="references">${refs.map(key => `<li>${reference(bib[key])}</li>`).join("")}</ol>`) : ""));
    },
    photo: (o, [src, text]) => wrap("div", { class: o.left ? "tm-photo left" : "tm-photo", style: o.width ? `--width: ${o.width}` : null },
      `<img src="${src.trim()}">` + block("div", {}, text ?? "")),
  };
  const INLINE = {
    alert: (o, [body]) => ["alert", expand(body)],
    muted: (o, [body]) => ["muted", expand(body)],
    cite: (o, [keys]) => ["cite", `[${keys.split(",").map(k => k.trim()).map(k => {
      if (!cited.includes(k)) cited.push(k);
      return bib[k] ? `${authors(bib[k], 2)}, ${bib[k].year}` : `?${k}`;
    }).join("; ")}]`],
  };

  // Minimal BibTeX: @type{key, field = {value} or "value", ...}
  function parseBib(text) {
    for (const entry of text.split(/^@/m).slice(1)) {
      const key = entry.match(/^\w+\s*\{\s*([^,\s]+)/)?.[1];
      if (!key) continue;
      bib[key] = {};
      for (const [, field, value] of entry.matchAll(/(\w+)\s*=\s*[{"]((?:[^{}"]|\{[^{}]*\})*)[}"]/g)) bib[key][field.toLowerCase()] = value.replace(/[{}]/g, "");
    }
  }
  const lastNames = e => (e.author ?? "").split(/\s+and\s+/).map(a => a.includes(",") ? a.split(",")[0].trim() : a.trim().split(/\s+/).pop());
  function authors(e, max) {
    const names = lastNames(e);
    return names.length > max ? `${names[0]} et al.` : names.join(" & ");
  }
  const reference = e => `${authors(e, 3)} (${e.year}). ${e.title}. <em>${e.journal ?? e.booktitle ?? e.publisher ?? ""}</em>`;

  // <tm-svg src steps="a+b|c"> becomes the SVG itself, the listed ids revealed one step after the other
  async function inlineSvgs(text) {
    const tags = [...text.matchAll(/<tm-svg src="([^"]*)" steps="([^"]*)"><\/tm-svg>/g)];
    const files = await Promise.all(tags.map(([, src]) => fetch(src).then(r => r.text())));  // all at once: one round trip, not one per figure
    for (const [k, [tag, , steps]] of tags.entries()) {
      let svg = files[k].replace(/<\?xml[^>]*>|<!DOCTYPE[^>]*>/g, "").replace(/\n\s*\n/g, "\n");
      svg = svg.replace(/<svg /, '<svg class="tm-fig" ');
      steps.split("|").filter(Boolean).forEach((step, i) => {
        for (const id of step.split("+")) svg = svg.replace(`id="${id}"`, `id="${id}" class="fragment" data-fragment-index="${i + 1}"`);
      });
      text = text.replace(tag, svg);
    }
    return text;
  }

  const wrap = (name, attrs, inner) => `\n\n<${name}${html(attrs)}>\n\n${inner}\n\n</${name}>\n\n`;
  const block = (name, attrs, content) => wrap(name, attrs, expand(content));

  // [accent, hot=2] -> {accent: true, hot: "2"}, [1.1fr 1fr] -> {positional: "1.1fr 1fr"}
  function parseOptions(text) {
    const o = {};
    for (const part of text.split(",").map(p => p.trim()).filter(Boolean)) {
      const [k, v] = part.split("=").map(x => x.trim());
      if (v !== undefined) o[k] = v;
      else if (/^[a-z]+$/.test(k)) o[k] = true;
      else o.positional = k;
    }
    o.raw = text.trim();
    return o;
  }

  // Beamer overlays, state 1 being the slide before any click: <1> <3> <2-> <+->, and [hot=3] on a card
  function overlay(spec, o) {
    if (o.hot) return { class: "fragment hot", "data-fragment-index": o.hot - 1 };
    const m = spec?.match(/^(\d+|\+)(-?)$/);
    if (!m) return {};
    if (m[1] === "+") return { class: m[2] ? "fragment" : "fragment current-visible" };
    const n = Number(m[1]);
    if (n === 1) return m[2] ? {} : { class: "fragment fade-out", "data-fragment-index": 1 };
    return { class: m[2] ? "fragment" : "fragment current-visible", "data-fragment-index": n - 1 };
  }

  // Code, inline code and math are copied as is, math escaped so that markdown leaves it intact
  function protectedEnd(src, i) {
    for (const [open, close] of [["```", "```"], ["`", "`"], ["$$", "$$"], ["$", "$"]]) {
      if (src.startsWith(open, i)) {
        const end = src.indexOf(close, i + open.length);
        return end < 0 ? i : end + close.length;
      }
    }
    return i;
  }
  const escapeMath = seg => seg.startsWith("$") ? seg.replace(/[\\_*]/g, "\\$&") : seg;

  function matchBrace(src, i) {
    let depth = 0;
    while (i < src.length) {
      const p = protectedEnd(src, i);
      if (p > i) { i = p; continue; }
      if (src[i] === "\\") { i += 2; continue; }
      if (src[i] === "{") depth++;
      if (src[i] === "}" && --depth === 0) return i;
      i++;
    }
    throw new Error(`Unbalanced braces: ${src.slice(0, 60)}`);
  }

  function expand(src) {
    const indent = Math.min(...src.split("\n").filter(l => l.trim()).map(l => l.match(/^ */)[0].length));
    src = src.split("\n").map(l => l.slice(indent === Infinity ? 0 : indent)).join("\n");
    let out = "", i = 0;
    while (i < src.length) {
      // Line starts here are outside any argument: switches apply to the rest of this block
      if (i === 0 || src[i - 1] === "\n") {
        const line = src.slice(i).match(/^.*/)[0];
        const sw = line.match(/^[ \t]*@(pause|tiny|small|large|huge)[ \t]*$/);
        if (sw) return out + block("div", { class: sw[1] === "pause" ? "fragment" : sw[1] }, src.slice(i + line.length));
        // A zero-width space keeps markdown on: a line starting with <!-- would be raw HTML
        const item = line.match(/^(\s*)\+(?:<(\d+)>)?(\d+\.)? /);
        if (item) {
          out += `${item[1]}${item[3] ?? "-"} \u200b${comment("element", item[2] ? overlay(`${item[2]}-`, {}) : { class: "fragment" })} `;
          i += item[0].length;
          continue;
        }
      }
      const p = protectedEnd(src, i);
      if (p > i) { out += escapeMath(src.slice(i, p)); i = p; continue; }
      const m = /\w/.test(src[i - 1] ?? "") ? null : /^@([a-zA-Z]+)/.exec(src.slice(i, i + 30));
      if (!m || !(m[1] in BLOCK || m[1] in INLINE)) { out += src[i++]; continue; }
      let j = i + m[0].length, spec = null, opts = "";
      if (src[j] === "<") { const k = src.indexOf(">", j); spec = src.slice(j + 1, k); j = k + 1; }
      if (src[j] === "[") { const k = src.indexOf("]", j); opts = src.slice(j + 1, k); j = k + 1; }
      const args = [];
      for (let k = j; args.length < (ARITY[m[1]] ?? 1); k = j) {
        while (/\s/.test(src[k] ?? "") && args.length) k++;
        if (src[k] !== "{") break;
        const end = matchBrace(src, k);
        args.push(src.slice(k + 1, end));
        j = end + 1;
      }
      const o = parseOptions(opts), attrs = overlay(spec, o);
      let rendered;
      if (m[1] in INLINE) {
        const [cls, inner] = INLINE[m[1]](o, args);
        rendered = `<span${html({ ...attrs, class: [cls, attrs.class].filter(Boolean).join(" ") })}>${inner}</span>`;
      }
      else {
        rendered = BLOCK[m[1]](o, args);
        // Overlay attributes go on the outer tag of the block
        if (attrs.class) rendered = rendered.replace(/<[^>]*>/, head => (head.includes(' class="')
          ? head.replace(/ class="([^"]*)"/, (_, c) => ` class="${c} ${attrs.class}"`)
          : head.replace(/^<[\w-]+/, t => `${t} class="${attrs.class}"`)
        ).replace(/>$/, `${html({ "data-fragment-index": attrs["data-fragment-index"] })}>`));
      }
      out += rendered;
      i = j;
    }
    return out;
  }

  // <tm-include src="parts/x.html|md" kicker="Section"> is replaced by the slides of that file
  // The parts are fetched together but expanded in order, as section numbers and citations run across them
  async function include(texts) {
    const pending = [...document.querySelectorAll("tm-include")].map((el, k) => {
      const src = el.getAttribute("src"), kicker = el.getAttribute("kicker"), text = texts[k];
      if (!src.endsWith(".md")) return [el, src, kicker, text];
      // --- separates slides, -- stacks a slide below the previous one (reveal's vertical slides)
      const slide = s => inlineSvgs((kicker ? comment("slide", { "data-kicker": kicker }) + "\n" : "") + expand(s));
      return [el, src, kicker, Promise.all(text.split(/^---\s*$/m).map(async h => (await Promise.all(h.split(/^--\s*$/m).map(slide))).join("\n\n--\n\n")))];
    });
    for (const [el, src, kicker, content] of pending) {
      const tpl = document.createElement("template");
      if (src.endsWith(".md")) {
        const slides = await content;
        const section = document.createElement("section");
        section.dataset.markdown = "";
        section.dataset.separatorVertical = "^\\r?\\n--\\r?\\n$";
        const textarea = document.createElement("textarea");
        textarea.dataset.template = "";
        textarea.textContent = slides.join("\n---\n");
        section.append(textarea);
        tpl.content.append(section);
      } else {
        tpl.innerHTML = content;
        if (kicker) for (const s of tpl.content.children) s.dataset.kicker ??= kicker;
      }
      el.replaceWith(tpl.content);
    }
  }

  // <tm-edge from="a" to="b" step="1" bend="up|down" label="..."> between two <tm-node id>.
  // Each edge is a fragment: it draws itself at its step.
  class TmFlow extends HTMLElement {
    connectedCallback() {
      if (this.querySelector(":scope > svg")) return;
      const svg = document.createElementNS(SVG, "svg");
      for (const edge of this.querySelectorAll("tm-edge")) {
        const g = document.createElementNS(SVG, "g");
        for (const key of ["from", "to", "bend"]) if (edge.hasAttribute(key)) g.dataset[key] = edge.getAttribute(key);
        g.innerHTML = `<path pathLength="1"/><path class="head"/><circle r="13"/><text>${edge.getAttribute("label") ?? edge.getAttribute("step") ?? ""}</text>`;
        if (edge.hasAttribute("step")) {
          g.classList.add("fragment");
          g.dataset.fragmentIndex = edge.getAttribute("step");
        }
        if (!edge.hasAttribute("step") && !edge.hasAttribute("label")) g.querySelector("circle").remove();
        svg.append(g);
        edge.remove();
      }
      this.prepend(svg);
    }

    layout() {
      const box = id => {
        const n = this.querySelector(`#${id}`);
        return { l: n.offsetLeft, r: n.offsetLeft + n.offsetWidth, t: n.offsetTop, b: n.offsetTop + n.offsetHeight, cx: n.offsetLeft + n.offsetWidth / 2, cy: n.offsetTop + n.offsetHeight / 2 };
      };
      // Edge data lives on the <g>, so the slide copies of the PDF export lay out too
      for (const g of this.querySelectorAll(":scope > svg > g")) {
        const { from, to, bend } = g.dataset;
        const a = box(from), b = box(to);
        let d, end, label;
        if (from === to) {
          // Loop above the node
          const [x0, x1, y] = [a.cx - 18, a.cx + 18, a.t];
          d = `M ${x0} ${y} C ${x0 - 40} ${y - 75}, ${x1 + 40} ${y - 75}, ${x1} ${y}`;
          end = [x1, y, Math.PI / 2 + 0.5];
          label = [a.cx, y - 57];
        } else {
          const dir = Math.sign(b.cx - a.cx);
          const y0 = bend === "up" ? a.t + 12 : bend === "down" ? a.b - 12 : a.cy;
          const y1 = bend === "up" ? b.t + 12 : bend === "down" ? b.b - 12 : b.cy;
          const x0 = dir > 0 ? a.r : a.l, x1 = dir > 0 ? b.l : b.r;
          const lift = bend === "up" ? -45 : bend === "down" ? 45 : 0;
          d = `M ${x0} ${y0} C ${x0 + dir * 25} ${y0 + lift}, ${x1 - dir * 25} ${y1 + lift}, ${x1} ${y1}`;
          end = [x1, y1, Math.atan2(-lift, dir * 25)];
          label = [(x0 + x1) / 2, (y0 + y1) / 2 + lift * 0.75];
        }
        const [ex, ey, angle] = end;
        const tip = (da, len) => `${ex - len * Math.cos(angle + da)} ${ey - len * Math.sin(angle + da)}`;
        g.children[0].setAttribute("d", d);
        g.children[1].setAttribute("d", `M ${tip(0.4, 11)} L ${ex} ${ey} L ${tip(-0.4, 11)} z`);
        g.querySelector("circle")?.setAttribute("cx", label[0]);
        g.querySelector("circle")?.setAttribute("cy", label[1]);
        g.querySelector("text").setAttribute("x", label[0]);
        g.querySelector("text").setAttribute("y", label[1]);
      }
    }
  }
  customElements.define("tm-flow", TmFlow);

  // Animations, numbering and takeaways, once reveal.js runs:
  // - under each background video, its vector still (same name, .svg): the first frame when entering forward,
  //   its own last frame once finished, skipped, entered backward or printed;
  // - Next while a video plays jumps to its end; a press within 1 s of the previous one lands on the end of the next step;
  // - one number per slide as the audience sees it: the steps of a scene (anim/Scene_0001_step.mp4, or data-frame) share it,
  //   vertical slides take the number of the slide above, and the count stops before the "Backup" kicker;
  // - a takeaway sits halfway between the content above it and the bottom rule, never higher than 84 px above the slide bottom.
  function pace(fixedTakeaways) {
    const slides = Reveal.getSlides();
    const last = slides.map(s => s.dataset.backgroundVideo?.replace(/\.mp4$/, ".svg"));
    const show = (i, url) => {
      Reveal.getSlideBackground(slides[i]).querySelector(".slide-background-content").style.backgroundImage = url ? `url("${url}")` : "";
    };
    const print = /print-pdf/.test(location.search);
    slides.forEach((s, i) => last[i] && show(i, print ? last[i] : last[i - 1]));
    // Print copies each background into its page once the layout is done
    const printStills = () => slides.forEach((s, i) => {
      const content = last[i] && s.closest(".pdf-page")?.querySelector(".slide-background-content");
      if (content) content.style.backgroundImage = `url("${last[i]}")`;
    });
    if (print) { printStills(); Reveal.on("pdf-ready", printStills); }

    const scene = s => s.dataset.frame ?? s.dataset.backgroundVideo?.match(/anim\/([A-Za-z]+)_\d{4}/)?.[1];
    const number = [];
    slides.forEach((s, i) => {
      const prev = number.at(-1) ?? 0;
      number.push(Reveal.getIndices(s).v > 0 || (i > 0 && scene(s) && scene(s) === scene(slides[i - 1])) ? prev : prev + 1);
    });
    const total = number[slides.findIndex(s => s.dataset.kicker === "Backup") - 1] ?? number.at(-1);
    Reveal.configure({ slideNumber: s => [number[slides.indexOf(s)], "/", total] });

    const video = slide => Reveal.getSlideBackground(slide)?.querySelector("video");
    const finish = i => {
      const v = video(slides[i]);
      show(i, last[i]);
      if (v) { v.pause(); v.style.visibility = "hidden"; }
    };
    let lastPress = 0, rapid = false;
    Reveal.on("beforeslidechange", e => {
      const now = performance.now();
      rapid = now - lastPress < 1000;
      lastPress = now;
      Reveal.getRevealElement().classList.toggle("rapid", rapid);
      const i = slides.indexOf(Reveal.getCurrentSlide()), v = video(slides[i]);
      if (!rapid && e.indexh > Reveal.getIndices().h && v && !v.paused && !v.ended && v.style.visibility !== "hidden") {
        e.preventDefault();
        finish(i);
      }
    });

    const placeTakeaway = s => {
      const block = [...s.children].filter(c => !c.matches(".sources, aside, script, style")).at(-1);
      const quote = block?.matches("blockquote") ? block : block?.querySelector(":scope > blockquote");
      if (!quote || !s.offsetHeight || fixedTakeaways?.test(s.dataset.kicker ?? "")) return;
      // translate leaves the layout alone: nothing to reset before measuring
      block.style.transitionProperty = "opacity, visibility";  // a fragment animates all properties: the shift must not lag
      const box = s.getBoundingClientRect(), k = box.height / s.offsetHeight, y = e => (e.getBoundingClientRect().bottom - box.top) / k;
      const prev = [...s.children].slice(0, [...s.children].indexOf(block)).reverse().find(c => c.getBoundingClientRect().height);
      const sources = s.querySelector(".sources"), rule = sources ? (sources.getBoundingClientRect().top - box.top) / k : s.offsetHeight - 34;  // 34: footer rule above the slide bottom
      const shift = parseFloat(block.style.translate?.split(" ")[1]) || 0, bottom = y(quote) - shift, h = quote.getBoundingClientRect().height / k;
      block.style.translate = `0 ${Math.max(y(prev) + 4 + h, (y(prev) + rule + h) / 2, s.offsetHeight - 84) - bottom}px`;
    };
    placeTakeaway(Reveal.getCurrentSlide());
    document.fonts.ready.then(() => placeTakeaway(Reveal.getCurrentSlide()));
    if (print) slides.forEach(placeTakeaway);
    ["fragmentshown", "fragmenthidden"].forEach(ev => Reveal.on(ev, () => placeTakeaway(Reveal.getCurrentSlide())));
    Reveal.on("slidechanged", e => {
      const i = slides.indexOf(e.currentSlide), back = e.previousSlide && slides.indexOf(e.previousSlide) > i;
      placeTakeaway(e.currentSlide);
      if (!last[i]) return;
      if (back || rapid) {
        finish(i);
        // reveal starts the background video after this event
        video(e.currentSlide)?.addEventListener("play", ev => ev.target.pause(), { once: true });
      } else {
        show(i, last[i - 1]);
        const v = video(e.currentSlide);
        if (v) v.style.visibility = "";
      }
    });
  }

  // Start the deck: include the parts, then reveal.js with the tm defaults.
  // fixedTakeaways: a regexp on the kicker of the slides whose takeaways keep their place in the flow
  async function start({ bib: bibFile, fixedTakeaways, ...config } = {}) {
    const texts = Promise.all([...document.querySelectorAll("tm-include")].map(el => fetch(el.getAttribute("src")).then(r => r.text())));
    if (bibFile) parseBib(await (await fetch(bibFile)).text());
    await include(await texts);
    await Reveal.initialize({
      width: 980, height: 551, margin: 0, center: false, hash: true, transition: "fade",
      slideNumber: "c/t", showSlideNumber: "all", pdfSeparateFragments: true, pdfMaxPagesPerSlide: 1,
      // \hl{x} and \hla{x} in math colour a term of an equation
      katex: { local: vendor + "katex", macros: { "\\hl": "\\textcolor{##1f6f50}{#1}", "\\hla": "\\textcolor{##a8680f}{#1}" } },
      plugins: [RevealMarkdown, RevealHighlight, RevealMath.KaTeX, RevealNotes],
      ...config,
    });
    const layout = () => document.querySelectorAll("tm-flow").forEach(f => f.layout());
    layout();
    Reveal.on("slidechanged", layout);
    Reveal.on("resize", layout);
    Reveal.on("pdf-ready", layout);
    pace(fixedTakeaways);
  }

  return { start };
})();
