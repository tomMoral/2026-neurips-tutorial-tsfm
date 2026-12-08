# HTML slides

The slides presented at the tutorial: a reveal.js deck written in Markdown.

- View them with `python present.py`: it serves this folder and opens the deck in the browser.
  F for full screen, S for the speaker view, Esc for the overview.
- Each part is a Markdown file in `parts/`, in the order set by `index.html`.
  Slides are separated by `---`, notebook results stacked under a slide by `--`.
- The `@` commands (`@cols`, `@card`, `@img`, `@svg`, `@uncover`, `@cite`, ...) are listed at the top of `lib/tm/tm.js`.
  `@cite{key}` reads `refs.bib`.
- Figures live in `img/`, with the scripts that draw them.
- `export_pdf.py <out.pdf>` prints the deck to PDF with headless Chromium (Playwright).
