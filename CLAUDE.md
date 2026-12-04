# Torch Codes

An mdBook of reference notes for PyTorch and Lightning. Pages live in `src/` and are listed in `src/SUMMARY.md`.

## Writing notes

- **Follow the template.** `PAGE_TEMPLATE.md` (repo root, not part of the book) shows the layout of a page and every kind of block used: what it is, why, the PyTorch code, the Lightning code, gotchas.
- **Lightning block only where Lightning has its own way of doing it.** Feature pages (LR schedulers, gradient clipping, AMP, ...) get a `## Lightning` section. Concept pages (modules, hooks, grad modes, ...) do not.
- **Adding a section:**
  1. Create a folder `src/NN-section-name/` with an `intro.md` that lists its pages and holds the setup its snippets share (see `src/01-concepts/intro.md`).
  2. Add one file per page: `01-page-name.md`, `02-page-name.md`, ...
  3. List the section and its pages in `src/SUMMARY.md`. Every listed page must exist.
  4. Add the section to the table in `src/intro.md`.
  5. Run `mdbook build`.
- **Run every snippet before adding it**, and make printed values shown in comments match the real output. Say so when code needs a GPU.
- Snippets in a section reuse the setup in that section's `intro.md`. Do not redefine the model and data on every page.
- Use the current APIs: `torch.autocast(...)` and `torch.amp.GradScaler(...)`, not `torch.cuda.amp.*`. Lightning is `import lightning as L`.
- **Never hotlink images.** Download every image into the `images/` folder next to the page (for example `src/02-training-techniques/images/`) and reference it with a relative path, so links cannot break.
- Give each image a descriptive `snake_case` filename and meaningful alt text.
- Embed with `<img src="images/name.png" alt="..." style="background: #fff; padding: 8px; border-radius: 6px;">` so it stays readable in dark themes.
- Put a credit line directly under each image: `*Image: [source](url) (license).*`. This is personal & private learning resource, so strict license compliance is not required.
- Notes should be easy to follow, well structured, and end to end. Do not repeat information, but when in doubt prefer a longer page over leaving something out.
- Math renders with MathJax (`mathjax-support = true` in `book.toml`). Inline: `\\( x^2 \\)`. Display: `\\[ x^2 \\]` or `$$ x^2 $$`. Single `$...$` does not work. Keep shape traces and ASCII pipelines in `text` code blocks.
- Callouts use GitHub-style alerts (`> [!NOTE]`, `> [!TIP]`, `> [!WARNING]`, `> [!CAUTION]`).

## Build

`mdbook build` must pass before finishing. `create-missing = false`, so every page in `SUMMARY.md` must exist.
