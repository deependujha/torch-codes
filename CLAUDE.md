# Torch Codes

An mdBook of reference notes for PyTorch and Lightning. Pages live in `src/` and are listed in `src/SUMMARY.md`.

## Writing notes

- **Follow the template.** `PAGE_TEMPLATE.md` (repo root, not part of the book) shows the layout of a page and every kind of block used: what it is, why, the PyTorch code, gotchas (and the Lightning code, when a page has it).
- **Mostly skip Lightning.** The notes are PyTorch-first. Add a `## Lightning` section only when asked, or when Lightning has its own API for the feature (a `Trainer` flag, a callback). Do not add remarks like "this also works in a `LightningModule`".
- **Adding a section:**
  1. Create a folder `src/NN-section-name/` with an `intro.md` that lists its pages and holds the setup its snippets share (see `src/01-concepts/intro.md`).
  2. Add one file per page: `01-page-name.md`, `02-page-name.md`, ...
  3. List the section and its pages in `src/SUMMARY.md`. Every listed page must exist.
  4. Add the section to the table in `src/intro.md`.
  5. Run `mdbook build`.
- **A topic that needs more than one page gets a parent page with subpages**, not sibling pages in the section, so later additions have a place to go (see `src/02-training-techniques/04-activation-checkpointing/`):
  1. Create a folder `src/NN-section-name/MM-topic-name/` with an `intro.md` that is only a short overview and an index of the subpages.
  2. Add the subpages inside it: `01-page-name.md`, `02-page-name.md`, ... Images go in that folder's own `images/`.
  3. In `src/SUMMARY.md`, list the `intro.md` under the section and nest the subpages one level below it.
  4. The section's `intro.md` and the table in `src/intro.md` link to the topic's `intro.md` only, not to each subpage.
  5. Links to the rest of the book need one more `../` (for example `../intro.md#setup-used-by-the-snippets`).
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
