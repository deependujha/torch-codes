# Torch Codes

An mdBook of reference notes for PyTorch and Lightning. Pages live in `src/` and are listed in `src/SUMMARY.md`.

## Writing notes

- **Follow the template.** `src/00-template/` shows the layout of a section and of a page: what it is, why, the PyTorch code, the Lightning code, gotchas. Adding a section is described in `src/00-template/intro.md`.
- **Run every snippet before adding it**, and make printed values shown in comments match the real output. Say so when code needs a GPU.
- Snippets in a section reuse the setup in that section's `intro.md`. Do not redefine the model and data on every page.
- Use the current APIs: `torch.autocast(...)` and `torch.amp.GradScaler(...)`, not `torch.cuda.amp.*`. Lightning is `import lightning as L`.
- **Never hotlink images.** Download every image into the `images/` folder next to the page (for example `src/01-training-techniques/images/`) and reference it with a relative path, so links cannot break.
- Give each image a descriptive `snake_case` filename and meaningful alt text.
- Embed with `<img src="images/name.png" alt="..." style="background: #fff; padding: 8px; border-radius: 6px;">` so it stays readable in dark themes.
- Put a credit line directly under each image: `*Image: [source](url) (license).*`. This is personal & private learning resource, so strict license compliance is not required.
- Notes should be easy to follow, well structured, and end to end. Do not repeat information, but when in doubt prefer a longer page over leaving something out.
- Math renders with MathJax (`mathjax-support = true` in `book.toml`). Inline: `\\( x^2 \\)`. Display: `\\[ x^2 \\]` or `$$ x^2 $$`. Single `$...$` does not work. Keep shape traces and ASCII pipelines in `text` code blocks.
- Callouts use GitHub-style alerts (`> [!NOTE]`, `> [!TIP]`, `> [!WARNING]`, `> [!CAUTION]`).

## Build

`mdbook build` must pass before finishing. `create-missing = false`, so every page in `SUMMARY.md` must exist.
