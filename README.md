# Torch Codes

Helpful codes and to-the-point notes for PyTorch and Lightning: how to do one thing (clip gradients, use AMP, schedule the learning rate, compile a model), why it works, and the code for it in both.

Read it at <https://deependujha.github.io/torch-codes/>.

## Writing

```sh
make setup   # cargo install mdbook + deps
make serve   # live preview at localhost:3000
```

Pages live in `src/`. Add a page by listing it in `src/SUMMARY.md`; every listed page must exist (`create-missing = false`).

Callouts use GitHub-style alerts (`> [!NOTE]`, `> [!TIP]`, `> [!WARNING]`, `> [!CAUTION]`).

Pushing to `main` builds the book and deploys it to GitHub Pages.
