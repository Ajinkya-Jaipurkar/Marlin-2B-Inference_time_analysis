# Paper: Marlin-2B dense video captioning (skeleton)

```bash
cd paper && latexmk -pdf main.tex      # needs texlive-latex-extra (todonotes), latexmk
```

| File | What |
|---|---|
| `main.tex` | CVPR-like two-column layout, with a switch to the official kit (`cvpr.sty`) |
| `sections/` | One file per section. Abstract, Method and Results are **outlines only** |
| `numbers.tex` | The only place numbers enter the paper, each with its source run dir |
| `references.bib` | 47 entries, each checked against arXiv or the publisher; see `CITATIONS.md` |
| `PLAN.md` | Figure and table plan, mapping each claim to the run behind it |
| `NOVELTY.md` | Novelty check against the closest prior work |

Conventions: `\outline{}` = an argument still to write; `\evidence{}` = the experiment
that backs it; `\tbd{}` = a missing result or decision. A submission build must have none.
