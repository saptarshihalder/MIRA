# One joint density protects virtual sensors: manuscript for Scientific Reports

Springer Nature template (`sn-jnl`, style `sn-nature`). `main.tex` and `supplementary.tex` are generated: edit the parts, not
these two files.

| File | Content |
|---|---|
| `front.tex`, `part_*.tex`, `back.tex` | main paper, in the order given in `tools/build.py` |
| `si_*.tex` | the Supplementary Note, in the order given in `tools/build.py` |
| `references.bib` | references (conference papers are stored as `@article`, because `sn-nature.bst` drops the name of the proceedings of `@inproceedings`) |
| `tools/text.json` | title, abstract and other text that depends on the results |
| `tools/values.json` | every number of the text and every result table; written by `tools/make_results.py` (with `second_test.py`, `third_test.py`, `third_more.py`, `snow_test.py`, `fourth_test.py` and others in the same folder) from `experiments/evidence_pool/results` |

    python tools/make_results.py      # result files -> values.json
    python tools/fig_floor.py         # Figure 1; then `fig_patterns.py` (2), `fig_design.py <results/example_second.npz>` (3), `fig_second.py` (4), `fig_third.py` (5), `fig_certificate.py` (6), `fig_lab.py` (7)
    python tools/fig_results.py       # figures of the Supplementary Note: fig_results.py, fig_failures.py, fig_operation.py
    python tools/build.py             # parts + values -> main.tex, supplementary.tex, with checks (labels, citations, words)
    python tools/submission.py <empty folder> --cls <folder with sn-jnl.cls and sn-nature.bst>    # the files to upload

`cover_letter.tex` is the letter to the editors. Text in square brackets in it, and the statements on contributions, competing
interests and funding in `tools/text.json`, must be completed by the authors.

The numbers come from `experiments/evidence_pool`; its `README.md` describes how to train and score the networks.
