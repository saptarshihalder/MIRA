# Universal Pool Transformers: manuscript for Scientific Reports

Springer Nature template (`sn-jnl`, style `sn-nature`). `main.tex` and `supplementary.tex` are generated: edit the parts, not
these two files.

| File | Content |
|---|---|
| `front.tex`, `part_*.tex`, `back.tex` | main paper, in the order given in `tools/build.py` |
| `si_*.tex` | the Supplementary Note, Sections 1 to 11 |
| `references.bib` | references (conference papers are stored as `@article`, because `sn-nature.bst` drops the name of the proceedings of `@inproceedings`) |
| `tools/text.json` | title, abstract and other text that depends on the results |
| `tools/values.json` | every number of the text and every result table; written by `tools/make_results.py` from `experiments/evidence_pool/results` |

    python tools/make_results.py      # result files -> values.json
    python tools/fig_floor.py         # figures 1 to 5: fig_floor, fig_patterns, fig_network, fig_results, fig_failures
    python tools/build.py             # parts + values -> main.tex, supplementary.tex, with checks (labels, citations, words)
    python tools/submission.py <empty folder> --cls <folder with sn-jnl.cls and sn-nature.bst>    # the files to upload

`cover_letter.tex` is the letter to the editors. Text in square brackets in it, and the statements on contributions, competing
interests and funding in `tools/text.json`, must be completed by the authors.

The numbers come from `experiments/evidence_pool`; its `README.md` describes how to train and score the networks.
