# TMLR submission plan (2026-12-25). Nothing has been submitted, uploaded or published.

Sources: **[template]** opened, https://raw.githubusercontent.com/JmlrOrg/tmlr-style-file/main/main.tex.
**[search]** web-search summary of https://jmlr.org/tmlr/author-guide.html, /faq.html, /editorial-policies.html
(jmlr.org is blocked, not opened). **[unverified]** our inference.

## Decisions Shorya must take first
- [ ] **The repo `vassu-v/ccdt-research-baseline` is public** (checked with the repo list, 2026-12-25). It holds the
      draft, the plan and the results, so a reviewer could find the author by searching. Consider making it private
      before submitting. [unverified: whether TMLR treats a public repo as a breach]
- [ ] **LLM policy [search]:** authors may use LLM tools and are fully responsible; use must be stated in a first-page
      footnote; ideas, claims and results are expected to be human-sourced; LLMs cannot be authors. Much of this project
      was run by Claude sessions. Decide whether that expectation is met, state the real extent of use, and check every
      claim and number yourself. Read the live FAQ first.
- [ ] Accept the risk that an inconclusive one-pair result is judged too weak. A second pair or an accuracy test would
      need GPU time.

## Paper
- [ ] Move to the TMLR LaTeX style, default (anonymous) mode, with no [accepted] or [preprint] option [template].
- [ ] Turn "Language-model assistance was used" into a first-page footnote that says how it was used [search].
- [ ] Replace bare arXiv IDs with BibTeX entries. Citation check: `review/citations-2026-12-25.md`.
- [ ] Keep the Broader Impact Statement (optional in the template; required only for significant risk of harm [search]).
- [ ] No acknowledgments or author contributions before acceptance [template].
- [ ] Appendix A line "Anonymised code and result link: not yet available": change to "in the supplementary material".
- [ ] Claims against evidence: one pair, 64 traces, no accuracy claim, joint verdict ambiguous, follow-up not run,
      "pre-registered" means a dated internal plan. Do not strengthen any of these when editing.
- [ ] Recheck every number against the result files in the packaged copy.
- [ ] Declare any overlapping submission; non-archival venues and arXiv are allowed overlap [search]. An arXiv posting
      with names weakens anonymity in practice [unverified].

## Anonymised supplement (ZIP or PDF, at most 100 MB [search]; build outside the repo; do not publish)
Include:
- `scripts/`: `e1_reversion.py`, `e1_report.py`, `e1_weight_ci.py`, `test_e1_toy.py`.
- `notebooks/E1_reversion_diagnostic.ipynb` with outputs and metadata cleared.
- P1 output-level results: `config.json`, `function_summary.json`, `traces.jsonl`, `gptq_rows*.jsonl`, `weights_*`.
- `results/e1-weights-local/` for P1, P4, C1.
- A short new README: how to reproduce each table, library versions known and not recorded, model revisions, licences.
- An anonymised copy of the decision rules and amendments (Table 0) with their dates.

Leave out: `.git/`, `.github/`, `.claude/`, `CLAUDE.md`, `STATUS.md`, `SKILLS_*.md`, `READING.md`, `README.md`, `docs/`,
`topic/`, `kaggle/`, `scripts/kaggle_bundle.py`, all E2 files, `*.log`, and any `.zip` already in `results/`.

Scrub and then verify:
- [ ] Names, usernames and emails: the owner's names, GitHub and Kaggle account names, Hugging Face user name, mailbox
      and organisation names.
- [ ] Repo name and URL, Kaggle kernel slugs (`qr-...` folder names), `/kaggle/working` paths, session links and IDs,
      commit trailers and tokens. Public model and dataset names stay.
- [ ] Open every zip, notebook and PNG; check image metadata and PDF author fields.
- [ ] Run a case-insensitive grep for each identifier over the unpacked ZIP; expect no hits. Keep the identifier list
      outside the package.
- [ ] Check that the toy tests still run from the unpacked copy.

## Submit (Shorya only)
- [ ] OpenReview profile, conflicts and action-editor suggestions [unverified]; upload PDF and ZIP.
