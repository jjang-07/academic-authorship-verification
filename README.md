# Authorship Verification for Academic Integrity

Given two pieces of writing, did the same person write both?

This research investigates whether recurring patterns in writing style can help determine if two texts share an author. In education, the question is whether a new submission is consistent with a student’s previous writing. The work evaluates classical stylometry and large language models, with an emphasis on making the evidence behind each decision inspectable.

| Version | Approach | Status |
|---|---|---|
| **V1** | Classical ML with n-gram features and handcrafted stylometry | Complete |
| **V2** | Single-agent and multi-agent LLM verification with feature-grounded and text-only variants | Complete (research prototype) |

> **Timeline:** This work was done between **May 2025 and March 2026**. It was developed locally and pushed to GitHub in one commit at the end, so the commit history doesn't show the full development timeline.

---

## Publications and educational resources

- **CSCI 2025 proceedings · Springer Nature** — [Authorship Verification for Academic Dishonesty in the Era of AI](https://link.springer.com/chapter/10.1007/978-3-032-28457-0_19) by Jun Jang and Thai Le.
- **AAAI-26 Student Abstract** — [Style-First Authorship Verification for Academic Integrity in the Generative AI Era](https://ojs.aaai.org/index.php/AAAI/article/download/42225/46186) by Jun Jang, Thai Le, and Bo Wang.
- **NeurIPS 2025 Education Resource Showcase** — [Understanding the Evolution of AI through the Lens of Authorship Verification](https://openreview.net/forum?id=Eu5JMON9Gs) by Jun Jang, Bo Wang, and Thai Le. The educational video uses authorship verification to explain classical machine learning, deep learning, LLMs, and multi-agent systems. [Resource overview](https://openreview.net/attachment?id=Eu5JMON9Gs&name=cover_page).
- **Related work · IEEE ICECET 2024** — [The Art of Deepfake Text Obfuscation: Lessons Learned From a Manual, First-Person Perspective](https://ieeexplore.ieee.org/abstract/document/10698238) by Jun Jang and Thai Le.

## How it works

### V1 — Classical stylometric verification

1. **Build labeled document pairs.** The Reuters preprocessing pipeline groups articles by author, constructs balanced same-author and different-author pairs, and saves tokenized and annotated pairs as JSONL. NLTK provides Treebank tokenization, POS tagging, noun-phrase chunks, and chunk subtree patterns. See [data processing](data_processing.py) and [preprocessing](preprocessing.py).
2. **Represent writing style at two levels.** A scikit-learn [FeatureUnion](features.py) combines character, POS, and chunk n-grams with function-word frequencies, masked stop-word patterns, punctuation, word lengths, and vocabulary richness. A second block measures CEFR vocabulary levels, sentence length and rhythm, sentence types, adverb placement, readability, and GPT-2 perplexity over overlapping windows.
3. **Compare documents symmetrically.** The [pair pipeline](postprocessing.py) uses absolute differences and Jensen–Shannon comparisons for selected distributions. The default five-fold workflow fits vectorizers, scalers, and PCA on each training fold. It reduces the high-dimensional block to 12 principal components and appends the handcrafted comparisons.
4. **Train and evaluate competing classifiers.** The [classifier module](classifier.py) includes logistic regression, random forest, SVM, k-nearest neighbors, gradient boosting, and Gaussian naïve Bayes, with default and grid-searched configurations. Gradient boosting gave the best reported original V1 result.

The [AAAI-26 student abstract](https://ojs.aaai.org/index.php/AAAI/article/download/42225/46186) describes the style-first approach and reports an improvement of over 25% relative to token-only baselines.

### V2 — LLM-based verification and adversarial debate

V2 supports two ways to give agents stylistic evidence:

- **Feature-grounded.** The [extractor](features/handcrafted.py) extends V1-style measurements with POS transitions, clause structure, sentence openings, dependency depth, discourse connectives, hedging, contractions, pronouns, and punctuation. The [evidence packet](features/evidence_packet.py) presents side-by-side measurements and highlights differences using feature-specific thresholds. An optional [FAISS retriever](retrieval/) searches L2-normalized stylometric vectors and supplies nearby writing excerpts when configured. An [in-context Analyst variant](agents/analyst_agent_icl.py) uses four worked examples.
- **Text-only.** The [close-reading prompts](agents/prompts/) give agents up to 2,500 characters from each text and ask them to compare sentence rhythm, syntax, punctuation, and recurring wording habits, and to test whether apparent differences could be explained by topic or register. The reported text-only Reuters configuration uses GPT-5.4 for the Analyst and Judge and Claude Opus 4.6 for the Skeptic.

In both paths, the **Analyst** gives an initial verdict and supporting evidence, the **Skeptic** challenges that evidence and considers alternate explanations, and the **Judge** weighs the arguments and returns a verdict, confidence, decisive factors, and an educator-facing summary. A second round optionally gives the Analyst a chance to rebut the Skeptic. See the [feature-grounded orchestrator](debate/orchestrator.py) and [text-only orchestrator](debate/orchestrator_textonly.py).

**Experiment infrastructure.** The [shared agent layer](agents/base_agent.py) integrates OpenAI and Anthropic, parses role-specific responses, and retries transient API errors with backoff. The [experiment runner](evaluation/ablation.py) supports mock dry runs and saves text-only JSONL traces containing raw model responses, verdicts, confidence, challenges, optional rebuttals, timings, and errors. The [inspection CLI](experiments/inspect_results.py) reads those traces for per-pair error analysis.

**Interpretability and demo.** [SHAP TreeExplainer](interpretability/shap_analysis.py) attributes predictions from the gradient-boosting classifier to individual pair features. The [trace formatter](interpretability/trace_parser.py) turns the agents’ verdicts and cited evidence into an educator-facing report. The [AI INK Flask demo](web/) lets users submit two texts and inspect either a single Analyst's reasoning or the full debate.

## Evaluation and results

The [experiment suite](evaluation/ablation.py) supports classical gradient boosting, an Analyst with measured stylometry, naïve multi-agent debate, feature-grounded debate, and specialized text-only debate. Additional runners test a [minimally prompted single LLM](experiments/run_naive_llm.py) and [same-model text-only debate](experiments/run_naive_debate.py). [Dataset loaders](data/preprocessor.py) support Reuters-50-50, private student essays, PAN 2023/2024, and Blog Authorship. The Reuters runner merges the original corpus splits, constructs balanced pairs, and takes a seeded subset for LLM runs. The [student essay runner](experiments/run_student_experiment.py) uses topics inferred from filenames and can adapt the prompts to student writing. [Topic-stratified evaluation](evaluation/topic_stratified.py) reports same-topic, different-topic, and unknown-topic results.

The [PAN-style overall score](evaluation/metrics.py) averages ROC-AUC, c@1, F0.5u, F1, and one minus Brier loss. The scorer maps a same-author verdict to the model’s self-reported confidence and a different-author verdict to one minus that confidence. Unknown verdicts are scored at 0.5, the abstention threshold. The experiment code also reports per-class accuracy and abstention rates.

| Reuters-50-50 system | Overall | ROC-AUC | Accuracy |
|---|---:|---:|---:|
| Original V1 gradient boosting, full feature set | 0.707 | — | — |
| Gradient boosting with V2 handcrafted features, later baseline | 0.619 | 0.608 | 57.6% |
| V2 text-only Analyst, seed 123 | **0.782** | **0.812** | **76.0%** |
| V2 full text-only debate, seed 123 | 0.723 | 0.747 | 69.0% |
| V2 text-only Analyst, three-seed mean | 0.743 | 0.757 | — |
| V2 full text-only debate, three-seed mean | 0.670 | 0.683 | — |

**The text-only Analyst led the full debate in all three reported runs.** On 288 valid pair records across seeds 42, 123, and 456, the Judge corrected 41 initial Analyst errors and overturned 66 correct decisions, a net loss of 25 correct classifications. The [three-run breakdown](experiments/results/full_comparison.txt) and [figures](experiments/results/figures/) show the verdict flips, confusion matrices, confidence distributions, and Skeptic stance breakdowns.

The seed-123 comparison uses the same 100 pairs for the Analyst and full debate. The three runs contain 88, 100, and 100 valid records after errors are excluded. The two classical scores come from different feature pipelines, and classical cross-validation splits by pair, so documents or authors can recur across folds. The headline V2 scores come from raw-text close reading. The checked-in result summaries cover Reuters-50-50.

## Repository layout

```
├── agents/            LLM agents (Analyst, Skeptic, Judge) + prompts/
├── debate/            Debate orchestrator
├── features/          V2 handcrafted features + evidence-packet formatting
├── retrieval/         FAISS index builder and retriever
├── evaluation/        PAN metrics, ablation configs, topic-stratified eval
├── interpretability/  SHAP analysis and reasoning-trace parser
├── experiments/       Experiment runners, result inspection, figure generation
├── web/               Flask demo app ("AI INK")
├── data/              Dataset loaders (raw data is NOT included; see below)
├── tests/             Analyst and debate smoke-check scripts
├── config.py          All settings, read from .env
│
├── main.py            V1 entry point
├── classifier.py, features.py, preprocessing.py,
│   data_processing.py, postprocessing.py,
│   pipeline_model_setup.py, utills.py      V1 pipeline modules
└── AV_V2_Project_Spec.md                    Full V2 design spec
```

---

## Getting started

### 1. Install

Requires Python 3.11.

```bash
git clone https://github.com/jjang-07/academic-authorship-verification.git
cd academic-authorship-verification
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Open `.env` and add your `OPENAI_API_KEY` and `ANTHROPIC_API_KEY`. You can also change which model each agent uses. **Never commit `.env`.**

### 3. Get the data

The datasets are not in this repo. Download them and place them under `data/raw/`:

- **Reuters-50-50 (C50)**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/217/reuter+50+50) → `data/raw/reuter+50+50/`
- **CEFR word list**: already included at `data/raw/ENGLISH_CEFR_WORDS.csv`

The student-essay corpus used in some experiments is private and is not distributed.

### 4. Run

```bash
# V1 classical pipeline (set the preprocessed JSONL and CEFR paths in main.py first)
python main.py

# V2 main experiment (all configs). Try --dry-run first to avoid API costs.
python experiments/run_experiment.py --dry-run --max-pairs 3
python experiments/run_experiment.py --configs FULL_V2_TEXTONLY --max-pairs 100 --seed 123

# Inspect a run's per-pair debate transcripts
python experiments/inspect_results.py experiments/results/<details>.jsonl --wrong

# Regenerate figures
python experiments/generate_visualizations.py

# Web demo → http://localhost:5050
python web/app.py

# Analyst and debate smoke checks
python tests/test_analyst.py --dry-run
python tests/test_debate.py --dry-run
```

> ⚠️ A full 100-pair LLM run takes about 5 hours (there is a delay between API calls) and costs real API credits.

---

## Tech stack

Python · scikit-learn · spaCy · NLTK · PyTorch · Hugging Face Transformers (GPT-2) · textstat · FAISS · SHAP · OpenAI API · Anthropic API · Flask · pandas / NumPy · matplotlib / seaborn

## Extensions beyond education

Authorship verification applies wherever the authorship of a questioned text can be compared with independently authenticated writing. In law and criminal justice, forensic linguists could use this kind of comparison to examine disputed correspondence or anonymous messages. Journalists and archivists could use it to investigate the provenance of unsigned material, and online trust teams could study suspected impersonation.

Extending this research would mean testing on domain-specific datasets with independently verified authorship and measuring how well stylistic signals hold up across short messages, topic and genre shifts, editing, collaboration, and deliberate style changes. In legal and investigative settings, a model’s output would be one source of evidence for expert review alongside other evidence. Evaluating false matches, uncertainty, and when to abstain would be central to that work.
