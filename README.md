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

#### Architecture and evidence

- **Feature-grounded path.** The [extractor](features/handcrafted.py) uses spaCy to measure sentence and clause structure, POS transitions, adverb placement, passive voice, and dependency depth. It also measures CEFR vocabulary levels, lexical diversity, discourse connectives, hedging, pronoun use, contractions, and punctuation. The [evidence packet](features/evidence_packet.py) presents values for both texts and ranks differences using feature-specific thresholds. The Analyst sees this packet alongside excerpts from both texts.
- **Retrieval and in-context examples.** The optional [FAISS index](retrieval/indexer.py) stores L2-normalized stylometric vectors and keeps the feature order and sample metadata alongside the index. When a retriever is supplied, the feature-grounded runner can add three nearby writing excerpts to the Analyst’s context. The [in-context Analyst variant](agents/analyst_agent_icl.py) uses four worked examples to demonstrate how to interpret similarities and differences.
- **Text-only path.** The agents receive up to 2,500 characters per text. The [Analyst prompt](agents/prompts/analyst_prompt_textonly.txt) asks for concrete examples of shared and divergent writing habits, then asks whether apparent differences would persist if the texts covered the same topic. The reported Reuters configuration uses GPT-5.4 for the Analyst and Judge through the OpenAI Responses API, and Claude Opus 4.6 for the Skeptic through the Anthropic API.
- **Debate protocol.** The Analyst first returns an authorship verdict, confidence, and cited evidence. The Skeptic returns a stance, challenges, overlooked evidence, and revised reasoning. An optional second round lets the Analyst rebut before the Judge reviews the texts and transcript. The Judge returns the final verdict, confidence, decisive factors, agent agreement, and an educator-facing explanation. Both [orchestrators](debate/) return the same result structure, which lets the evaluation code compare initial and final decisions for each pair.

#### Experimental design

The [ablation suite](evaluation/ablation.py) provides configurations for comparing different evidence inputs and decision procedures.

| Configuration | What it evaluates |
|---|---|
| Classical gradient boosting | Five-fold stratified out-of-fold predictions using absolute differences between shared numeric stylometric features |
| Minimally prompted single LLM | A direct authorship judgment from the text excerpts using a [short prompt](experiments/run_naive_llm.py) |
| Naïve debate | Debate over text excerpts with an empty evidence packet, plus a separate [same-model text-only baseline](experiments/run_naive_debate.py) |
| Feature-grounded Analyst | A single judgment using the excerpts and a structured stylometric evidence packet |
| Feature-grounded debate | Three-agent review using the excerpts and evidence packet, with retrieval available when configured |
| Specialized text-only debate | Close reading with role-specific prompts, logging both the initial Analyst judgment and the final Judge decision on each pair |

The [Reuters loader](data/preprocessor.py) combines the original corpus splits by author, generates same-author pairs from within-author combinations, and samples one different-author pair per author combination. It downsamples the majority class before the runner shuffles and selects a seeded evaluation subset. The [student essay runner](experiments/run_student_experiment.py) infers topics from filenames and adapts the text-only prompts to student writing. Loaders also support PAN 2023/2024 and Blog Authorship. [Topic-stratified evaluation](evaluation/topic_stratified.py) reports same-topic, different-topic, and unknown-topic results when topic metadata is available.

#### Research engineering and interpretability

- **API integration and failure handling.** The [shared agent layer](agents/base_agent.py) routes calls to OpenAI or Anthropic, parses model responses, preserves raw output and parse status for debugging, and retries transient API errors with backoff. Experiment runners support mock dry runs, configurable pair limits, and delays between live pairs.
- **Trace logging and error analysis.** The text-only runner writes per-pair JSONL with ground truth, verdicts, confidence, raw responses, challenges, optional rebuttals, timing, and errors. The [inspection CLI](experiments/inspect_results.py) can filter incorrect decisions. The [visualization scripts](experiments/generate_visualizations.py) produce confusion matrices, confidence histograms, Skeptic stance summaries, and verdict-flip plots.
- **Explanations and demo.** [SHAP TreeExplainer](interpretability/shap_analysis.py) attributes gradient-boosting predictions to individual pair features. The [trace formatter](interpretability/trace_parser.py) turns agent verdicts and cited evidence into educator-facing reports. The [AI INK Flask demo](web/) lets users submit two texts and inspect a single Analyst judgment or the full debate.

## Evaluation and results

The [PAN-style overall score](evaluation/metrics.py) averages ROC-AUC, c@1, F0.5u, F1, and one minus Brier loss. The scorer maps a same-author verdict to the model’s self-reported confidence and a different-author verdict to one minus that confidence. Unknown verdicts are scored at 0.5, the abstention threshold. The experiment code also reports per-class accuracy and abstention rates.

| Reuters-50-50 system | Overall | ROC-AUC |
|---|---:|---:|
| Original V1 gradient boosting, full feature set | 0.707 | — |
| Gradient boosting with V2 handcrafted features, later baseline | 0.619 | 0.608 |
| V2 text-only Analyst, seed 123 | **0.782** | **0.812** |
| V2 full text-only debate, seed 123 | 0.723 | 0.747 |
| V2 text-only Analyst, three-seed mean | 0.743 | 0.757 |
| V2 full text-only debate, three-seed mean | 0.670 | 0.683 |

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
python -m pip install --upgrade "pip>=26.2"
python -m pip install -r requirements.txt
python -m nltk.downloader averaged_perceptron_tagger_eng cmudict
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
