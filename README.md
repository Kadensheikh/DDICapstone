# Predicting Drug–Drug Interactions with Graph Neural Networks

**AI 485 Capstone**
**Kaden Sheikh & Alex Gatien**

> 

| **Dataset** | *Drug-Drug Interaction Dataset Derived from FDA 2026 DailyMed Drug Labels*, **version 2** ([Zenodo record 21597970](https://zenodo.org/records/21597970)) |


## Contents

1. [Project summary](#1-project-summary)
2. [What changed in Version 3](#2-what-changed-in-version-3)
3. [Objectives](#3-objectives)
4. [Data](#4-data)
5. [Data preparation pipeline](#5-data-preparation-pipeline)
6. [Modeling](#6-modeling)
7. [Evaluation](#7-evaluation)
8. [System design](#8-system-design)
9. [Repository structure](#9-repository-structure)
10. [Getting started](#10-getting-started)
11. [Team and ownership](#11-team-and-ownership)
12. [Timeline and checkpoints](#12-timeline-and-checkpoints)
13. [Risks and mitigations](#13-risks-and-mitigations)
14. [Ethical considerations](#14-ethical-considerations)
15. [Future work](#15-future-work)
16. [Deliverables](#16-deliverables)
17. [References](#17-references)
18. [Document history](#18-document-history)

---

## 1. Project summary

We are building a drug–drug interaction (DDI) checker powered by a graph neural network (GNN). Each active ingredient is a **node**. Each interaction documented in FDA drug labeling is an **edge**. Every node carries chemical-structure and drug-class features. The model learns to estimate the probability that any two drugs interact.

The web application lets users:

- **Look up** interactions documented in FDA labeling for drugs already in the database.
- **Define a new drug** by choosing its active ingredients, then get a ranked list of predicted interactions with every drug in the database.

We evaluate the models in two settings:

- a **random split** of known interactions (transductive)
- a stricter **cold-start split** that holds out entire drugs to simulate a new drug arriving

---

## 2. What changed in Version 3

Version 3 keeps the goal, core objectives and methods of Version 2. The changes below come from reviewing the actual dataset files before starting work.

| Area | Version 2 | Version 3 | Reason |
|---|---|---|---|
| **Dataset version** | Zenodo v1 (April 2026): `ddi_2026.csv`, 2,038 drugs, 90,000+ pairs | Zenodo **v2** (July 2026): an ingredient-level evidence table with 399,021 rows and 1,967 PubChem-resolved entities | v2 is the current release. It splits combination products into active ingredients, adds non-drug and ATC quality control, and keeps the source sentence for every row, which we need to check label quality. |
| **What a node is** | One PubChem ID (CID) per drug | One **merged drug** per real active ingredient. Salt forms, mirror-image (stereoisomer) forms and brand-name entries map to a single parent drug. | PubChem gives each form its own CID; warfarin, for example, appears under 4 CIDs. 523 of the 1,499 ATC codes in the data are attached to more than one CID. Unmerged duplicates would split each drug's interactions across several nodes and leak answers between training and test sets. |
| **What an edge is** | A documented interaction pair | A **unique, unordered pair of merged drugs**, built by collapsing evidence rows. Self-pairs are removed. | The same interaction is repeated across many manufacturers' labels, so the rows count mentions, not interactions. |
| **Label noise** | Inspect a sample | Remove "no effect" sentences before collapsing, then **hand-check ~100 random pairs** and report the estimated accuracy | The extraction records any sentence that names two drugs and an effect word, including sentences that say there is no meaningful interaction. |
| **Stretch S1 (interaction type)** | Group interaction terms into categories | **Effect groups only** (drug levels, bleeding, blood pressure, …), ignoring direction words. Treated as likely future work. | Direction labels come from keyword rules and are sometimes reversed. |
| **Dataset pipeline** | Not addressed | Use the finished v2 files. **Do not rebuild.** | Rebuilding needs all five DailyMed archives, a licensed DrugBank synonym file and hours of API lookups. A newer DailyMed release would not reproduce v2 anyway. |
| **Data in GitHub** | Processed data artifacts in the repository | Raw data **excluded** from Git, with download instructions provided. Only small processed files are committed. | GitHub blocks files over 100 MB, and the main data file is about 300 MB. |
| **Timeline** | 11 weeks | **10 weeks** to December 12, plus a presentation week. Self-set checkpoints, an agreed cut list, and the report written as we go. | Matches the actual deadline. The course has no required checkpoints. |
| **Team roles** | Not specified | Proposed: Kaden leads ML, Alex leads web/software | Matches each member's strengths. To be confirmed (see Section 11). |

---

## 3. Objectives

### Core objectives

| ID | Objective | Description |
|---|---|---|
| O1 | Interaction lookup | Users can search the database and view every interaction documented in FDA labeling for one or more selected drugs. |
| O2 | Link prediction | Train a GNN to estimate the probability that any pair of drugs interacts, surfacing likely interactions not documented in the dataset. |
| O3 | New-drug prediction | Users can define a new drug by selecting its active ingredients and receive ranked predicted interactions with every drug in the database, including interactions among the new drug's own ingredients. |
| O4 | Rigorous evaluation | Compare GNN architectures with baselines on transductive and cold-start splits using standard link-prediction metrics. |
| O5 | Web application | Deliver O1–O3 through an HTML/CSS/JavaScript frontend backed by a FastAPI service. |

### Stretch objectives (only after version 1.0)

- **S1: Interaction effect group** (simplified in V3). Predict the effect group of an interacting pair, such as drug levels, bleeding, blood pressure, heart rhythm or sedation, ignoring direction words. Effect-group accuracy is checked during the manual quality check (Section 5, step 5). Likely future work.
- **S2: Brand-new ingredients.** Accept an ingredient not in the database by retrieving its structure from PubChem, and predict its interactions from chemical structure alone.
- **S3: External benchmark.** Run our pipeline on the Stanford BioSNAP ChCh-Miner network (1,514 drugs, 48,514 interactions) to compare with published results.
- **S4: Patient context.** Incorporate basic patient attributes, such as age group, allergies and major conditions, into the interaction report.
- **S5: Explanations.** Show which known interactions most influenced a prediction, using GNNExplainer.

---

## 4. Data

### 4.1 Primary dataset

Marwan Abu Taha, A. (2026). *Drug-Drug Interaction Dataset Derived from FDA 2026 DailyMed Drug Labels* (Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21597970. License: CC BY 4.0.

The dataset was built from DailyMed human prescription drug labels (Structured Product Labeling) by a deterministic pipeline that uses no generative AI. Its steps are:

1. parse the labels
2. extract each product's active ingredients
3. find interaction sentences
4. map drug names to PubChem CIDs
5. filter out non-drug entities
6. add ATC drug-class codes from ChEMBL

**Published counts (v2):**

| Metric | Value |
|---|---|
| Quality-controlled DDI rows | 399,021 |
| Unique drug-name entries | 4,057 |
| Drug-name entries with a PubChem CID | 3,457 |
| Unique PubChem CIDs | 1,967 |
| Drug-name entries with ATC codes | 2,814 |
| Standardized interaction labels | 92 |

> **Rows are not interactions.** One row is one piece of evidence: a sentence from one drug label that names one ingredient pair, with one interaction label. The same interaction appears many times, once for each manufacturer's label that repeats it. We will measure the true number of drugs (after merging) and unique pairs during data exploration, and report those numbers in place of the counts above.

### 4.2 Files we use

All files come from `DDI_2026_final_data_files.zip` in the Zenodo record.

| File | Contents | Our use |
|---|---|---|
| `ddi_pubchem_resolved_qc_with_atc.csv` (~300 MB) | Evidence rows: both drugs' CIDs, interaction label, source sentence, label provenance, ATC codes | **Primary input** |
| `drug_atc_lookup.csv` | CID → ATC codes (levels 1–3) and ChEMBL ID | ATC node features; second check when merging drugs |
| `final_unique_drug_inventory_with_cid_atc.csv` | Every drug-name entry with its CID and ATC codes | Search names for the app; reviewing merges |
| `drug_name_mapping_table.csv` | Drug name → normalized name → CID, with mapping status | Reviewing merges |
| `ddi_pubchem_resolved_qc.csv` | Same as the primary file, without ATC columns | Not used |
| `ddi_dropped_unresolved_qc.csv`, `ddi_removed_non_drug_entities.csv`, `drug_name_mapping_unresolved.csv` | Rows and names the dataset pipeline removed | Reference for the limitations section |
| `final_dataset_counts.csv` | The published counts above | Reference |

### 4.3 Supplementary sources

| Source | How we use it |
|---|---|
| PubChem PUG REST API | Parent-compound lookup for merging drug forms; SMILES structure for each merged drug |
| RDKit | Convert SMILES to Morgan fingerprints |
| Stanford BioSNAP ChCh-Miner | Optional external benchmark (S3) |
| DrugBank and published literature | Spot-check the model's highest-scoring undocumented predictions |

### 4.4 Known data limitations

- **"No effect" sentences.** The extraction can't recognize negation. For example, the data contains a sentence saying a drug combination "resulted in no clinically meaningful increases…", which was recorded as `increase_drug_exposure`. *Mitigation:* the "no effect" filter (step 3) and the manual quality check (step 5).
- **Unreliable direction labels.** For example, "Cimetidine reduced the clearance… of meperidine" is labeled `decrease_drug_exposure`, but reduced clearance actually *raises* drug levels. *This affects stretch goal S1 only.*
- **Missing negatives.** A missing pair means only that no interaction was extracted, not that the drugs are safe together. Following standard practice, we treat unobserved pairs as negatives during training and present high-scoring undocumented pairs as hypotheses.
- **Duplicate drug forms.** These are handled by merging (step 2).
- **Coverage.** The data covers U.S. prescription labeling only. Some ingredients, such as biologics, have no small-molecule structure; these get a missing-structure flag.

---

## 5. Data preparation pipeline

These are our own processing steps, applied on top of the finished v2 files. **The order matters.** Drug forms must be merged *before* rows are collapsed into pairs. Otherwise "warfarin + aspirin" and "warfarin sodium + aspirin" would be counted as two separate pairs.

| Step | What it does | Output |
|---|---|---|
| **1. Load and explore** | Load the evidence rows. Profile the columns, label counts and rows per pair. Write a data dictionary. | Exploration notebook, data dictionary |
| **2. Merge drug forms** | Map every CID to one canonical drug using PubChem's parent-compound lookup. Run a second pass on ATC codes and names to catch mirror-image forms and brand names. Review uncertain merges by hand. | Drug identity table (CID → canonical drug ID and display name) |
| **3. Remove "no effect" evidence** | Drop rows whose sentence contains negation phrases such as "no clinically significant", "did not affect" or "no effect". Save the removed rows for review. | Filtered evidence, removed-rows log |
| **4. Collapse to edges** | Replace CIDs with canonical drug IDs. Keep one row per unordered pair and drop self-pairs. A pair survives if at least one real evidence sentence remains. Keep the evidence count and an example sentence for each pair. | Pair (edge) table |
| **5. Manual quality check** | Both members label about 100 randomly sampled pairs as correct or incorrect from their source sentences, and note the effect group for S1. | Estimated edge accuracy for the report |
| **6. Node features** | Fetch SMILES for each merged drug and compute a 2,048-bit Morgan fingerprint (radius 2) with RDKit. Add a multi-hot encoding of ATC levels 1–3 and a missing-structure flag. | Node feature table |
| **7. Build the graph** | Assemble the nodes, features and edges into a PyTorch Geometric graph. | Graph file |

---

## 6. Modeling

*Unchanged from Version 2.*

We frame interaction prediction as **link prediction** with an encoder–decoder design.

### 6.1 Baselines

| Baseline | Description | Why we include it |
|---|---|---|
| Topological heuristics | Common Neighbors and Adamic–Adar scores from the training graph | Shows how much graph structure alone can predict, with no learning |
| node2vec + logistic regression | Random-walk node embeddings combined into pair features and classified with logistic regression | Standard shallow-embedding baseline |
| Feature-only MLP | Multilayer perceptron on pairs of node features, with no graph information | Tests whether message passing adds value beyond chemistry and drug class |

### 6.2 Graph neural networks

- **Encoder:** a 2- or 3-layer GNN that produces an embedding for every drug. We compare GCN, GraphSAGE and GAT. **GraphSAGE is the primary candidate** because it is inductive: it can embed drugs it never saw during training.
- **Decoder:** scores a pair of embeddings symmetrically, using either a dot product or a small MLP on their element-wise product. A sigmoid turns the score into a probability.
- **Training:**
  - binary cross-entropy loss, with fresh random negative pairs each epoch
  - Adam optimizer, with early stopping on validation AUPRC
  - message passing uses training edges only, so no evaluation edge can leak in
  - a small grid search over hidden size, depth, dropout and learning rate

### 6.3 Predicting interactions for a new drug

A user-defined drug *D* is a set of active ingredients {i₁, …, iₖ}. For every drug *j* in the database, the pair (*D*, *j*) gets the **highest** score across *D*'s ingredients: s(iₘ, *j*) is 1 if the interaction is documented, and the model's predicted probability otherwise. Taking the maximum reflects that a combination product interacts with a drug if *any* of its ingredients does.

Each result is labeled **Documented** or **Predicted**, attributed to the ingredient responsible, and ranked by score. The system also scores every pair of ingredients within *D* to flag interactions inside the product itself.

For stretch goal S2, a brand-new ingredient becomes a new node with features from its PubChem structure. It is connected to its most structurally similar existing drugs (by Tanimoto similarity) and embedded by the trained GraphSAGE encoder.

---

## 7. Evaluation

### 7.1 Data splits

| Split | How it is built | What it measures |
|---|---|---|
| **Transductive** | Unique pairs split 80/10/10 into train, validation and test. A pair and its reverse always land in the same split. One sampled negative per positive in validation and test. | How well the model fills in missing interactions among known drugs |
| **Cold-start** | About 10% of drugs held out for validation and 10% for test, with all of their interactions removed from the training graph. Evaluated on pairs between held-out drugs and training drugs. | How well the model predicts for drugs it has never seen, mirroring the new-drug use case |

> **V3 note:** Drug forms are merged first (step 2), so holding out a drug in the cold-start split also holds out all of its salt and brand forms. The "new" drug is truly unseen.

### 7.2 Metrics

- **Primary:** AUROC and AUPRC.
- **Ranking:** Precision@10, the fraction of each test drug's ten highest-scoring partners that are true interactions.
- **Classification:** F1 at a threshold chosen on the validation set.
- **Seeds:** all results are reported as mean ± standard deviation over five random seeds (three if the cut list is applied; see Section 12).
- **Data quality (new in V3):** the estimated edge accuracy from the manual check, so readers know how noisy the "documented" interactions are.

### 7.3 Comparisons, ablations and qualitative checks

- **Comparisons:** every baseline and GNN is evaluated on both splits. node2vec and the topological heuristics cannot score drugs with no training edges, and we note this where it applies.
- **Ablations:** we remove fingerprint features, ATC features or graph edges to measure what each contributes.
- **Qualitative check:** we take the highest-scoring predicted interactions that are absent from the dataset, check them against DrugBank and the published literature, and report how many are supported.

### 7.4 Success criteria

- The full pipeline, from the published v2 data files to a trained model, can be reproduced from the repository using documented commands.
- On the transductive split, our best GNN beats the feature-only MLP and node2vec baselines on test AUPRC.
- On the cold-start split, our best model performs clearly above random, and we report its gap relative to the transductive setting.
- The web application meets all core functional requirements and returns results in under two seconds on a standard laptop.

We will report results as they are, including any cases where a simpler baseline does as well as the GNN.

---

## 8. System design

### 8.1 Architecture

| Layer | Technology | Responsibilities |
|---|---|---|
| Data pipeline | Python, pandas, RDKit, PubChem REST API | Merge drug forms, filter evidence, build unique pairs, compute features, build the graph |
| Modeling | PyTorch, PyTorch Geometric, scikit-learn | Train and evaluate baselines and GNNs; export the final model and precomputed scores for all existing drug pairs |
| Backend API | FastAPI | Serve drug search, interaction lookup, multi-drug checks and new-drug predictions as JSON |
| Frontend | HTML, CSS, JavaScript | Interaction Checker view, New Drug view, About & Disclaimer page |

After merging, the database will hold fewer than 2,000 drugs. That's small enough to precompute a score for every pair and keep them all in memory, so lookups are fast. New drugs built from existing ingredients reuse these precomputed scores; only brand-new ingredients (S2) need the model at request time.

### 8.2 Interfaces between the ML and web parts

The two halves of the project meet at a few well-defined hand-off points. We will agree on the exact contents in week 1, so each side can work without waiting on the other. Until real outputs exist, the web side uses placeholder data in the same format.

| Interface | Produced by | Used by | Contents (to be agreed) |
|---|---|---|---|
| Drug table | ML | Backend | Canonical drug ID, display name, other names for search, ATC codes |
| Documented-pair table | ML | Backend | Drug A, drug B, evidence count, example source sentence |
| Prediction scores | ML | Backend | Score for every drug pair, model version |
| New-drug scoring | ML | Backend | Input: list of ingredient IDs. Output: ranked results with score, Documented/Predicted status and the responsible ingredient. |
| API endpoints | Backend | Frontend | Search, pair lookup, multi-drug check, new-drug prediction (JSON) |

### 8.3 Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR1 | Users can search for and select drugs from the database using an autocomplete search box. | Core |
| FR2 | Users can select two or more drugs and view the interaction status of every pair. | Core |
| FR3 | Each result shows whether it is documented in FDA labeling or predicted by the model, along with the model's confidence. | Core |
| FR4 | Users can view all documented interactions and the top predicted interactions for a single drug. | Core |
| FR5 | Users can create a new drug by naming it and selecting its active ingredients from the list of existing ingredients. | Core |
| FR6 | The system returns a ranked list of predicted interactions between the new drug and every drug in the database, showing which ingredient is responsible for each. | Core |
| FR7 | The system flags documented or predicted interactions among the new drug's own ingredients. | Core |
| FR8 | Every page displays a disclaimer that the tool is for educational use and is not medical advice. | Core |
| FR9 | Users can add an ingredient that is not in the database by name or PubChem CID. | Stretch |

### 8.4 Non-functional requirements

- **Performance:** responses in under two seconds on a standard laptop without a GPU.
- **Reproducibility:** fixed random seeds, pinned dependencies, and scripts that rebuild every artifact from the published v2 data files.
- **Usability:** a first-time user can complete both workflows without instructions.
- **Privacy:** the application collects and stores no personal health information.

---

## 9. Repository structure

This is the planned layout of the GitHub repository. Folders marked *(not committed)* are listed in `.gitignore`.

```text
ddi-gnn/
├── README.md               # this document
├── requirements.txt        # pinned dependencies (Python 3.11)
├── .gitignore              # excludes data/raw/, data/interim/, large files
├── data/
│   ├── raw/                # v2 files downloaded from Zenodo (not committed)
│   ├── interim/            # drug identity table, filtered evidence (not committed)
│   └── processed/          # pair table, node features, graph (small, committed)
├── notebooks/              # data exploration, manual quality check
├── src/
│   ├── data/               # steps 2–7: merge, filter, collapse, features, graph
│   ├── models/             # baselines and GNNs
│   ├── evaluation/         # splits, metrics, leakage tests
│   └── predict/            # new-drug scoring, model and score export
├── api/                    # FastAPI backend
├── web/                    # HTML/CSS/JavaScript frontend
├── tests/                  # data, leakage and API tests
├── docs/                   # data dictionary, quality-check results, report drafts
└── reference/              # one copy of the dataset author's pipeline code (read-only)
```

**Local cleanup (AICap folder):**

- Keep the v2 data files and one copy of the dataset author's pipeline code.
- Remove the duplicate code copies and the raw 3.2 GB DailyMed archive with its unzipped folder.
- Move `gnn_test.py` out of the data folder.

---

## 10. Getting started

> Commands will be added to this section as each stage is built.

1. **Clone** the repository.
2. **Create a virtual environment** (Python 3.11) and install the pinned `requirements.txt`.
3. **Download the data:** get `DDI_2026_final_data_files.zip` from [Zenodo record 21597970](https://zenodo.org/records/21597970) and unzip it into `data/raw/`.
4. **Run the environment check** (written in week 1). It confirms that PyTorch, PyTorch Geometric and RDKit import correctly and that a tiny test runs. Both members run it.
5. **Run the data pipeline** (steps 1–7), then training, evaluation and the app. Commands to come.

**Hardware:** CPU only. The graph is small enough to train on a standard laptop.

**Windows note:** PyTorch Geometric's node2vec depends on an extra compiled package that has historically been the hardest part to install on Windows. If it fails, use Google Colab or WSL (Linux on Windows) for that component.

---

## 11. Team and ownership

> **Status: proposed.** To be confirmed at the October 5 team meeting.

| Area | Lead | Support |
|---|---|---|
| Data preparation (steps 1–7) | Kaden | Alex (suggested): environment check, data download instructions, data tests |
| Modeling and evaluation | Kaden | — |
| Model export and new-drug scoring | Kaden | Alex: integration with the API |
| Backend API | Alex | — |
| Frontend | Alex | — |
| Manual quality check (step 5) | Both | — |
| Report and presentation | Both, each writing the sections for their own work | — |

**Working agreements:**

- Agree on the interfaces in Section 8.2 during week 1.
- Every change to the main branch is reviewed by the other member, so both of us can explain the whole project.
- Hold a weekly check-in to compare progress against the checkpoints in Section 12.
- The ML track is the heavier of the two. Supporting tasks can move between members to balance the load.

---

## 12. Timeline and checkpoints

There are 10 weeks from October 5 to submission on Saturday, December 12, and the presentation is the following week. The two tracks run in parallel. The web track uses placeholder data until real model outputs are ready.

| Week | Dates | ML track (Kaden) | Web track (Alex) | Report |
|---|---|---|---|---|
| 1 | Oct 5–11 | Environment check; tidy AICap; data exploration (step 1) | Repository and `.gitignore`; environment check; data download instructions; agree on interfaces | — |
| 2 | Oct 12–18 | Merge drug forms (2); "no effect" filter (3); collapse to edges (4) | API skeleton with placeholder data | — |
| 3 | Oct 19–25 | Manual check (5); node features (6); build graph (7); splits and evaluation code | Manual check (5); drug search on the real drug table | Data section draft |
| | **Oct 25** | **Checkpoint 1: clean graph, splits and evaluation code ready** | | |
| 4 | Oct 26–Nov 1 | Baselines | Interaction Checker view (placeholder scores) | — |
| 5 | Nov 2–8 | GCN, GraphSAGE, GAT | Multi-drug check; pair details with source sentences | — |
| 6 | Nov 9–15 | Tuning; final runs over seeds; choose best GNN | New Drug view (placeholder scores) | Methods section draft |
| | **Nov 15** | **Checkpoint 2: best GNN chosen, with test results** | | |
| 7 | Nov 16–22 | Ablations; new-drug scoring; export model and precomputed scores | About & Disclaimer page; API tests | — |
| 8 | Nov 23–29 | Qualitative check of top predictions; case studies; buffer | Connect real scores and new-drug scoring | Results section draft |
| 9 | Nov 30–Dec 6 | Reproducibility run; integration support | End-to-end testing; performance check (< 2 s) | — |
| | **Dec 6** | **Checkpoint 3: version 1.0, app working end to end with the real model** | | |
| 10 | Dec 7–12 | Final report | Final report; finish README commands | **Submit Dec 12** |
| 11 | Dec 14–18 | Presentation and live demo (both) | | |

### Cut list

If a checkpoint slips by about a week, we cut the next item on this list, in order:

1. Drop GAT (compare GCN and GraphSAGE only).
2. Reduce five random seeds to three.
3. Drop the node2vec baseline (keep the heuristics and the MLP).
4. Run fewer ablations.
5. Keep the frontend simple.

Stretch goals begin only after Checkpoint 3.

### Effort estimate (core scope, rough)

| Area | Hours |
|---|---|
| Data (setup, exploration, merging, filtering, manual check, features, graph) | 45–65 |
| Modeling (splits, evaluation code, baselines, GNNs, tuning, new-drug prediction) | 50–70 |
| App (backend, frontend, integration, testing) | 30–45 |
| Report and presentation | 20–30 |
| **Total** | **~145–210** |

These estimates don't include time spent learning new concepts. Kaden plans 10–15 hours per week (100–150 hours in total). The plan relies on both members contributing.

---

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| "No effect" sentences and other label noise | Phrase filter before collapsing; manual check of ~100 pairs; report estimated edge accuracy; present predictions as hypotheses |
| Duplicate drug forms, or wrong merges | PubChem parent-compound lookup plus an ATC check; manual review of uncertain merges; leakage tests confirm no drug appears under two IDs |
| Missing chemical structures for some drugs | Missing-structure flag; rely on ATC features for those drugs; report feature coverage |
| Data leakage inflating results | Merge drugs first; splits that respect pair order; message passing on training edges only; automated tests that no evaluation pair appears in training |
| Weak cold-start performance | Structural-similarity edges for unseen drugs; compare against the feature-only MLP; report the gap openly |
| Data files too large for GitHub | Raw data excluded from Git; documented Zenodo download; only small processed files committed |
| Installation problems (PyTorch Geometric extensions, RDKit, Windows) | Pinned requirements; CPU-only setup; environment check in week 1; Colab or WSL fallback |
| Uneven workload between tracks | Weekly check-in; supporting tasks move between members |
| Schedule slippage | Three checkpoints and an agreed cut list; report written as we go; stretch goals only after version 1.0 |

---

## 14. Ethical considerations

Because this project concerns medication safety, the application is designed so it can't be mistaken for a clinical tool.

- **Not medical advice.** Every page states that the tool is an educational project and directs users to a pharmacist or physician.
- **Clear provenance.** Results always distinguish interactions documented in FDA labeling from interactions predicted by the model.
- **Confidence is not severity.** Model scores reflect the predicted likelihood of an interaction, not its clinical seriousness, and the interface says so.
- **Honest data quality.** We report the estimated accuracy of the documented interactions from our manual check.
- **Privacy.** The application collects and stores no personal health information.
- **Attribution.** We credit the dataset author as required by the CC BY 4.0 license.

---

## 15. Future work

These items are outside the scope of this semester.

- **Sentence-level interaction classifier.** Train a model that reads each label sentence and decides whether it describes a real interaction, replacing the phrase-based "no effect" filter.
- **Full interaction-type prediction.** Predict the effect *and its direction* (for example, "raises drug levels" vs. "lowers drug levels"), built on more reliable labels from the classifier above.
- **Any stretch objectives (S1–S5) not reached** during the semester.

---

## 16. Deliverables

- A GitHub repository with documented, reproducible code for the data pipeline, models, backend and frontend.
- Small processed data artifacts and trained model checkpoints. Raw data is downloaded from Zenodo using the documented instructions.
- A working web application with instructions for running it locally.
- A final report with experimental results, ablations, the data-quality estimate and case studies (due December 12).
- A final presentation with a live demonstration (week of December 14).

---

## 17. References

- Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. *ICLR Workshop on Representation Learning on Graphs and Manifolds.*
- Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 855–864).
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. *Advances in Neural Information Processing Systems, 30.*
- Kim, S., Chen, J., Cheng, T., et al. (2023). PubChem 2023 update. *Nucleic Acids Research, 51*(D1), D1373–D1380.
- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations.*
- Marwan Abu Taha, A. (2026). *Drug-drug interaction dataset derived from FDA 2026 DailyMed drug labels* (Version 2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21597970
- RDKit: Open-source cheminformatics. https://www.rdkit.org
- U.S. National Library of Medicine. (n.d.). DailyMed. https://dailymed.nlm.nih.gov/
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. *International Conference on Learning Representations.*
- Zitnik, M., Agrawal, M., & Leskovec, J. (2018). Modeling polypharmacy side effects with graph convolutional networks. *Bioinformatics, 34*(13), i457–i466.
- Zitnik, M., Sosič, R., Maheshwari, S., & Leskovec, J. (2018). BioSNAP Datasets: Stanford biomedical network dataset collection. http://snap.stanford.edu/biodata

---

## 18. Document history

| Version | Date | Summary |
|---|---|---|
| V1 | Early Fall 2026 | Initial outline: binary DDI and side-effect prediction on PyTDC/DrugBank/ChCh-Miner, with a patient-attribute safety checker |
| V2 | Late September 2026 | Full proposal: switched to the DailyMed 2026 dataset; GNN link prediction including new drugs; FastAPI + web app; 11-week timeline |
| V3 | October 5, 2026 | This README: dataset v2, drug merging, edge definition and "no effect" filter, simplified S1, no pipeline rebuild, data kept out of Git, 10-week two-track timeline with checkpoints and cut list, proposed roles |
