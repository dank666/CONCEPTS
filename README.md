# Comparing Concept Lattices of Language Models and Humans under Rater Disagreement

Online appendix and code for the paper

> Tejing Wang and Fei Hao. *Comparing Concept Lattices of Language Models and Humans under Rater Disagreement.* Submitted to CONCEPTS 2027.

School of Artificial Intelligence and Computer Science, Shaanxi Normal University, Xi'an, China. Corresponding author: Fei Hao (fhao@snnu.edu.cn).

## Online Appendix

[online_appendix.pdf](online_appendix.pdf) contains the proofs, the record of the preregistrations and further results. The paper cites its sections as Online Appendix A to P:

| | Section |
| --- | --- |
| A | Registration and Status of the Analyses |
| B | Data |
| C | Embeddings and Layers |
| D | Probes |
| E | Proposition 1 and the Noise Reference |
| F | Exact Match: Robustness |
| G | Approximate Measures: Details |
| H | Post Hoc: Probes against Noise at Their Own Error Rates |
| I | Contested Cells |
| J | Cell F1 against an Independent Group, and Static Vectors |
| K | Registered Criteria That Failed, and Other Negative Results |
| L | Proofs |
| M | Structural Agreement: Details |
| N | The Boundary of Best Match: Registration and Checks |
| O | Original Dutch Names |
| P | Model Lattices and Their Readout |

## Reproducing the Numbers and Figures

`data/results/` holds the result files of all analyses the paper reports. Two scripts turn them into the paper's numbers and figures without refitting anything:

    pip install -r requirements.txt
    python code/tables.py     # paper/paper_tables.tex: the tables and the numbers in the text, as LaTeX macros
    python code/figures.py    # paper/figures/: Figures 2-4 and the figure of Appendix P (needs LaTeX; Figure 1 is a schematic)

Both outputs are included and are those of the submitted paper. The code was run with Python 3.14.

## Running the Analyses

The analyses start from the Leuven norms (see Data). Each script describes its commands in its first lines; in the order they depend on each other:

| Script | What it does | Appendix |
| --- | --- | --- |
| `leuven.py` | the norms as long tables in `data/processed/` | B |
| `embeddings.py`, `tweety_tokenizer.py` | hidden states of the exemplar names for every layer, in `data/embeddings/` | C |
| `pipeline.py`, `threshold.py` | probes on the full domains and the exact match of their lattices; sensitivity to the threshold | D, F |
| `raters.py`, `rater_checks.py` | rater groups R1 and R2, independent noise at the raters' error rates, probes trained on R1 against R2 | E, J |
| `exact.py`, `bound.py` | Proposition 1 and the critical error rate; the lower bound on best match | E, L |
| `categories.py`, `categories_check.py` | small contexts and category matrices, attributes selected on R1 alone | F, J |
| `measures.py` | best match (BM, `M1` in the result files) and the other measures, their registered criteria, structural agreement | G, H, K, M |
| `conditional_null.py`, `boundary.py` | the zero point of structural agreement; where best match separates raters from noise | M, N |
| `contested.py`, `contested_controls.py` | graded agreement on the cells the raters disagree about | I |
| `dutch.py` | original Dutch names against their English translations | O |
| `extra_objects.py`, `gpu/`, `model_lattice.py`, `model_lattice_posthoc.py`, `api_pilot.py`, `round2.py` | the models' own answers, their lattices and how much of them a probe reads out; the post hoc learning curve, paired comparison, structural agreement and examples; `round2.py` and `run_gpu.py --set round2` generate the answers for two further preregistered checks (attributes selected by one group of raters, 0-10 ratings) | P |

`fca.py` enumerates concepts on bit masks; `probes.py` and `answers.py` hold the probes and the questions shared by several scripts; `guard.py` makes non-finite values and unconverged fits fail or be counted instead of passing silently.

Hidden states were extracted from these Hugging Face revisions (the models of the GPU runs are pinned in `code/gpu/manifest.json`); the static vectors are spaCy's `en_core_web_lg` 3.8.0.

| Model | Revision |
| --- | --- |
| Qwen/Qwen2.5-0.5B | 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Qwen/Qwen2.5-1.5B | 8faed761d45a263340a0528343f099c05c9a4323 |
| Qwen/Qwen2.5-3B | 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b |
| Qwen/Qwen2.5-7B | d149729398750b98c0af14eb82c78cfe92750796 |
| mistralai/Mistral-7B-v0.1 | 27d67f1b5f57dc0953326b2601d68371d40ea8da |
| google/gemma-7b | ff6768d9368919a1f025a54f9f5aa0ee591730bb |
| allenai/OLMo-2-1124-7B | 7df9a82518afdecae4e8c026b27adccc8c1f0032 |
| utter-project/EuroLLM-1.7B | c730cd9b616799ace3c65e927d63191446f59374 |
| BSC-LT/salamandra-2b | f3a6092c93948fea08ab618388d7b78c40ad63df |
| Tweeties/tweety-7b-dutch-v24a | b0c7b312ab37d2bc7370b3a538f07a1b4ffc71c1 |

Not included: the norms and the files derived from them (processed tables, embeddings, probe probabilities), and the raw model answers (11 GB), which `code/gpu/` regenerates.

## Data

The analyses use the exemplar-by-feature applicability judgements of the Leuven norms, which are not redistributed here:

S. De Deyne, S. Verheyen, E. Ameel, W. Vanpaemel, M. J. Dry, W. Voorspoels and G. Storms. Exemplar by Feature Applicability Matrices and Other Dutch Normative Data for Semantic Concepts. *Behavior Research Methods* 40(4):1030–1048, 2008. https://doi.org/10.3758/BRM.40.4.1030

## License

The code is released under the MIT License.
