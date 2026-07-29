# UR PHaSE Learner

A MaxEnt learner that acquires underlying representations (URs) by progressively expanding the UR hypothesis space by disparity count (Tesar, 2014).

This repository contains the research implementation associated with:

> Paramore, Jonthan Charles. (2026). Learning Latent Representations with Progressive Hypothesis Space Expansion. In *Proceedings of the Society for Computation in Linguistics 2026*, 47–56. San Diego, CA. Association for Computational Linguistics.

[Read the paper in the ACL Anthology](https://aclanthology.org/2026.scil-main.5/) · [DOI: 10.18653/v1/2026.scil-main.5](https://doi.org/10.18653/v1/2026.scil-main.5)

## Overview

Permitting abstract URs in phonological learning creates a large (and potentially unbounded) hypothesis space that must be traversed efficiently to find the optimal UR for any given morpheme. The UR PHaSE learner addresses this problem by organizing possible URs according to **disparity** count, defined as the feature-value distance of a UR from the closest surface realization of a morpheme.

The learner:

1. begins with fully concrete, 0-disparity UR candidates
2. jointly estimates UR probabilities and MaxEnt constraint weights using expectation-maximization (EM);
3. tests whether the current grammar assigns every observed surface representation (SR) sufficient likelihood;
4. if likelihood is deemed insufficient for any SR, the learner identifies markedness constraints that are (i) non-maximal in weight and (ii) violated by at least one SR;
5. it then expands the UR space only along the phonological features associated with those constraints; and
6. iterates through this process until the predetermined likelihood threshold is met by all SRs.

This progressive expansion of the UR search space permits abstraction only when doing so improves the analysis of the observed data. The included demonstration models the acquisition of abstract URs for a vowel nasality patterns in Pakistani Punjabi.

## Repository contents

| File | Description |
| --- | --- |
| `pan_phonotactic_learner.py` | Vanilla phonotactic learning model that learns surface phonotactic markedness weights with a MaxEnt grammar and Gaussian priors. |
| `pan_UR_PHaSE_Learner.py` | The meat of the proposal! A morphologically aware UR PHaSE learner. Generates UR hypotheses, runs EM, optimizes constraint weights, evaluates SR likelihoods, and progressively expands the UR space. |
| `pan_data.csv` | Punjabi surface forms annotated with stem and suffix identifiers. |
| `IPA_segment_feature_vals.csv` | IPA/code-symbol inventory and feature-value matrix used for candidate generation and constraint evaluation. |

## How the learner works

### 1. Surface phonotactics

`pan_phonotactic_learner.py` estimates markedness weights over the observed surface forms. The current constraint set includes:

- `Sprd-L`
- `*NasObs`
- `*NasLat`
- `*NasG`
- `*NasV`
- `*VN`
- `*LowRdV`

Weights are optimized with SLSQP under an L2 Gaussian prior favoring high-weighted markedness weights for a maximally restrictive grammar.

### 2. Initial UR hypothesis space

`pan_UR_PHaSE_Learner.py` first constructs 0-disparity UR candidates from the surface realizations associated with each morpheme. Candidates for a given morpheme begin with equal prior probability.

### 3. MaxEnt grammar

For every stem-UR/suffix-UR combination, the learner generates possible surface candidates and calculates their harmony score, where harmony is the weighted sum of constraint violations.

The morphophonological constraint set currently includes:

- `Sprd-L`
- `*NasObs`
- `*NasLat`
- `*NasG`
- `*NasV`
- `*VN`
- `IDnas`
- `IDFin(nas)`
- `ID(nas)/_V(-nas)`
- `IDrd`
- `*LowRd`

### 4. Expectation-maximization

The E-step calculates posterior probabilities over possible stem-UR/suffix-UR analyses.

The M-step re-estimates the MaxEnt weights using the expected violation counts under those UR posteriors. Markedness, general faithfulness, and contextual-faithfulness constraints have separate Gaussian-prior parameters.

EM continues until the maximum change in the joint UR posteriors falls below the convergence tolerance.

### 5. Minimum likelihood threshold

After EM convergence, the learner checks the marginal likelihood of every observed SR. The current likelihood threshold is:

```python
P(SR | Grammar) >= 0.95
```

If every SR meets the likelihood threshold, learning stops.

### 6. Targeted hypothesis-space expansion

If one or more of the SRs fails to reach the likelihood threshold, the learner:

1. finds markedness constraints whose optimized weights are non-maximal;
2. determines which of those constraints are violated in the observed data;
3. retrieves the features associated with those constraints from `con_feats_dict`;
4. generates URs at the next disparity level by flipping only those feature values; and
5. re-initializes EM learning using the expanded UR hypothesis space.

For example, violations implicating `*VN`, `*NasV`, or `Sprd-L` cause the learner to consider new URs involving changes to `[nasal]`.

## Requirements
- Python 3.9 or newer
- NumPy
- pandas
- SciPy

Install the dependencies with:

```bash
python -m pip install numpy pandas scipy
```
## Setup

Clone the repository:

```bash
git clone https://github.com/joncparamore/UR_PHaSE_Learner.git
cd UR_PHaSE_Learner
```

The scripts currently contain a machine-specific line near the top:

```python
os.chdir("/Users/joncparamore/Github/UR_PHaSE_Learner")
```

Before running the code on another machine, remove that line or change it to the location of your clone. When the scripts are launched from the repository root, the remaining `Path`-based file references locate the included data files.

## Running the learners

Run the surface phonotactic learner:

```bash
python pan_phonotactic_learner.py
```

Run the morphologically aware PHaSE learner:

```bash
python pan_UR_PHaSE_Learner.py
```

The scripts print optimization diagnostics, constraint weights, candidate probabilities, UR posterior distributions, and SR likelihoods to the terminal.

The two scripts are currently independent: `pan_UR_PHaSE_Learner.py` initializes its constraint weights internally rather than automatically importing the output of `pan_phonotactic_learner.py`. This means you will need to manually update the vector of weights, the initial_WEIGHTS variable, in `pan_UR_PHaSE_Learner.py` with the weights learned by `pan_phonotactic_learner.py`.

## Input data

### Morphological data

`pan_data.csv` has no header. Each row contains a surface form followed by a pair of morpheme identifiers:

```
sa,"(2,0)"
sāVā,"(2,1)"
gā,"(3,0)"
gāVā,"(3,1)"
tavān,"(4,0)"
```

The pair is interpreted as:

```surface_realization
(stem_id, suffix_id)
```

In the current Punjabi implementation:

- suffix ID `0` represents the null suffix;
- suffix ID `1` represents `/ʋā/`; and
- suffixed forms are segmented by removing the final two code symbols from the SR.

Each `(stem_id, suffix_id)` pair should be unique because the current importer stores the data in a Python dictionary.

### Segment-feature data

`IPA_segment_feature_vals.csv` contains:

- `ipa`: the standard IPA symbols;
- `code_symbol`: the symbol used internally by the learner (used for 1-character unicode reasons); and
- one column for each phonological feature.

Feature values are:

| Value | Interpretation |
| --- | --- |
| `+` | Positive specification |
| `-` | Negative specification |
| `0` | Feature is unspecified or inapplicable |

The learner treats two segments as feature-flip partners only when:

1. they differ in exactly one feature column; and
2. that difference is a genuine `+`/`-` opposition.

The `code_symbol` column represents multi-character IPA segments, such as affricates or nasal vowels, to be represented by a single symbol during character-by-character candidate generation. If this is changed, the code will not work properly.

## Interpreting the output

A learned UR distribution is printed by morpheme:

```text
Morpheme 4:
  tɑʋɑn      1.000000
  tɑʋān      0.000000
```

This indicates that the posterior probability is concentrated on `/tɑʋɑn/`.

Candidate probabilities are printed in the following form:

```text
UR /tɑʋɑn/ → OBSERVED [tɑʋān]: 0.539
UR /tɑʋɑn/ → competitor [tāVān]: 0.392
```

These values describe the MaxEnt distribution over surface candidates conditioned on the displayed UR. Only candidates above the diagnostic printing threshold may be shown, so the printed probabilities do not necessarily sum to one.

The marginal likelihood:

```text
P(tɑʋān | Grammar): 0.99
```

sums over all possible UR analyses weighted by their current UR probabilities. This is the quantity evaluated against the likelihood threshold.

## Current implementation assumptions

This repository is research code tailored to the included Punjabi analysis. The current implementation assumes:

- one-to-one, position-preserving UR–SR correspondence;
- no insertion, deletion, or metathesis;
- internal segment representations that can be processed character by character;
- a null suffix and one overt suffix with IDs `0` and `1`;
- a hard-coded realization of suffix `/ʋā/`;
- feature-flip-based UR and SR candidate generation;
- nasal and round alternations in the current SR candidate generator; and
- direct execution of scripts rather than a packaged command-line interface.

These assumptions should be revised before applying the learner to a substantially different morphological system.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{paramore-2026-learning,
    title = {Learning Latent Representations with Progressive Hypothesis Space Expansion},
    author = {Paramore, Jonathan Charles},
    editor = {Voigt, Rob and Warstadt, Alex and Feldman, Naomi and Linzen, Tal},
    booktitle = {Proceedings of the Society for Computation in Linguistics 2026},
    year = {2026},
    address = {San Diego, CA},
    publisher = {Association for Computational Linguistics},
    pages = {47--56},
    doi = {10.18653/v1/2026.scil-main.5},
    url = {https://aclanthology.org/2026.scil-main.5/}
}
```

## Author

Jonathan Charles Paramore  
[GitHub](https://github.com/joncparamore)