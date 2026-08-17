# Indirect Object Identification: Circuit Replication and Cross-Model Generalization

## Overview

This project investigates how GPT-2 style language models solve Indirect Object Identification (IOI), the task of correctly completing sentences like "When John and Mary went to the store, John gave a drink to ___" with "Mary" rather than "John." Wang et al. (2022) found that GPT-2 Small solves this task using a circuit of roughly 26 attention heads across seven functional roles, identified through causal intervention techniques including activation patching and path patching.

The project has two parts. Part 1 replicates the core structure of that circuit in GPT-2 Small using direct logit attribution and activation patching, then compares the results against the published circuit. Part 2 tests whether the same circuit structure appears in a larger model, GPT-2 Medium, as a basic check of whether the circuit reflects a general solution to the task or is specific to one model's particular weights.

## Background

The IOI task requires a model to identify which of two names in a sentence is being referred to as the recipient, based on grammatical role rather than word frequency or position alone. In "After John and Mary went to the store, John gave a bottle of milk to ___," John is the subject (the one giving) and appears twice, while Mary is the indirect object (the one receiving) and appears once. The model must predict Mary despite John being the more recently seen name.

The published circuit for GPT-2 Small breaks this into three stages: identifying which names in the sentence are repeated, inhibiting attention to the repeated name, and predicting the non-repeated name as the answer. Each stage is carried out by a distinct set of attention heads.

## Methods

Two core techniques are used throughout:

**Direct logit attribution** decomposes the model's final output into the sum of each component's direct contribution, since the residual stream is additive and the unembedding is close to linear. This identifies which heads contribute directly to the correct prediction, without requiring any intervention on the model.

**Activation patching** measures a component's causal effect on the output by running the model on a correct ("clean") prompt and an incorrect ("corrupted") prompt with the names swapped, then copying a specific activation from the clean run into the corrupted run and measuring how much the output shifts back toward the correct answer. This is applied at the level of the residual stream, and separately at the level of individual attention heads, to localize which parts of the model matter and at which token positions.

## Contents

- `IOI_Guided_Notebook.ipynb`: the full analysis, runnable top to bottom. Part 1 covers dataset construction, the logit difference metric, direct logit attribution, attention pattern visualization, activation patching, and comparison against the published circuit. Part 2 repeats the analysis on GPT-2 Medium and compares the results.
- `README.md`: this file.

## Setup

Requires Python 3, PyTorch, and a GPU is recommended but not required for GPT-2 Small (GPT-2 Medium will run noticeably slower on CPU).

```
pip install transformer_lens circuitsvis
```

The notebook auto-detects and installs dependencies if run in Google Colab.

## Running

Open `IOI_Guided_Notebook.ipynb` and run all cells in order. Each analysis section is followed by a findings block for recording specific results (head indices, comparisons to the published circuit, cross-model observations) before moving to the next section.

## Results

**GPT-2 Small replication:**

The replication recovers all seven roles in the published circuit, and for five of them the exact heads match the paper's list: both Name Mover heads, both Negative Name Mover heads, both Previous Token heads, and the strongest Duplicate Token and Induction heads are identical. This means the simplified pipeline used here, direct logit attribution combined with head-level activation patching and two generic sequence diagnostics, is sufficient to recover a circuit that took a considerably more involved path-patching methodology to originally discover. The two partial matches, S-Inhibition (three of four heads recovered) and Backup Name Mover (three of eight, with one clear false positive at head 10.7), both trace to the same underlying limitation: each role was identified from a single coarse threshold or a single before/after delta, rather than the more surgical, per-path interventions the original paper used. However, the residual stream patching heatmap independently confirms the story these roles are meant to explain. An early signal at the repeated-name position, and a late readout at the final token, with little information moving anywhere else: that is the whole circuit, in outline.

**GPT-2 Medium comparison:**

The comparison to GPT-2 Medium extends this result. Both the direct-output clusters (positive, then negative, in that order) and the early duplicate/induction cluster reappear at closely matching depth fractions in a model with twice the layers and a third more heads per layer, which is evidence that the circuit is a general solution to the IOI task rather than an artifact of GPT-2 Small's specific size. Clean logit difference is nearly identical between the two models (3.55 for Small, 3.52 for Medium), so this structural match is not confounded by one model simply performing the task better or worse than the other. What does not carry over cleanly is the separation between heads that matter directly (Name Movers) and heads that matter only indirectly (S-Inhibition, Induction): in GPT-2 Medium, a single mid-depth head, 12.3, ranks among the top heads by both direct logit attribution and patching recovery, doing both jobs at once in a way no single head does in GPT-2 Small. Thus the right level at which to claim this circuit generalizes is the coarse one, not the literal one. The stage structure travels; the head-for-head map does not.

**Conclusion:**

A lightweight pipeline of direct logit attribution, head-level activation patching, and a small set of generic sequence diagnostics recovers most of a circuit that originally required path patching to discover, and the gaps that remain are concentrated in exactly the two roles, S-Inhibition and Backup Name Mover, that depend on a specific causal intervention rather than a passive measurement. This means the shortfall is not random noise in the method but a predictable consequence of which roles were measured indirectly. The same coarse three-stage structure, an early duplicate-detection stage, a middle routing stage, and a late output stage, reappears at matching depth fractions in a model twice the size, even as the precise boundary between direct and indirect roles blurs at that larger scale. And so a head-for-head transfer claim, or a claim about a precise functional boundary between roles, still needs the kind of more exhaustive, causally precise method the original paper used before it should be trusted. Read at the level of functional stage rather than individual head, though, the same circuit is doing the same work in both models.

## Acknowledgments

This project builds directly on Wang et al., "Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small" (arXiv:2211.00593), and on Neel Nanda's Exploratory Analysis Demo notebook for the TransformerLens library, which this notebook's methodology follows closely. All code in this project was written independently for this project's purposes; the underlying techniques and the GPT-2 Small circuit being replicated are the original contributions of the cited authors.

Built using [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and [CircuitsVis](https://github.com/alan-cooney/CircuitsVis).
