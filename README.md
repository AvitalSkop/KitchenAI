# KitchenAI

**A cooking assistant that only uses what you have.**

Project proposal for *Large Language Models and Its Applications*, Bar-Ilan University.
Avital Skop and Roy Turgeman.

**[Read the proposal (PDF)](kitchenai_proposal.pdf)**

## Overview

You open the fridge and ask: *"Something salty for breakfast? I have 15 minutes."*
Chatbots often suggest dishes that need ingredients you don't have, ignore parts of the
request, and rarely say when a dish is impossible. We propose KitchenAI, an assistant that
builds an ingredient list from fridge photos, a grocery receipt or typed text. It then
answers with a recipe that uses only those ingredients, or with a clear "can't" plus what
is missing.

## Research question

> Can a small open LLM, fine-tuned on generated and automatically verified data, follow
> detailed food preferences while using only the user's real ingredients, as well as a much
> larger model that was not fine-tuned?

## Proposed approach

- **Zero-shot recognition.** A zero-shot segmentation model (photos) and an off-the-shelf
  vision-language model (receipts) will build the ingredient list. Nothing on the vision
  side will be fine-tuned, and the user confirms the list.
- **Structured output.** The recipe model will return one JSON object: the constraints it
  understood, whether a dish is possible, the recipe with ingredient IDs and grams, and
  anything missing.
- **Scalable synthetic data generation.** A template-based generator will sample the
  constraints first, then a fridge, a user profile and a request in Hebrew, English or
  mixed, so each label exists before its text. Training targets will be generated
  automatically and kept only if they pass the verifier's checks. LLM-assisted generation
  is a possible extension.
- **Training.** Supervised fine-tuning (LoRA) of a small open LLM on the verified
  examples. A learning curve over training-set size is an optional experiment.

## Proposed evaluation

Each test item will come with an answer key of constraints. An answer passes if it is
**grounded** (uses only available ingredients), stays within the **quantities** on hand,
meets every **hard constraint** (time, diet, allergens, equipment) and satisfies the
**soft preferences** (e.g. savory, breakfast). On requests verified as infeasible, the
correct answer is a "can't" that names what is missing. The headline metric will be the
**Verified Success Rate**, the share of test items that pass.

Soft preferences are subjective, so they will be estimated three ways: a nutrition rule,
a blind LLM judge and a meal classifier. Each checker will be compared against our hand
labels, with our own inter-annotator agreement as a reference, and a blind human spot
check will cover a sample of answers. To mitigate evaluation circularity, reported scores
will not rely only on the rules used to generate the training data.

Baselines will include recipe retrieval and the template solver (no LLM), the small model
before fine-tuning under matched inference conditions, and a larger prompted model as a
large-model reference baseline. Test sets will include held-out synthetic data, requests
written by classmates, and real fridge photos and receipts.

## Status

This repository contains the initial project proposal. The work it describes is proposed
and has not been carried out yet, so there are no results.
