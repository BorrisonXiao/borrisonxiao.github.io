---
title:          "ASSET: Adaptive Speech Segmentation via Reinforcement Learning"
date:           2026-10-09 20:36:45 +0000
selected:       true
pub:            "arXiv preprint"
pub_date:       "2026"
cover: /assets/images/papers/ASSET.png
abstract: >-
  ASSET uses reinforcement learning to decide where to split speech into segments of varying lengths. It compresses each segment into a single audio token for a language model. Training rewards accurate predictions and penalizes token rates outside a target range. On English LibriSpeech, ASSET achieved a similar word error rate to a system that uses character boundaries from the transcript, with about 25% fewer audio tokens. On Mandarin AISHELL-1, ASSET achieved a lower character error rate than a system that uses phoneme boundaries at a similar token rate.
authors:
  - "Cihan Xiao"
  - "Yuan Tseng"
  - "Matthew Wiesner"
  - "Desh Raj"
  - "Leibny Paola Garcia Perera"
  - "Sanjeev Khudanpur"
  - "David Harwath"
links:
  arXiv: https://arxiv.org/abs/2610.14309
  PDF: https://arxiv.org/pdf/2610.14309
---
