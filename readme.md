# Next Word Prediction (LSTM, Keras/TensorFlow)

## Overview

- This project implements a next‑word prediction model using a Recurrent Neural Network with an LSTM layer, trained on a Sherlock Holmes text corpus to suggest the most probable next word given a short context window of prior words.

- The notebook/code demonstrates tokenization, feature engineering via one‑hot word encodings, an LSTM‑based classifier over the vocabulary, and simple top‑k sampling to generate completions from a seed phrase.

## Motivation

- Next‑word prediction underlies features in mobile keyboards, search suggestions, and assistants, where fast, context‑aware completions improve typing efficiency and user experience.

- A compact LSTM approach provides an accessible baseline for educational use, illustrating sequence modeling and inference without requiring large corpora or heavy infrastructure.

## Dataset

- Source: a Project Gutenberg Sherlock Holmes text file loaded from a local path (1661-0.txt), lowercased into a single string for tokenization and modeling.

- Size: the article’s example reports a corpus length of 581,887 characters before tokenization, with words extracted using a RegexpTokenizer to remove special characters.


## Preprocessing

- Tokenization: NLTK RegexpTokenizer(r'\w+') converts the corpus to an ordered list of words, and a vocabulary is built from unique tokens with an index mapping for one‑hot encoding.

- Sliding windows: using WORD_LENGTH = 5, create training pairs where prev_words holds each 5‑word context and next_words holds the subsequent target word for supervised learning.


## Feature engineering

- One‑hot features: construct X with shape (num_samples, WORD_LENGTH, vocab_size) as boolean one‑hot encodings, and labels Y with shape (num_samples, vocab_size) for softmax classification.

- Vocabulary mapping: unique_word_index maps each word to a column in X and Y, enabling deterministic indexing during training and inference.


## Model

- Architecture: a Sequential model with LSTM(128) over the time dimension and a Dense(vocab_size) output layer with softmax to score candidate next words.

- Objective: multi‑class next‑word classification using categorical_crossentropy, optimized with RMSprop(lr=0.01) as configured in the example.


## Training

- Procedure: compile the model with accuracy tracking and fit on the one‑hot sequences with typical settings such as validation_split=0.05, batch_size=128, and a demonstration epoch count in the example code path, saving both model and training history.

- Artifacts: the model is saved as keras_next_word_model.h5, and the training history is pickled for later inspection and plotting of accuracy and loss curves.


## Evaluation

- Metrics and plots: the recorded training and validation accuracy/loss are plotted from the saved history to visualize learning dynamics and signs of under/overfitting on the corpus.

- Practical check: sample predictions from seed contexts provide a qualitative sanity check that outputs are sensible and reflect the style of the training text.


## Inference

- Input preparation: prepare_input converts a 5‑word seed string into a one‑hot tensor of shape (1, WORD_LENGTH, vocab_size) aligned with the training vocabulary.

- Sampling: a sample function transforms predicted probabilities with a log/exp trick and returns top‑n indices, which feed a predict_completion/predict_completions routine to produce the next word suggestions from the model.


## Alternative tokenizer/embedding variant

- Modern pipeline: a Tokenizer plus Embedding→LSTM→Dense can replace hand‑rolled one‑hot encodings, reducing memory and often improving performance on larger corpora.

- Example pattern: tokenize text, build padded n‑gram sequences, train an Embedding + LSTM model, and iteratively generate next words from a seed by argmax over softmax outputs.


## Repository structure

- README.md — project description, setup, usage, and references for reproducibility.

- 1661-0.txt — local text corpus file used for training and testing, or an equivalent Sherlock Holmes text file.

- next_word_prediction.ipynb — Python script or notebook implementing preprocessing, training, evaluation, and inference routines following the steps above.

```
.
├── README.md
├── 1661-0.txt
└── next_word_prediction.ipynb
```


## Setup

- Python dependencies: numpy, nltk, tensorflow/keras, matplotlib; pickle and heapq are from the standard library and require no installation.


## Usage

- Prepare data: place the corpus file at 1661-0.txt and confirm the code points to the correct path before running preprocessing and training.

- Train and evaluate: run the notebook or script to create prev_words/next_words, build X/Y, fit the LSTM model, save artifacts, and plot learning curves from the stored history.

- Generate predictions: call the inference functions with a five‑word seed to receive top‑k next‑word suggestions and inspect qualitative outputs for reasonableness.
