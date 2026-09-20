# IMDB Movie Review Sentiment Analysis

A binary sentiment-classification project using a TensorFlow/Keras SimpleRNN to classify movie reviews as positive or negative. A small Streamlit application provides interactive inference.

## Overview

The project uses the IMDB dataset vocabulary and a recurrent neural network consisting of an embedding layer, a 128-unit SimpleRNN, and a binary output layer. The stored model contains approximately 1.31 million trainable parameters.

## Inference Pipeline

Raw review → lowercase tokenization → IMDB word-index lookup → padding/truncation to 500 tokens → Embedding → SimpleRNN → sentiment score.

The application exposes both the predicted sentiment and the model's output score.

## Repository Structure

- **main.py** — Streamlit inference application
- **prediction.ipynb** — prediction workflow
- **simplernn.ipynb** — model/training notebook
- **simple_rnn_imdb.h5** — trained Keras model
- **pyproject.toml** — project configuration
- **uv.lock** — locked dependency environment

## Model Details

Reviews are converted into integer token IDs using the IMDB vocabulary and padded or truncated to a maximum sequence length of 500.

The stored model architecture is:

Embedding (128 dimensions) → SimpleRNN (128 units) → Dense binary output.

## Run Locally

Install the project dependencies and start the Streamlit application:

    pip install -e .
    streamlit run main.py

Enter a movie review and select **Classify** to obtain the predicted sentiment.

## Tech Stack

**Python · TensorFlow/Keras · NumPy · Streamlit · Jupyter**

## Notes

This is an educational NLP/deep-learning project demonstrating sequence preprocessing, embeddings, recurrent neural networks, model persistence, and interactive inference. The repository does not document a final held-out evaluation score, so no performance number is claimed here.

## Author

Debanjan Sarkar