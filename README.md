# IST 691 – Deep Learning in Practice
**Financial Sentiment Analysis · FinBERT vs LSTM vs TF-IDF**
Syracuse University · M.S. Applied Data Science · Spring 2025

---

## Overview

Classified sentiment in SEC filings using three approaches — a TF-IDF baseline, a custom LSTM, and FinBERT (domain-pretrained BERT). The Hugging Face Trainer broke on Google Colab, so the PyTorch training loop was written manually: gradient accumulation, learning rate scheduling, batch construction, and evaluation from scratch. FinBERT won. Deep learning lost to the baseline on a 2,200-sentence corpus — and the paper explains exactly why.

## Results

| Model | Accuracy |
|-------|----------|
| **FinBERT** (transfer learning) | **96%** |
| TF-IDF + Logistic Regression | 90% |
| LSTM (trained from scratch) | 72% |

**Takeaway:** Transfer learning from a domain-relevant model outperforms training from scratch on small datasets. Every time.

## Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `FinBERT` · `scikit-learn` · `NLTK` · `Jupyter`

## Files

| File | Description |
|------|-------------|
| `Moskova_StJulien_Sentiment_Analysis_Financial_Text.ipynb` | Full pipeline — preprocessing, TF-IDF, LSTM, FinBERT, evaluation |
| `Sentiment Classification In SEC Filings.pdf` | Conference-style research paper |

## How to Run

```bash
pip install torch transformers scikit-learn nltk pandas numpy jupyter

# Open the notebook
jupyter notebook Moskova_StJulien_Sentiment_Analysis_Financial_Text.ipynb
```

> Note: FinBERT fine-tuning requires GPU (Google Colab T4 recommended). The manual PyTorch training loop is in the notebook — no Hugging Face Trainer dependency.

---

**Moskova St Julien** · [kingisbarlo.github.io](https://kingisbarlo.github.io)
