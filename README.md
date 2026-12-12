# Automatic Routing of Customer Support Messages

AI for Business, final project 1 (Digital4Business master's, Linköping University).

A machine learning model reads each customer support message, decides what it is about (for example an order, a refund or a payment problem) and sends it to the right support team or to a chatbot. Messages the model is unsure about go to a person.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OleksaInsights/support-message-routing/blob/main/notebook/routing.ipynb)

## The business problem

A busy support team receives thousands of messages a day. If each message must be read and forwarded by hand, customers wait longer, staff spend time on sorting instead of solving, and some messages reach the wrong team. A message that lands with the wrong team is read twice, passed on and started again, so the customer waits even longer and staff time is spent twice.

**Who is affected**
- **Customers** wait longer for an answer, and a refund or payment problem that sits in the wrong queue can turn into a complaint or a lost customer.
- **Support staff** spend their time sorting and forwarding instead of solving problems.
- **The business** pays for this manual work and risks lower customer satisfaction.

**What routing brings**
A tool that parses customer support messages and identifies those that need escalation to a staff member. Simple, common questions are routed automatically to the department responsible for the case (for example billing or logistics) or answered by a chatbot, while unclear or urgent messages go to a person. This should result in speedy resolution of client queries and make sure that the most urgent ones are dealt with in a timely manner, which supports customer satisfaction. The expected benefits are faster replies, lower costs, and staff who are free for difficult cases.

## How the system works

```mermaid
flowchart LR
    A["Customer message<br/>e.g. 'where is my refund?'"] --> B["Text to numbers<br/>(TF-IDF word weights)"]
    B --> C["Classification model<br/>(Naive Bayes)"]
    C --> D{"Is the model sure?<br/>confidence above threshold"}
    D -- "yes" --> E["Predicted category<br/>ORDER, REFUND, PAYMENT ..."]
    E --> F["Department responsible for the case<br/>e.g. billing team for payments and refunds,<br/>logistics team for deliveries"]
    E --> G["Chatbot answers<br/>simple questions"]
    D -- "no, unsure" --> H["Human agent reads the message<br/>and forwards it to the<br/>right department"]
```

The same flowchart is saved as an image in [`outputs/flowchart.png`](outputs/flowchart.png).

## Results in short

Test set of 440 messages (40 per category), 80/20 stratified split, `random_state=42`.

The baseline (DummyClassifier) always gives the same answer without reading the message, like a receptionist who forwards everything to one team. With 11 equally large categories it is right for only 1 message in 11 (40 of 440 test messages), which is 9.1%. Every useful model must beat this clearly.

| Model | Accuracy (%) | Weighted F1 (%) | Most confused pair |
|---|---:|---:|---|
| Baseline (DummyClassifier) | 9.1 | 1.5 | all predicted as one category |
| **Naive Bayes (MultinomialNB)** | **99.5** | **99.5** | ACCOUNT / PAYMENT (1 mistake) |
| Decision Tree (DecisionTreeClassifier) | 94.1 | 94.2 | CONTACT / ORDER (5 mistakes) |
| Random Forest (RandomForestClassifier) | 98.6 | 98.6 | ACCOUNT / PAYMENT (1 mistake) |
| KNN, K=5 (KNeighborsClassifier) | 98.4 | 98.4 | ACCOUNT / INVOICE (2 mistakes) |

Chosen model: **Naive Bayes (MultinomialNB)**, the most accurate, the fastest and the easiest to explain. The notebook also checks robustness (cross-validation, extra typos, real-looking order numbers and names) and tests character n-grams as an improvement. On clean, synthetic data these scores are an upper limit; real messages will score lower.

## Repository structure

```
support-message-routing/
├── data/
│   └── customer_support.csv     2,200 messages, 11 categories × 200
├── notebook/
│   └── routing.ipynb            the full analysis, run from start to finish
├── outputs/                     charts and tables created by the notebook
│   ├── flowchart.png
│   ├── results_table.csv
│   ├── cm_*.png                 one confusion matrix per model
│   ├── robustness_checks.csv
│   ├── char_ngram_results.csv
│   └── top_words_naive_bayes.csv / .png
├── report/                      the project report (Markdown and Word)
├── requirements.txt
└── README.md
```

## How to run

**In Google Colab (no installation)**
1. Click the **Open in Colab** badge above.
2. Connect to a runtime, then choose **Runtime → Run all**. Nothing needs to be installed: Colab already has all the libraries. The notebook reads the data directly from this repository, and the charts appear in the notebook (and in an `outputs/` folder in the Colab session).

**On your own computer (only if you don't use Colab)**
1. Clone the repository: `git clone https://github.com/OleksaInsights/support-message-routing.git`
2. Install the libraries: `pip install -r requirements.txt` (plus `jupyter` if you don't have it).
3. Open `notebook/routing.ipynb` from the `notebook/` folder and run all cells. Charts and tables are saved to `outputs/`.

The whole notebook runs in under a minute on a normal laptop; no GPU is needed.

## Data and credit

The data is a balanced sample (200 messages per category) of the Bitext Customer Support dataset. The messages were generated from real customer texts and checked by language experts; names and order numbers are replaced with placeholders such as `{{Order Number}}`, so the data contains no real customer information.

Categories: ACCOUNT, CANCEL (cancellation fees), CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING (shipping address), SUBSCRIPTION (newsletter).

**Dataset credit:** Bitext Innovations. (2024). *Bitext Customer Service Tagged Training Dataset for LLM-based Virtual Assistants* [Dataset]. Hugging Face. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (licence CDLA-Sharing-1.0).
