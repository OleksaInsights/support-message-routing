# Automatic Routing of Customer Support Messages

AI for Business, final project 1 (Digital4Business master's, Linköping University).

A machine learning model reads each customer support message, decides what it is about (for example an order, a refund or a payment problem) and sends it to the right support team or to a chatbot. Messages the model is unsure about go to a person.

**Final report:** [PDF](report/AI_For_Business_Project_Report_Final.pdf) — Appendix A (Python) and Appendix B (WEKA) are backed by the files in this repository.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OleksaInsights/support-message-routing/blob/main/notebook/routing.ipynb)

## The business problem

Customer support teams often process thousands of customer queries per day. If each message must be processed by a team member, customers can experience delays in response times. Staff spend more of their time sorting and classifying queries than answering them, and miscategorised queries may not be answered in a timely manner.

**Who is affected?**
- **Customers** not receiving timely responses to their queries. Slow or misdirected answers leave customers frustrated, often forcing them to contact the company a second time or to repeat their problem to several members of staff, which damages their overall experience of the company.
- **Support staff** spending their time categorizing queries instead of resolving those queries.
- **The business**, as dissatisfied customers are less likely to return, to recommend the company to others or to renew their contracts, and more likely to switch to a competitor (churn). Delayed responses and miscategorised queries therefore put customer satisfaction, loyalty and, ultimately, revenue at risk, in addition to the cost of the manual work required to sort the queries.

## The solution

A tool that parses customer support messages, answering routine and frequently asked questions, and identifying customer queries that require escalation to a staff member. This will facilitate speedy resolution of customer queries and ensure that the most urgent cases are prioritised, resulting in more efficient handling of customer queries and greater staff and customer satisfaction.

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

We test in two ways:
- **Test set:** 80/20 stratified split (`random_state=42`), 440 test messages the model never sees during training. This is the final check of the chosen model.
- **10-fold cross-validation** on all 2,200 messages. Every message is tested once; this is the fair way to compare the models, and it is the method WEKA uses.

The baseline (DummyClassifier) always gives the same answer without reading the message, like a receptionist who forwards everything to one team. With 11 equally large categories it is right for only 1 message in 11 (40 of 440 test messages), which is 9.1%. Every useful model must beat this clearly.

| Model | Test set: accuracy (%) | Test set: most confused pair | 10-fold CV: accuracy (%) | WEKA, 10-fold CV (%) |
|---|---:|---|---:|---:|
| Baseline (DummyClassifier) | 9.1 | all predicted as one category | 9.1 ± 0.0 | 9.09 (ZeroR) |
| **Naive Bayes (MultinomialNB)** | **99.5** | ACCOUNT / PAYMENT (1 mistake) | **98.6 ± 0.6** | 97.96 (NaiveBayesMultinomial) |
| Decision Tree (DecisionTreeClassifier) | 94.1 | CONTACT / ORDER (5 mistakes) | 94.6 ± 1.8 | 95.9 (J48) |
| Random Forest (RandomForestClassifier) | 98.6 | ACCOUNT / PAYMENT (1 mistake) | 98.4 ± 0.7 | 98.09 (RandomForest) |
| KNN, K=5 (KNeighborsClassifier) | 98.4 | ACCOUNT / INVOICE (2 mistakes) | 97.5 ± 0.6 | 92.32 (IBk) |

The WEKA results (last column) come from our group member Cormac and are reported as he made them; his outputs are in [`weka/`](weka/). Naive Bayes and Random Forest are equally accurate in both tools (the differences are smaller than the ± spread). IBk scores lower mainly because WEKA's default word features are not TF-IDF weighted or normalised; the notebook (section 10) reproduces this in Python.

Chosen model: **Naive Bayes (MultinomialNB)**: level with Random Forest in accuracy, but faster and easier to explain. The notebook also checks robustness (extra typos, real-looking order numbers and names) and tests character n-grams as an improvement. On clean, synthetic data these scores are an upper limit; real messages will score lower.

## Repository structure

```
support-message-routing/
├── brief/                       the Project 1 assignment brief
├── data/
│   ├── customer_support.csv     2,200 messages, 11 categories × 200 (Python)
│   └── customer_support.arff    the same 2,200 messages for WEKA
├── notebook/
│   └── routing.ipynb            the full analysis, run from start to finish
├── outputs/                     charts and tables created by the notebook
│   ├── flowchart.png
│   ├── results_table.csv
│   ├── test_set_vs_cross_validation.csv
│   ├── python_vs_weka.csv
│   ├── cm_*.png                 one confusion matrix per model
│   ├── robustness_checks.csv
│   ├── char_ngram_results.csv
│   └── top_words_naive_bayes.csv / .png
├── report/
│   ├── AI_For_Business_Project_Report_Final.pdf    the final report
│   └── drafts/report_v2.docx    version 2 of the report (Python and WEKA side by side)
├── weka/                        WEKA analysis (WEKA report, one output file per model,
│                                J48 tree, OutputComparison.xlsx with Weka, Python and comparison sheets)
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

**WEKA analysis**
1. Open WEKA, start the **Explorer** and open `data/customer_support.arff`.
2. On the **Classify** tab, choose `meta → FilteredClassifier`. Set its filter to `StringToWordVector` (lower case, 1,000 words kept) and its classifier to one of the five models: `ZeroR`, `NaiveBayesMultinomialText` (used directly, without the filter), `J48`, `RandomForest` or `IBk`.
3. Select **Cross-validation, 10 folds**, set `category` as the class and click **Start**. The outputs should match the files in `weka/`.

## Data and credit

The data is a balanced sample (200 messages per category) of the Bitext Customer Support dataset. The messages were generated from real customer texts and checked by language experts; names and order numbers are replaced with placeholders such as `{{Order Number}}`, so the data contains no real customer information.

Categories: ACCOUNT, CANCEL (cancellation fees), CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING (shipping address), SUBSCRIPTION (newsletter).

**Dataset credit:** Bitext Innovations. (2024). *Bitext Customer Service Tagged Training Dataset for LLM-based Virtual Assistants* [Dataset]. Hugging Face. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (licence CDLA-Sharing-1.0).
