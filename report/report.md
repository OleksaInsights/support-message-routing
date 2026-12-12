# Automatic Routing of Customer Support Messages

*AI for Business, final project 1 (Python)*

**Group members:** _to be added_  
**Code:** https://github.com/OleksaInsights/support-message-routing (notebook: `notebook/routing.ipynb`)

## 1. Business problem

A busy support team receives thousands of messages a day. If each message must be read and forwarded by hand, customers wait longer, staff spend time on sorting instead of solving, and some messages reach the wrong team. A message that lands with the wrong team is read twice, passed on and started again, so the customer waits even longer and staff time is spent twice.

**Who is affected**

- **Customers** wait longer for an answer, and a refund or payment problem that sits in the wrong queue can turn into a complaint or a lost customer.
- **Support staff** spend their time sorting and forwarding instead of solving problems.
- **The business** pays for this manual work and risks lower customer satisfaction.

**What routing brings.** A tool that parses customer support messages and identifies those that need escalation to a staff member. Simple, common questions are routed automatically to the department responsible for the case (for example billing or logistics) or answered by a chatbot, while unclear or urgent messages go to a person. This should result in speedy resolution of client queries and make sure that the most urgent ones are dealt with in a timely manner, which supports customer satisfaction. The expected benefits are faster replies, lower costs, and staff who are free for difficult cases.

## 2. How the system works

![Routing flowchart: message → text to numbers → model → confidence check → responsible department or chatbot, or a human agent when the model is unsure](../outputs/flowchart.png)

1. A customer message arrives.
2. TF-IDF turns the text into numbers (word weights).
3. The classification model predicts a category and how sure it is.
4. If it is sure, the message goes to the department responsible for the case (for example the billing team for payments and refunds, the logistics team for deliveries), or a chatbot answers simple questions.
5. If it is unsure, a human agent reads the message and forwards it to the right department.

The model only replaces the sorting of messages; solving the customer's problem stays with the responsible department.

## 3. Data

| Item | Value |
|---|---|
| Source | Bitext Customer Support dataset (balanced sample) |
| Messages | 2,200, in 11 categories × 200 |
| Categories | ACCOUNT, CANCEL (cancellation fees), CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT, REFUND, SHIPPING (shipping address), SUBSCRIPTION (newsletter) |
| Missing values / duplicates | none / none |
| Message length | 1–16 words, median 9 |
| Typos | 319 of 735 different words appear only once, mostly misspellings (*acount*, *cancelliung*) |
| Placeholders | 292 messages, e.g. `{{Order Number}}` (138), `{{Person Name}}` (74) |
| Swear words | 124 messages (*damn*, *bloody* …) |

- **Balanced data:** every category has 200 messages, so accuracy is a fair measure. A model that always gives the same answer without reading the message, like a receptionist who forwards everything to one team, is right only for that team's messages: 1 message in 11 (40 of the 440 test messages), which is 9.1%. This is the baseline (DummyClassifier) that every useful model must beat.
- **Category names:** the file uses CANCEL, SUBSCRIPTION and SHIPPING where the brief says CANCELLATION_FEE, NEWSLETTER and SHIPPING_ADDRESS; we use the file's names.
- **Synthetic but realistic:** the messages were generated from real customer texts and checked by language experts. They contain typos, informal language and rude wording, but no real customer data.
- **Limitation:** placeholders are an easy clue (`{{Order Number}}` appears almost only in ORDER), and real inboxes are unbalanced and messier.

## 4. Method

- **Split:** 80% training (1,760 messages), 20% testing (440 messages, 40 per category), stratified by category, `random_state=42`.
- **Text to numbers:** TF-IDF gives each word in a message a weight. Words that are rare across messages but present in this one (*refund*, *invoice*) weigh more than common words (*I*, *help*). The vocabulary is learned from the training set only.
- **Models:**

| Model | How it works | Fit for short texts |
|---|---|---|
| Baseline (DummyClassifier) | Always predicts the most frequent category. | Baseline only (~9%). |
| Naive Bayes (MultinomialNB) | Learns how likely each word is in each category. | Very good: built for word counts, fast. |
| Decision Tree (DecisionTreeClassifier) | A chain of yes/no questions about single words. | Limited: one missing or misspelt word changes the path. |
| Random Forest (RandomForestClassifier) | Many trees vote. | Good, but slower and harder to explain. |
| KNN, K=5 (KNeighborsClassifier) | Majority category of the 5 most similar messages. | Good here, but slow with large volumes. |

- **Extra checks:** 5-fold cross-validation; a test set with extra typos; placeholder messages with real-looking details (e.g. *purchase 48213*); character n-grams as an improvement.

## 5. Results

| Model | Accuracy (%) | Weighted F1 (%) | Most confused pair |
|---|---:|---:|---|
| Baseline (DummyClassifier) | 9.1 | 1.5 | all predicted as one category |
| **Naive Bayes (MultinomialNB)** | **99.5** | **99.5** | ACCOUNT / PAYMENT (1 mistake) |
| Decision Tree (DecisionTreeClassifier) | 94.1 | 94.2 | CONTACT / ORDER (5 mistakes) |
| Random Forest (RandomForestClassifier) | 98.6 | 98.6 | ACCOUNT / PAYMENT (1 mistake) |
| KNN, K=5 (KNeighborsClassifier) | 98.4 | 98.4 | ACCOUNT / INVOICE (2 mistakes) |

![Confusion matrix of the chosen model, Naive Bayes (MultinomialNB)](../outputs/cm_multinomial_naive_bayes.png)

The confusion matrices of all five models are in the appendix and in the `outputs/` folder.

**Robustness checks**

| Model | 5-fold CV accuracy (%) | With extra typos (%) | Placeholder messages with real details (%) |
|---|---:|---:|---:|
| Naive Bayes (MultinomialNB) | 98.4 ± 0.3 | 99.5 | 96.5 |
| Decision Tree (DecisionTreeClassifier) | 94.0 ± 0.7 | 87.3 | 80.7 |
| Random Forest (RandomForestClassifier) | 98.5 ± 0.6 | 96.4 | 91.2 |
| KNN, K=5 (KNeighborsClassifier) | 97.3 ± 0.4 | 98.0 | 86.0 |

On the placeholder messages, all models scored 100% while the tags were present.

**Extra: character n-grams.** Cutting words into 2–5-letter pieces helps with typos: Random Forest reaches 99.4% and KNN 99.2% in cross-validation, and both become more robust to typos. Naive Bayes stays at the same level, and the character-based Decision Tree breaks down on real details (about 60%).

## 6. Interpretation

- **All real models beat the baseline by far.** Naive Bayes, Random Forest and KNN reach 98–99.5%; the Decision Tree 94%.
- **Why alike categories get confused.** Mistakes happen where categories share words. *Cancel* appears in CANCEL, ACCOUNT, SUBSCRIPTION and ORDER; *update* and *address* in SHIPPING and ACCOUNT; *order* in ORDER and DELIVERY. The two Naive Bayes mistakes: *"I don't know how I can inform of problems with sign-up"* (ACCOUNT → PAYMENT, because *inform of problems* is typical for payment issues) and *"how to update my personal info"* (ACCOUNT → SHIPPING, because of *update*). The Decision Tree sends delivery questions such as *"when my order is going to arrive"* to ORDER.
- **What a misrouted message costs.** The customer waits while the wrong team reads and forwards the message; for a refund or payment problem this can mean a second complaint, a lost sale or a cancelled contract, and staff time is spent twice. That is why messages the model is unsure about go to a person.
- **Why real results will be lower.** The data is balanced, each message has one topic, placeholders give easy clues, and the phrasing is repetitive. Replacing placeholders with real details already lowers accuracy (Decision Tree 100% → 81%, KNN → 86%). Real inboxes are unbalanced, mix several topics in one message, and use other languages and company-specific terms. The 99% is an upper limit; the model must be retrained and tested on the company's own messages before going live.
- **Confidence.** On the test set the model's median confidence is 80%. On four freely written new messages it chose sensible categories but with only 25–55% confidence. With a 50% threshold, about 91% of test messages would be routed automatically and the rest would go to a person.

## 7. Chosen model

**Naive Bayes (MultinomialNB) with word TF-IDF.**

- **Accuracy:** highest on the test set (99.5%, 2 mistakes in 440) and 98.4% in cross-validation, level with the best other models.
- **Speed:** trains and predicts in a fraction of a second; Random Forest is many times slower, and KNN compares every new message with all stored ones.
- **Explainability:** for each category we can list the words that drive the decision, so staff can understand why a message was routed.
- **Robustness:** hardly affected by extra typos, and loses the least when placeholders are replaced by real details.

Random Forest (RandomForestClassifier) with character n-grams is a close alternative if real messages contain many more typos, but it is slower and harder to explain.

## 8. Most important words

Words that are much more likely in a category than in the others (Naive Bayes, MultinomialNB):

| Rank | REFUND | PAYMENT | ORDER | CANCEL |
|---:|---|---|---|---|
| 1 | money | payment | order | early |
| 2 | refund | payments | number | termination |
| 3 | reimbursement | online | purchase | withdrawal |
| 4 | in | options | some | fees |
| 5 | cases | with | several | fee |
| 6 | request | list | articles | exit |
| 7 | rebate | accepted | status | charge |
| 8 | back | inform | items | cancellation |
| 9 | reimbursements | allowed | of | penalties |
| 10 | compensation | modalities | earn | charges |

![Most important words for four categories](../outputs/top_words_naive_bayes.png)

These are the words a human agent would look for. *Number* in the ORDER list comes from the `{{Order Number}}` placeholder, which confirms the placeholder clue described above.

## 9. Ethics

> _To be written by the group (step 2): three short paragraphs, each with an issue and a solution. Options from the brief: privacy, fairness to customers who write with typos or in a second language, transparency, human control, offensive messages._

## 10. Creative ideas

> _To be written by the group (step 2): two ideas that make the system more useful, for example automatic first replies, marking complaints as urgent, or sending unclear messages to a person._

## 11. Contributions

| Group member | Main responsibilities | Evidence (sections, commits, files) | Contribution (%) |
|---|---|---|---:|
|  |  |  |  |
|  |  |  |  |
|  |  |  |  |
|  |  |  |  |
| **Total** |  |  | **100** |

## 12. Dataset credit

Bitext Innovations. (2024). *Bitext Customer Service Tagged Training Dataset for LLM-based Virtual Assistants* [Dataset]. Hugging Face. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (licence CDLA-Sharing-1.0).

## Appendix: confusion matrices

![Baseline (DummyClassifier)](../outputs/cm_dummy_baseline.png) ![Naive Bayes (MultinomialNB)](../outputs/cm_multinomial_naive_bayes.png)

![Decision Tree (DecisionTreeClassifier)](../outputs/cm_decision_tree.png) ![Random Forest (RandomForestClassifier)](../outputs/cm_random_forest.png)

![KNN, K=5 (KNeighborsClassifier)](../outputs/cm_knn_k_5.png)
