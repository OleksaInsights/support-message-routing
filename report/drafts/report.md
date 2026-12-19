# Automatic Routing of Customer Support Messages

*AI for Business, final project 1 (Python)*

**Group members:** Cormac and Oleksandra  
**Code:** https://github.com/OleksaInsights/support-message-routing (Python notebook: `notebook/routing.ipynb`; WEKA outputs: `weka/`)

## 1. Business problem

A busy support team receives thousands of messages a day. If each message must be read and forwarded by hand, customers wait longer, staff spend time on sorting instead of solving, and some messages reach the wrong team. A message that lands with the wrong team is read twice, passed on and started again, so the customer waits even longer and staff time is spent twice.

**Who is affected**

- **Customers** wait longer for an answer, and a refund or payment problem that sits in the wrong queue can turn into a complaint or a lost customer.
- **Support staff** spend their time sorting and forwarding instead of solving problems.
- **The business** pays for this manual work and risks lower customer satisfaction.

**What routing brings.** A tool that parses customer support messages and identifies those that need escalation to a staff member. Simple, common questions are routed automatically to the department responsible for the case (for example billing or logistics) or answered by a chatbot, while unclear or urgent messages go to a person. This should result in speedy resolution of client queries and make sure that the most urgent ones are dealt with in a timely manner, which supports customer satisfaction. The expected benefits are faster replies, lower costs, and staff who are free for difficult cases.

## 2. How the system works

![Routing flowchart: message → text to numbers → model → confidence check → responsible department or chatbot, or a human agent when the model is unsure](../../outputs/flowchart.png)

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

- **Two ways of testing:**
  - **Test set:** 80% training (1,760 messages), 20% testing (440 messages, 40 per category), stratified by category, `random_state=42`.
  - **10-fold cross-validation:** all 2,200 messages cut into 10 parts; train on 9, test on the 10th, ten times, so every message is tested once (as in WEKA).
- **Two tools:** Python (scikit-learn) and WEKA. Both use the same data and the same five model types.
- **Text to numbers:** TF-IDF gives each word in a message a weight. Words that are rare across messages but present in this one (*refund*, *invoice*) weigh more than common words (*I*, *help*). The vocabulary is learned from the training set only.
- **Models:**

| Model | How it works | Fit for short texts |
|---|---|---|
| Baseline (DummyClassifier) | Always predicts the most frequent category. | Baseline only (~9%). |
| Naive Bayes (MultinomialNB) | Learns how likely each word is in each category. | Very good: built for word counts, fast. |
| Decision Tree (DecisionTreeClassifier) | A chain of yes/no questions about single words. | Limited: one missing or misspelt word changes the path. |
| Random Forest (RandomForestClassifier) | Many trees vote. | Good, but slower and harder to explain. |
| KNN, K=5 (KNeighborsClassifier) | Majority category of the 5 most similar messages. | Good here, but slow with large volumes. |

- **Extra checks:** a test set with extra typos; placeholder messages with real-looking details (e.g. *purchase 48213*); character n-grams as an improvement.

## 5. Results

We test in two ways, because each answers a different question:

| | Test set (80/20 split) | 10-fold cross-validation |
|-----------|----------------------|----------------------|
| **Question it answers** | Does the chosen model work on messages it has never seen? (final check) | Which model is best? (fair comparison) |
| **Strength** | Test messages stay untouched while the model is chosen, so the final score is honest. Also used for the confusion matrices and the robustness checks. | Every message is tested once, and the ± shows how much the score moves. Differences smaller than the ± are not real. |
| **Weakness** | Only 440 messages: one message changes the score by 0.23 points, so it can be lucky. | No untouched final exam. |

| Model | Test set: accuracy (%) | Test set: weighted F1 (%) | Test set: most confused pair | 10-fold CV: accuracy (%) | 10-fold CV: weighted F1 (%) |
|------------------------------|----------:|----------:|------------------|------------:|------------:|
| Baseline (DummyClassifier) | 9.1 | 1.5 | all predicted as one category | 9.1 ± 0.0 | 1.5 ± 0.0 |
| **Naive Bayes (MultinomialNB)** | **99.5** | **99.5** | ACCOUNT / PAYMENT (1 mistake) | **98.6 ± 0.6** | **98.6 ± 0.6** |
| Decision Tree (DecisionTreeClassifier) | 94.1 | 94.2 | CONTACT / ORDER (5 mistakes) | 94.6 ± 1.8 | 94.6 ± 1.8 |
| Random Forest (RandomForestClassifier) | 98.6 | 98.6 | ACCOUNT / PAYMENT (1 mistake) | 98.4 ± 0.7 | 98.4 ± 0.7 |
| KNN, K=5 (KNeighborsClassifier) | 98.4 | 98.4 | ACCOUNT / INVOICE (2 mistakes) | 97.5 ± 0.6 | 97.5 ± 0.7 |

Both methods give the same ranking. The test set makes Naive Bayes look clearly best (99.5%); cross-validation shows that Naive Bayes (98.6%) and Random Forest (98.4%) are level within the normal spread. The 99.5% was partly a lucky split; the honest estimate for new messages of this kind is about 98.5%.

![Confusion matrix of the chosen model, Naive Bayes (MultinomialNB)](../../outputs/cm_multinomial_naive_bayes.png)

The confusion matrices of all five models are in the appendix and in the `outputs/` folder.

**Robustness checks**

Two checks on the test set make the messages more like a real inbox:

| Model | Test set (%) | With extra typos (%) | Placeholder messages with real details (%) |
|------------------------------|----------:|----------:|---------------:|
| Naive Bayes (MultinomialNB) | 99.5 | 99.5 | 96.5 |
| Decision Tree (DecisionTreeClassifier) | 94.1 | 87.3 | 80.7 |
| Random Forest (RandomForestClassifier) | 98.6 | 96.4 | 91.2 |
| KNN, K=5 (KNeighborsClassifier) | 98.4 | 98.0 | 86.0 |

On the placeholder messages, all models scored 100% while the tags were present.

**Extra: character n-grams.** Cutting words into 2–5-letter pieces helps with typos: Random Forest reaches 99.5% and KNN 99.2% in 10-fold cross-validation, and both become more robust to typos. Naive Bayes stays at the same level, and the character-based Decision Tree breaks down on real details (about 60%).

## 6. Comparison of Python and WEKA

Cormac ran the same task in WEKA (StringToWordVector with ZeroR, NaiveBayesMultinomial, J48, RandomForest and IBk, 10-fold cross-validation); his results are shown as he reported them, and his full outputs are in the `weka/` folder. To explain the differences, we repeated the 10-fold cross-validation in Python twice: with our TF-IDF, and with word features set up like WEKA's defaults (a word only counts as present or absent; no TF-IDF weighting, no length normalisation).

| Python model | WEKA model | WEKA accuracy (%) | WEKA weighted F (%) | Python, WEKA-style words (%) | Python, TF-IDF (%) |
|--------------------------|----------------------|--------:|--------:|-----------:|-----------:|
| Baseline (DummyClassifier) | ZeroR | 9.09 | n/a | 9.1 ± 0.0 | 9.1 ± 0.0 |
| Naive Bayes (MultinomialNB) | NaiveBayesMultinomial | 97.96 | 97.9 | 98.6 ± 0.8 | 98.6 ± 0.6 |
| Decision Tree (DecisionTreeClassifier) | J48 | 95.9 | 95.9 | 95.3 ± 1.2 | 94.6 ± 1.8 |
| Random Forest (RandomForestClassifier) | RandomForest | 98.09 | 98.1 | 98.5 ± 0.6 | 98.4 ± 0.7 |
| KNN, K=5 (KNeighborsClassifier) | IBk | 92.32 | 92.3 | 93.5 ± 1.7 | 97.5 ± 0.6 |

**Why the numbers differ**

1. **The way of testing.** WEKA's numbers come from 10-fold cross-validation, our first table from one test set. Compared with the same method, the results are very close.
2. **Turning text into numbers.** WEKA's default only records whether a word is present; TF-IDF also weighs rare, telling words higher and makes short and long messages comparable. This matters most for KNN (IBk), which measures the distance between messages: with WEKA-style words, Python's KNN drops to 93.5%, close to IBk's 92.3%, while with TF-IDF it reaches 97.5%. The gap comes from the preprocessing, not from the tool.
3. **Slightly different algorithms.** WEKA's J48 prunes its tree (removes branches that do not help), while scikit-learn's DecisionTreeClassifier grows the full tree, so J48 does a little better. WEKA's RandomForest also has different default settings.

**Naive Bayes or Random Forest?** WEKA put Random Forest 0.13 points ahead (about 3 messages in 2,200); Python's cross-validation puts Naive Bayes 0.2 points ahead. Both differences are smaller than the normal spread between folds (about ± 0.6), so the two tools agree: **Naive Bayes and Random Forest are equally accurate on this data.** The choice between them therefore rests on speed and explainability (section 8).

## 7. Interpretation

- **All real models beat the baseline by far.** Naive Bayes, Random Forest and KNN reach 98–99.5%; the Decision Tree 94%.
- **Why alike categories get confused.** Mistakes happen where categories share words. *Cancel* appears in CANCEL, ACCOUNT, SUBSCRIPTION and ORDER; *update* and *address* in SHIPPING and ACCOUNT; *order* in ORDER and DELIVERY. The two Naive Bayes mistakes: *"I don't know how I can inform of problems with sign-up"* (ACCOUNT → PAYMENT, because *inform of problems* is typical for payment issues) and *"how to update my personal info"* (ACCOUNT → SHIPPING, because of *update*). The Decision Tree sends delivery questions such as *"when my order is going to arrive"* to ORDER.
- **What a misrouted message costs.** The customer waits while the wrong team reads and forwards the message; for a refund or payment problem this can mean a second complaint, a lost sale or a cancelled contract, and staff time is spent twice. That is why messages the model is unsure about go to a person.
- **Why real results will be lower.** The data is balanced, each message has one topic, placeholders give easy clues, and the phrasing is repetitive. Replacing placeholders with real details already lowers accuracy (Decision Tree 100% → 81%, KNN → 86%). Real inboxes are unbalanced, mix several topics in one message, and use other languages and company-specific terms. The 99% is an upper limit; the model must be retrained and tested on the company's own messages before going live.
- **Confidence.** On the test set the model's median confidence is 80%. On four freely written new messages it chose sensible categories but with only 25–55% confidence. With a 50% threshold, about 91% of test messages would be routed automatically and the rest would go to a person.

## 8. Chosen model

**Naive Bayes (MultinomialNB) with word TF-IDF.**

- **Accuracy:** the most accurate model in 10-fold cross-validation (98.6%), level with Random Forest (98.4%) within the normal spread, and only 2 mistakes in 440 on the untouched test set (99.5%). WEKA confirms that the two models are equally accurate.
- **Speed:** trains and predicts in a fraction of a second; Random Forest is many times slower, and KNN compares every new message with all stored ones.
- **Explainability:** for each category we can list the words that drive the decision, so staff can understand why a message was routed.
- **Robustness:** hardly affected by extra typos, and loses the least when placeholders are replaced by real details.

Random Forest (RandomForestClassifier) with character n-grams is a close alternative if real messages contain many more typos, but it is slower and harder to explain.

## 9. Most important words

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

![Most important words for four categories](../../outputs/top_words_naive_bayes.png)

These are the words a human agent would look for. *Number* in the ORDER list comes from the `{{Order Number}}` placeholder, which confirms the placeholder clue described above.

## 10. Ethics

**Privacy.** While the sample dataset includes anonymised messages, real support messages contain sensitive personal data such as names, addresses and order details. To protect customer privacy, one could consider anonymising messages when being analysed. Attaching an id to each customer and message would allow for the anonymised message to remain linked to the customer, allowing for them to be contacted regarding their query should it prove appropriate to do so.

**Fairness.** Fairness is another concern, as messages from customers who do not use standardised language are more likely to be incorrectly routed. To address this concern, the model could build a reference dataset of common colloquialisms and misspellings. This could then be used to normalise language in messages prior to analysis.

**Transparency.** In terms of transparency, customers should be informed that they are dealing with an automated system, and they should always be given the option to contact a human. This is especially the case for complaints, which may contain angry or abusive language, which will require careful and respectful handling.

**Legal: GDPR and the EU AI Act.** Support messages contain personal data, so the GDPR applies. They may only be used to handle the customer's request (purpose limitation), only what is needed should be kept (data minimisation), and messages and training copies need a fixed deletion period. Routing a message is not a decision with legal or similarly significant effects on the customer (Article 22 GDPR), and it stays that way only if decisions such as refunds, complaints or account closures are still made by people. Since 2 August 2026, Article 50 of the EU AI Act requires that people are told when they interact directly with an AI system; in our design this applies to the chatbot answers, not to the routing in the background. Mitigations: a data protection check before launch together with the data protection officer, anonymised messages for training (as proposed above), a fixed deletion period, a clear notice such as "You are chatting with an automated assistant", and a privacy notice that explains the automated routing.

**Customer experience.** Automation should make service faster without making customers feel handled by a machine. The risks are a customer stuck in a loop with a chatbot that cannot help, a standard automatic reply to an emotional complaint, and a message waiting in the wrong queue without the customer knowing. Mitigations: a visible "talk to a person" option at every step; automatic answers only for simple factual questions (for example INVOICE or SUBSCRIPTION), never for complaints; a confirmation of receipt with the expected response time; and measuring customer outcomes, not only model accuracy: time to first reply, how often a message has to be passed on, repeat contacts, and customer satisfaction (CSAT) after the case is closed.

**Effect on staff.** The work of support agents shifts from sorting messages to solving problems. This can make the job more meaningful, but it can also create fear of being replaced. There is also a risk that agents accept the model's label without reading the message (automation bias). Mitigations: involve agents in setting up and testing the system, because they know which messages are hard; show the model's confidence next to every label, so that unsure cases are read carefully; train staff on what the model can and cannot do, using case studies of real misrouted messages (such as *"how to update my personal info"*, which the model sent to SHIPPING instead of ACCOUNT); and communicate clearly that the model replaces the sorting, not the people.

## 11. Creative ideas

**Automatic answers to simple questions.** Improvements on the model might include developing an automated parsing system that will answer simple, known questions (e.g. account status or details) automatically.

**Identifying urgent cases.** An analytical model for identifying urgent cases, be they potential complaints or emergency situations, would allow for those cases to be prioritised.

**Multiple languages.** Another potential improvement would be to diversify the model's training data and analytical framework by including messages and input in multiple languages.

**Top-3 suggestions for the human agent.** When the model is unsure, the agent sees its three most likely categories with their confidence and picks one with a single click instead of reading and sorting from scratch. On our test set, 41 of 440 messages (9%) are below 50% confidence, and for every test message the correct category is among the model's top three.

**Learning from agents' corrections.** Every correction an agent makes (a message moved to another category) is saved as a new labelled example, and the model is retrained every month on the company's real messages. The new model replaces the old one only if it scores at least as well on a fixed check set. This tackles the main limitation of this project: the synthetic data gives an upper limit, and real messages will look different.

**A pilot alongside staff before going live.** For about four weeks the model predicts in the background while staff keep routing by hand. The team then compares the model's categories with the staff's, the share of messages that had to be passed on to another team, and the time to the first reply. The system goes live only when the agreement reaches a level the support managers have set in advance.

**Messages with several topics.** Real customers often write about more than one thing, for example *"my order is late and I want a refund"*. Instead of one category, the model can assign every category above a confidence level (multi-label classification) and send the message to both teams, or create one linked case per topic, so that no part of the request is lost.

**A concrete urgency flag.** Cormac's idea of identifying urgent cases can start simply: flag messages that contain swear words (124 messages in our dataset), complaints (FEEDBACK) and money problems (REFUND, PAYMENT), and put them in a priority queue handled by experienced staff. The flag rules are reviewed regularly with the support team.

## 12. Contributions

| Group member | Main responsibilities | Evidence (sections, commits, files) | Contribution (%) |
|---|---|---|---:|
| Cormac | WEKA analysis of the five models (10-fold cross-validation), introduction, ethics, creative ideas | Sections 6, 10, 11; `weka/` folder |  |
| Oleksandra | Python analysis (notebook, five models, two ways of testing, robustness checks, Python vs WEKA check), GitHub repository, report; ethics additions (GDPR and EU AI Act, customer experience, effect on staff) and five creative ideas (top-3 suggestions, learning from corrections, pilot alongside staff, messages with several topics, urgency flag) | Sections 1–9, 10, 11; `notebook/routing.ipynb`, `outputs/`, `report/` |  |
| **Total** |  |  | **100** |

## 13. Dataset credit

Bitext Innovations. (2024). *Bitext Customer Service Tagged Training Dataset for LLM-based Virtual Assistants* [Dataset]. Hugging Face. https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset (licence CDLA-Sharing-1.0).

## Appendix: confusion matrices

![Baseline (DummyClassifier)](../../outputs/cm_dummy_baseline.png) ![Naive Bayes (MultinomialNB)](../../outputs/cm_multinomial_naive_bayes.png)

![Decision Tree (DecisionTreeClassifier)](../../outputs/cm_decision_tree.png) ![Random Forest (RandomForestClassifier)](../../outputs/cm_random_forest.png)

![KNN, K=5 (KNeighborsClassifier)](../../outputs/cm_knn_k_5.png)
