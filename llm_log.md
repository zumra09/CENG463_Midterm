# LLM Usage Log – CENG 463 Take-Home Midterm

Tool: Claude (Anthropic), claude.ai web interface
Permitted use (per exam rules): coding, debugging, environment setup only.
Not used for: generating results, interpreting results, or writing the report's scientific content.

---

## Log

### 2026-11-25 – Planning
- **Purpose:** project planning
- **Prompt (summary):** Asked for a step-by-step work plan based on the exam document, with a split of what may be done with LLM help versus what I must do myself.
- **What I used:** task breakdown into stages (Etap 0–6)
- **My modifications:** chose datasets and time allocation myself

### 2026-11-28 – Etap 0 (setup)
- **Purpose:** environment setup
- **Prompt (summary):** Asked for project folder structure, virtual environment commands, and a template for this log file.
- **What I used:** folder layout, pip/venv commands, this log template
- **My modifications:** After creating the folders, I first set up the virtual environment; I deactivated Anaconda's base environment and then installed my libraries. I wrote the libraries to a file with requirements.txt, and then ran the necessary tests, so I verified the setup by testing it.

### 2026-11-28 – Q1a (data loading)
- **Purpose:** coding
- **Prompt (summary):** Asked for code to load the Adult dataset from OpenML, convert "?" to NaN, save a raw copy, and print shape/types/first rows.
- **What I used:** The data-loading code as given.
- **My modifications:** After getting the code from the AI, I ran it, interpreted the output and took notes.

### 2026-11-28 – Q1a (dataset audit + hypothesis verification code)
- **Purpose:** coding
- **Prompt (summary):** Asked for code to build an audit table (missing values, duplicates, class distribution, numeric summary) and to verify my hypotheses about missingness overlap, capped values and education/education-num mapping.
- **What I used:** I used the code as it was; I only took the audit and hypothesis-check parts. I also used the concept explanations given by the AI; they helped me with my interpretation.
- **My modifications:** I ran the code and examined the output myself; I had also formed the hypotheses beforehand myself, and I made all the decisions myself by interpreting the results. I checked the correctness of my decisions with the AI and corrected the places where I had made mistakes.

### 2026-11-28 – Q1b (split + stratified-vs-random comparison code)
- **Purpose:** coding
- **Prompt (summary):** Asked for code to create a fixed stratified train/validation/test split, save the split indices, and compare stratified vs. random sampling by measuring class-proportion deviation over 100 seeds at three sample sizes, with a boxplot.
- **What I used:** I used Claude to write the code.
- **My modifications:** After having the code written, I interpreted the table and the plot myself. I had Claude check the correctness of my interpretation so that I could correct my mistakes, and afterwards I corrected the places where I was wrong.

### 2026-11-28 – Q1c (preprocessing module + leakage check code)
- **Purpose:** coding
- **Prompt (summary):** Asked for a shared preprocessing module (data loading from the fixed split, ColumnTransformer with median imputation, scaling, log1p for skewed features, "Unknown" imputation and one-hot encoding for categoricals) implementing my preprocessing decisions, plus a test cell checking that scaling statistics come only from training data and that unseen categories are handled.
- **What I used:** I used preprocessing.py and the test cell, but the decisions implemented in the code are mine.
- **My modifications:** After having the code written and getting the output, I interpreted the output myself.

### 2026-11-28 – Q1c (concept clarification)
- **Purpose:** concept clarification
- **Prompt (summary):** Asked for explanations of how scaling, log transform, one-hot encoding, imputation and education encoding affect Logistic Regression, Naive Bayes, k-NN and tree-based models.
- **What I used:** I used Claude to learn the points I did not know.
- **My modifications:** Some of my first answers were wrong; I learned these, and then I filled in the table myself.
### 2026-11-28 / 2026-12-02 – Q1d (leakage demonstration)
- **Purpose:** coding, debugging, concept clarification
- **Prompt (summary):** Asked for code comparing valid pipelines with two deliberately invalid procedures (preprocessing + feature selection fitted on all rows before CV; a target-derived group-mean feature), evaluated with 5-fold CV and on the validation set. Asked for help fixing a TypeError in the group-key function. Asked for feedback on my written interpretation of the results.
- **What I used:**  I used experiement code, error correction and I give may answer and that say this correct and not correct and give me feedback.
- **My modifications:** I answe all question but I don^t know some things, and learn with AI usage after that I write my answers without AI just it give me feedback for write the correct answers
### 2026-12-02 – Q1e (protocol diagram + failure modes)
- **Purpose:** coding, concept clarification
- **Prompt (summary):** Asked for matplotlib code to draw the experimental-protocol diagram based on my split and preprocessing decisions, and for feedback on the failure modes I wrote.
- **What I used:** ı draw diagram with code and using claude. I learn every term because for the write corrct answers
- **My modifications:** I control the diagram and choose failure mode after that write the answers without using AI just AI check my answers.
### 2026-12-02 – Q2a–b (model training + tuning code, concept clarification)
- **Purpose:** coding, concept clarification
- **Prompt (summary):** Asked for code to tune Dummy, Logistic Regression, Naive Bayes (Gaussian vs. Bernoulli representation) and k-NN with the same 5-fold stratified CV protocol and Macro-F1 as selection metric, saving all CV results and best models. Asked for explanations of the role of the majority-class baseline and why Gaussian NB struggles with one-hot features.
- **What I used:** grid search code, dummy baseline and nb variant explains.
- **My modifications:** ı approved the selewction metric by looking at Q1 and write answers.
### 2026-12-03 – Q2b (concept clarification + feedback on my notes)
- **Purpose:** concept clarification
- **Prompt (summary):** Asked for explanations of the tuning protocol (grid search, stratified CV, selection metric), how to judge a score difference against the CV standard deviation, how k and neighbor weighting affect k-NN, and the precision/recall trade-off of class_weight="balanced". Asked for feedback on my written answers.
- **What I used:** I learned the explanation of concepts
- **My modifications:** I write all queastion but using AI becaus of checking for the true answers
### 2026-12-03 – Q2c (evaluation code + concept clarification)
- **Purpose:** coding, concept clarification
- **Prompt (summary):** Asked for code to evaluate the tuned models once on the validation set (accuracy, Macro-F1, per-class precision/recall/F1, confusion matrices, ROC-AUC, PR-AUC with curves). Asked for explanations of how to read confusion matrices, the difference between ROC-AUC and PR-AUC under class imbalance, and threshold-dependent vs. threshold-independent metrics. Answered guided multiple-choice questions and received feedback on my notes.
- **What I used:** I have the recieved the evaluation code an the concept explanations.
- **My modifications:** I choose the which metric we can more useful and I write all queastion but using AI becaus of checking for the true answers and capital loss is 0 for all of that, so we can say all person like each other .
### 2026-12-03 – Q2d–e (imbalance intervention + error analysis)
- **Purpose:** coding, concept clarification
- **Prompt (summary):** Asked for code for a class_weight intervention on Logistic Regression and for saving the most confident misclassified validation examples; asked for guided questions on interpreting them.
- **What I used:** The Q2d/Q2e code and the guided questions.
- **My modifications:** I answered the questions, inspected the 30 misclassified examples, defined the error profiles and wrote the improvement suggestions myself. The AI only pointed out conceptual errors.

### 2026-12-07 – Q2e (translation)
- **Purpose:** translation (permitted by the instructor)
- **Prompt (summary):** Asked to translate only the Turkish words in my Q2e notes.
- **What I used:** English equivalents of four terms.
- **My modifications:** None; the rest of the text is my own.
### 2026-12-07 – Q3 (regression code)
- **Purpose:** coding, debugging
- **Prompt (summary):** I asked for code for Q3: data audit and split for California Housing, complexity curves (tree depth and polynomial degree), Ridge and Lasso tuning with CV, model comparison on validation, residual plots, and a one-time final test cell. I also asked for help when the notebook could not find config.py (the notebook was in the wrong folder).
- **What I used:** The Q3 code (5 cells) and the fix for the folder problem.
- **My modifications:** I chose the dataset (California Housing) myself. I ran all cells and checked the outputs. I ran the final test cell only once, after all my choices were frozen.

### 2026-12-07 – Q3 (concept clarification + notes)
- **Purpose:** concept clarification, translation (permitted by the instructor)
- **Prompt (summary):** I asked for explanations and guided questions about the Q3 results
- **What I used:** The explanations 
- **My modifications:** I answered the questions myself and corrected my wrong answers. I wrote my notes again with my own sentences.
### 2026-12-07 – Q4 (tree models code)
- **Purpose:** coding, debugging
- **Prompt (summary):** I asked for code to tune Decision Tree, Random Forest, AdaBoost and Gradient Boosting with the same protocol as Q2, and for the analyses in Q4b–e (small tree, train vs. CV, tree correlation, boosting curves, timing, feature importance). I also asked for a fix when "max_depth = None" disappeared from the tables.
- **What I used:** The Q4 code (5 cells) and the fix.
- **My modifications:** I ran all cells and checked the outputs.

### 2026-12-07 – Q4 (concept clarification + notes)
- **Purpose:** concept clarification, translation (permitted by the instructor)
- **Prompt (summary):** I asked for explanations and guided questions about the Q4 results.
- **What I used:** The explanations .
- **My modifications:** I learned corrected my wrong ones, and wrote my notes myself with my own sentences.
### 2026-12-07 / 2026-12-08 – Q5 (model selection code)
- **Purpose:** coding
- **Prompt (summary):** I asked for code for Q5: CV comparison of six candidates on the same folds, a robustness test with missing values, a paired bootstrap CI, a multi-criteria table with sensitivity analysis, and a one-time final test that first saves the frozen configuration.
- **What I used:** The Q5 code (5 cells).
- **My modifications:** I ran all cells and checked the outputs. I ran the final test cell only once, after the selection rule was frozen.

### 2026-12-08 – Q5 (decisions, concept clarification + notes)
- **Purpose:** concept clarification
- **Prompt (summary):** I asked for explanations and guided questions about the Q5 results. For Q5d, the AI gave me a scoring scale and options; I chose the scenario (B: marketing), the weights (balanced option) and the interpretability/complexity scores myself.
- **What I used:** The explanations and the options.
- **My modifications:** I made all Q5d decisions myself, answered the questions, corrected my wrong answers and chose which limitations to report.

### 2026-12-07 / 2026-12-08 – Report (LaTeX template)
- **Purpose:** coding / formatting
- **Prompt (summary):** I asked for a LaTeX report template and a script that converts my result tables to LaTeX and copies the figures. I also asked to put my notes and my log into the template without changing my text.
- **What I used:** The template, the script and the conversion of my notes to LaTeX format.
- **My modifications:** The report text comes from my notes; I edit the final report in Overleaf myself.