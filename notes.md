# Notes 
## Datasets

### Classification (Q1, Q2, Q4, Q5)
- **Dataset:** Adult Income
- **Source:** https://www.openml.org/d/1590
- **Why I chose it:** When I compared Adult Income and Telco Churn, I chose Adult Income because it is easy to load, and its rich content is an advantage for me. A larger dataset also gives more stable results, so I chose it.

#### First look
- **Rows / features:** 48,842 rows; 14 features + 1 target column *(filled in from the output)*
- **Numeric columns (6):** age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week
- **Categorical columns (8):** workclass, education, marital-status, occupation, relationship, race, sex, native-country
- **Target and its values:** `class` — `<=50K` / `>50K`
- **Things I noticed:**
  - **Row 4:** As an example, I examined its columns carefully, looked at the value in each column and tried to understand its meaning. 
  - **capital-gain / capital-loss:** In the first 5 rows, capital-loss was zero for all of them and capital-gain was zero for most of them.
  - **education vs education-num:** Again in the first 5 rows, rows with the same education name had the same education-num.
  - **fnlwgt:** Short for "final weight"; it means how many people in the population this row represents. I think this column is unnecessary, because a person's weight in the population does not say anything about that person's income.

#### Audit findings
- Three columns have missing values, and all three are categorical. This made me wonder whether the missing values belong to the same people; if so, maybe these people are not working (to verify). The absence of missing values in numeric columns does not negatively affect the imputer decisions. 
- **Duplicates:** 52 rows are exact copies of another row. They could be the same person or different people; since the proportion is very small, I do not think it is necessary to delete them. `[NOTE: also mention the leakage risk you are accepting]`
- A model that predicts "<=50K" for everyone gets a high accuracy of 76%. This confirms that the data is imbalanced, and models will especially struggle with the >50K class. `[NOTE: call it the majority-class (dummy) baseline]`
- Some values in some columns look as if they were capped at an upper limit, so they may not be realistic. There are examples of this in capital-gain (max), hours-per-week and age.
- capital-gain and capital-loss are still mostly zero; the few large values can cause errors in models such as kNN. `[NOTE: add why — large values dominate the distance]`
- education and education-num match whenever the name is the same, so one of them can be dropped because they express the same thing. For Logistic Regression the text-based `education` seems more sensible, while for kNN the numeric `education-num` seems more sensible.

**H1 – Missing values:** All 2,799 people with missing workclass also have missing occupation. occupation has 10 additional missing values, and these 10 people have workclass = Never-worked. For these 10 people, occupation is not "lost" but structurally empty: someone who has never worked cannot have an occupation. For the remaining 2,799 people, both columns are missing together. This indicates that the missingness is not random (it carries a pattern). I keep missing values as a separate "Unknown" category; this way I preserve the information. 

**H2 – Extreme values:** Many values are concentrated at an upper limit. I apply a transformation to capital-gain, because values capped at 99,999 `[fixed: was 9999]` do not give a realistic distribution. Tree-based models are not affected much by this; distance-based (kNN) and coefficient-based (Logistic Regression) models, however, are affected.

**H3 – education vs education-num:** We verified the one-to-one mapping.

#### Split (Q1b)
- Partition sizes: train 31,258, validation 7,815 and test 9,769; the positive rate is 23.93% in all three. `[fixed: "partition"]`
- A model cannot obtain the same score on a test set whose positive-class rate is 7% and on one whose rate is 40%. `[fixed: was "confidence rate"]`
- For n = 200 with random sampling, the mean deviation is 5.25 pp and the worst case is 16.5 pp. Because it can deviate much more than the average, we cannot trust it. `[NOTE: unclear — state concretely why a test set with a 7%–40% positive rate makes the score unreliable]`
- On the full dataset, the mean deviation of random sampling is small, so we can trust it. Stratified sampling gives a very small deviation (0.005 pp), and it is not costly because it adds no extra complexity.
- **Why stratified is not zero:** 20% of 200 people is a 40-person test set; 40 × 0.2393 = 9.57 people. Since I cannot put 9.57 positive people in the test set, the deviation cannot be zero.
- **When random splitting fails:** if the data has a temporal order, if there are multiple rows from the same person, or if a class is very small, the split is not reliable. In Adult, among these cases, there are duplicates, so it is not reliable. `[NOTE: this contradicts your duplicate decision above (different people, keep them) — make the two consistent, and add one word of "why" for each case]`

#### Pipeline check (Q1c)
`load_splits` works correctly, and train and validation have the same number of columns, so it is correct. In train, the mean is 0 and the std is exactly 1; in validation, they are close to 0 and 1 but not exact, so the scaler learned its statistics only from train. An "Unknown" category was created in all three columns: workclass, occupation, native-country. For "Atlantis", the sum of the native-country columns is 0.0, so an unseen category does not cause an error. The validation result shows that there is no leakage, i.e. the pipeline learned only from train.

#### Preprocessing relevance (Q1c)

| Transformation | Logistic Regression | Naive Bayes | k-NN | Trees / ensembles |
|---|---|---|---|---|
| **Scaling** | Important – the regularization penalty treats all coefficients equally only if features are on similar scales; also helps solver convergence | Not important – each feature is modeled separately on its own scale | Required – distances are dominated by large-scale features | Unnecessary – splits depend only on the order of values |
| **log1p on capital-gain/loss** | Helpful – a few extreme values no longer pull the coefficient | † Partly helpful – makes the distribution less skewed for Gaussian NB, but a mostly-zero feature is still not normal; not relevant for Bernoulli NB (features are binned) | Helpful – reduces the influence of extreme values on distances | No change – a monotonic transform keeps the order of values |
| **One-hot encoding** | Required – the model cannot use text values | † Depends on the variant – Gaussian NB needs numeric input; Bernoulli NB uses the 0/1 one-hot columns directly; Categorical NB would only need integer codes | Required – distances cannot be computed on text | † Required in scikit-learn – trees need numeric input (one-hot or ordinal codes) |
| **Imputation** | Required – missing categorical values must be filled before encoding | Required – same reason | Required – same reason | Required – same reason (in this pipeline the missing values are categorical text) |
| **education: num vs cat** | cat – more flexible, each level gets its own coefficient (but in Q2b there was no meaningful difference: 0.7731 vs 0.7719) | † Depends on the variant – Gaussian: num; Bernoulli: binned num or one-hot cat | num – keeps the order with one dimension instead of 16 | num – a single threshold split can separate low and high levels |
#### Leakage demo (Q1d)
 pear -1: feature - selection leakage:train have 31 thoushand row, and every time 6 thousand fold so held-out fold only slightly affect the result because of does not change the scaler mean and std with 6 thousnand fold. This choosen features did not be change because this fetures are strong. İf we have just few rows that cause of the high leak and many noise features, spurious collection show that. this result expect is low effect size, although invalid cannot be accepted because of we cannot know the result before the experiment.
 pear2: target- derived feature leakage:
 cv is better shows the invalid because features exactly same (>50k) features in leak features and if the person is only the one person in her group ratio is equal to 1, so model learn to person's label features. this model now overfits to the leaked feature so validation is bad because validation is don't know a person's label so model learn high trust this feature and if validation now has not this features, model cannot be the cannot function properly. cv and validation nat be in the same way( +4,6 and -2,7), so we cannot trust the apperant improvement.

 #### Failure modes (Q1e)

**Failure mode 1: Duplicate across splits**
- What happens: if same row in train and test, the model can be see the values in train and connot be the true value for the test result because model memorized.
- Why it invalidates results: score must be high because of score optimistic estimate. the test score overestimates generilization

**Failure mode 2: feature selection**
- What happens: if the feature selection and pre-processing is fit in all rows before the cv , held out fold affect the result and that held out affect the featurest and scalar statistics
- Why it invalidates results:CV score is optimistically biased because of the this leak, held- out fold

**Failure mode 3: wrong metric imbalanced data**
- What happens: if we just select the model with only accuracy  that is cannot be show the minority class. becuse the model has %76 accuracy without learn any information. and we just chosing the just with accuracy, if a model is bad can be seeing better because of that. Macrı-f1, recall of the minority class shows that
- Why it invalidates results: that can be dependent for every validation. a bad model can look better so that can be chosing.
## Q2 – Classification

#### Q2a – Models
-  I choose Dummy, Logistic regression , naive bayes, k-nn for the train dummy cannot be learn anything and its a reference model but dummy cannot give a high score (macro f1-0,43) , dummy's accuracy high(0,76) but we cannot not only control accuracy , and we need macro -f1. majority class has high accuracy and that is the best basic and deceptive references becsause that cannot learn anything and score high. table values shows that.
I try gaussian NB and Bernoulli nb and best cv result in Bernoulli NB because every question yes and no binary, every category one hot and tune is alpha and number of bins and gaussian gives assumes a normal distribution for every features so we cannot be the best choice, Var_smoothing add a small value every variance so the needle is widening an tables  so prevents near-zero variances shows like this mechanism
#### Q2b – Hyperparameter tuning
data just train set for this model we cannot use validation and test at first step and we using 5- fold stratified cross validation we can shuffle it randomly and seed = 42, every trial the train can be divide 5 blocks.preprocessing is fitted only during the training phase for each fold. and we using 4 for the train and one of that for the test. we do that five times and give us averages this values. high average gives macro f1 select the win. And this methods name grid nsearch.
this two models has nearly each other and that can be cause of noise, this experiement shows us no meaningful difference result was observed.
knn find neighborhood and that is using that. if the distance, that is weight of near neighboords just like small k and so that is a bad version because of that. uniform gives every neighbouhood exactly same weight and if at the boundary of the grid we cannot know which one is good. we can notes like limtation. And k is increasing, score increasing beacuse of variance decreasing.
balanced gives higher weight to minority class so the model said more people are ">50K" and so recall increasing precision is decreasig, so the F1 of both classes can decrase. Macro F1 is lowe now and loss is higher than winning. because balanced gives high panalty  to minority class 
"To VERİFY İN Q2d"
#### Q2c – Metrics
we can must use dummy result for the which metric is using at most. we can look the all values and the best dummy at the accurac and accurucy is the not trustworth this metric because actually that is not learning anything and we can choose ranking ability across all threshold so choosing pr auc for the best result.macro f1 is selection metric and pr auc most informative complementary metric. nb is more often than lb and if we can use nb we can found more recall but all founding (>50K) person cannot be truely in (>50K). we using this model if the most important thing found the (>50k) person.LR and KNN are near to each other because cv scores difference is small and cv std is larger than the score difference. just like each other in pratic but differences cause of noisy's. Cv and validation near to each other, cv guesses same at new validation so model is not overfit in cv.
#### Q2d – Class imbalance intervention
we clearly see balanced recall increasin and precision decreasing so Q2b answer is correct bun in Q2b we also said F1 is decreasing for (>50K) class, and that values say that this is wrong because of increased. so MacroF1 decreasing because oh (<=50K). Accuracy(this accuracy 0.847 although we cannot found (>50K) person %41) hides the failure on the minority class. And obviously we cannot say which model is the best because that is dependent the situations . We can say is the most importan things is found (>50k) person and select model balanced  for this situation other hands if we say the most important things is avoiding false alarms select the model none for this situation.
#### Q2e – Error analysis
for the maital status all of that exactly same foe the 3-16 line and this status is Married-civ-spouse and relationships's just have two options husband and wife. Education is so high for all persons in this lines and occopution usually same exec- managarical. in line 17-31 marital - status usually never married or divorce and relationship unmarried also education is lower than first 16 lines. capital gain and capital loss are 0 for all lines in 17-31. first 16 line p_gt50k is hig but in 17-31 that is zero because neighboourhod 0 for (>50K) this persons. maybe we can look at the occupation and education for the salaries but that is not exactly gives true salary. in this validation the most important things married stattus education an occupation for the model. and obviously can see for capital gain is zoro for all persons so model can be wrong chose because of that and we can change the decision threshold for the capital gain because better model and also select tree model for the better selection because and gives us better solution than knn or lr because they are cannot feature combination.
## Q3 – Regression (California Housing)

#### Q3a – Audit and split
#### Q3a – Audit and split
a1- 5,00001 is a highest value so we can say 8 for an region but we must say 5 because of highest value so we cannat found true model error because of that, we don^t know real value
a2- that is a crowded institution
a3- linear models are affected more by extreme values because linear models multiply the value by the coefficient
a4- there are no missing values, but we use the scaler inside the pipeline because the penalty of Ridge and Lasso treats the coefficients equally only if the features are on the same scale (as in Q1c)
a5- we did not use stratify because the target is a continuous number, stratify is for classes
#### Q3b – Models
b1- I trained Dummy (mean), OLS, Ridge, Lasso, Decision Tree and Random Forest. Decision Tree and Random Forest are the non-linear models.
b2- R² shows how much better the model is than the strategy "predict the mean for everyone". Dummy does exactly this, so its R² is ≈ 0 (−0.0005).
b3- OLS, Ridge and Lasso gave almost the same result (R² = 0.61, RMSE ≈ $73,390 for all three). Because the number of rows (13,209) is much bigger than the number of features (8), the variance of OLS is already low, so regularization has nothing to fix.
b4- Random Forest is much better than the linear models (R² = 0.80 vs 0.61, MAE ≈ $34,000 vs ≈ $54,000), because the relationships are non-linear and there are interactions; trees can split the data region by region (e.g., Latitude/Longitude).
b5- The Random Forest hyperparameters were not tuned (200 trees, min_samples_leaf = 2). Q3 does not ask for tree tuning; the goal is a comparison with a non-linear model. Tree tuning was done in Q4. This is noted as a limitation.
#### Q3c – Complexity curves (bias–variance)
c1- At depth 1–4, both the train and validation errors are high and close to each other (depth 1: train RMSE 0.95, val RMSE 0.97). The model is too simple and cannot even learn the training set, so this is underfitting (high bias).
c2- After depth 9, the train error keeps decreasing (0.51 → 0.07) but the validation error increases (0.657 → 0.75), and the gap between them grows. The model learns details and noise that are specific to the training set, so this is overfitting (high variance).
c3- At depth 20, the train RMSE is 0.07 (almost zero), but the validation RMSE is 0.75. The model memorizes the training set instead of generalizing.
c4- For polynomial regression, at degree 3 the validation RMSE jumps to 1,463 (and to 8,393 at degree 4) while the train error keeps decreasing (0.580 → 0.552). This is extreme overfitting: the model fits the extreme values in the training data and produces extreme predictions for values it has not seen (extrapolation).
c5- The best depth (9) was selected on the validation set. The exam allows this, but it makes the validation score slightly optimistic, so I note it as a limitation.
Overall: the left side of the tree curve (depth 1–4) is underfitting, the right side (after depth 9) is overfitting, and depth 9 is the best balance between bias and variance.
#### Q3d – Ridge vs. Lasso
d1- Regularization did not improve OLS. With 13,209 rows and only 8 features, the variance of OLS is already low, so there is nothing to fix. CV therefore chose very small alphas (Ridge 4.18, Lasso 0.00067), and all three models have the same CV RMSE (0.7179). In the CV curve, the error increases when alpha gets larger: too much regularization makes the model too simple (underfitting). Regularization only helps when there is a variance problem.
d2- Ridge shrinks the coefficients (shrinkage) but does not set them to zero. Lasso sets some of them exactly to zero (sparsity), so it performs feature selection. With strong Lasso (alpha = 0.1), 5 of the 8 coefficients are exactly zero.
d3- AveRooms (−0.27) and AveBedrms (+0.30) have opposite signs. This does not mean "more rooms → lower price". The two variables are highly correlated (r = 0.85), so the model balances the effect of one with the other; together they carry the "bedrooms / rooms ratio" information. They should not be interpreted one by one.
d4- With correlated variables, the coefficients are unstable: a small change in the data can change them a lot.
d5- Strong Lasso removed redundant information: it set both AveRooms and AveBedrms to zero, and also Longitude. It kept Latitude with a very small value (−0.01).
d6- The last variable that Lasso keeps is MedInc (0.71). This is consistent with Q3a, where MedInc has the strongest correlation with the target (0.69).
#### Q3e – Metrics and residuals
e1- RMSE squares the errors, so it penalizes large errors more. For Random Forest, RMSE (0.525 ≈ $52,500) is clearly larger than MAE (0.343 ≈ $34,300), which shows that there are a few very large errors.
e2- On average, the model predicts the house value of a region with an error of about $34,000 (MAE), and it explains 80% of the variance (R² = 0.80). All values are in units of $100,000.
e3- The straight diagonal line with slope −1 in the residual plots comes from the regions whose true value is exactly 5 (residual = 5 − prediction). This is the trace of the upper cap at 5 found in Q3a.
e4- Lasso predicts values above 5 (up to 7), because a linear model does not know that the data has an upper limit and extends the line without limit. Random Forest never predicts above 5, because the prediction of a tree is the mean of the training examples in its leaf, and since no training value is above 5, the mean cannot be above 5 either.
e5- The largest residuals (Random Forest) fall into three groups:
  (A) Capped target: 6 of the 10 largest residuals have a true value ≥ 4.75 but were predicted at 1.2–2.4. The true value may be even higher than 5, and the model cannot distinguish these most expensive regions.
  (B) Extreme values from Q3a: row 1914 (AveRooms = 141.9) and row 19006 (AveOccup = 1,243). These are institutions or regions with very few people; the model rarely saw such regions in training.
  (C) Cheap regions inside expensive areas: rows 15705 and 61 (San Francisco area, Latitude ≈ 37.8, Longitude ≈ −122.3) have a true value of 0.75–0.88 but were predicted at 3.5–4.2. The model learned that the area is generally expensive, but the data has no information to distinguish a cheap neighbourhood inside an expensive area.
e6- Improvement: add more detailed location information (e.g., distance from the region to the city centre or to the coast), so the model can separate neighbourhoods inside the same area.
**Final test evaluation (run once, after all Q3 choices were frozen):**
- The ranking did not change: Random Forest > Decision Tree > linear models > Dummy.
- Random Forest: test R² = 0.799 (validation 0.800), test MAE ≈ $33,400 (validation ≈ $34,300). The test score is almost the same as the validation score, so the validation estimate was reliable and the model generalizes well to new regions.
- Decision Tree: test R² = 0.652 (validation 0.687). The drop is larger because its depth (9) was selected on the validation set, so the validation score was slightly optimistic; the test set revealed this optimism (see limitation in c5).
- Linear models: test R² ≈ 0.577 (validation 0.610).
#### Q4a – Models and protocol
a1- The reference model is k-NN, the strongest non-tree classifier from Q2, selected by CV Macro-F1 (0.7822), not by validation.
a2- All tree models use the same protocol as Q2 (5-fold stratified CV on the training set, Macro-F1 as selection metric). Scaling and log1p are turned off for trees, because trees only ask "is the value above or below a threshold?"; these transformations do not change the order of values, so they do not change the result.
a3- All tree models beat k-NN in CV. Gradient Boosting has the highest CV Macro-F1 (0.8122) and also the lowest standard deviation (0.004), so it is both the best and the most stable model across folds.
a4- The best settings of AdaBoost and Gradient Boosting are at the edge of the grid (largest learning rate, most trees). This is noted as a limitation; the 500-tree curves in Q4d partly check it.
#### Q4b – Single decision tree
b1- Gini (best CV Macro-F1 0.7973) and entropy (0.7885) give very similar results; the difference between their grid averages (0.7738 vs 0.7722) is within the CV standard deviation (~0.01), so in practice they are equivalent.
b2- With max_depth = None, the train Macro-F1 is 0.971 but the CV Macro-F1 is 0.797. This big gap is overfitting: the tree memorizes the training set.
b3- In the best tree, the depth is unlimited, so the complexity is controlled by pruning (ccp_alpha = 0.0001: train 0.885, CV 0.797, the best CV score). With too much pruning (ccp_alpha = 0.001), both train and CV drop (0.777 / 0.773), which is underfitting. min_samples_leaf also reduces overfitting (train drops from 0.971 to 0.801), but it did not improve the CV score.
b4- The root split is marital-status = Married-civ-spouse. The model relies most on marital status; this is consistent with Q2e, where the errors were concentrated on people whose marital status was "different from what is expected" (married people earning <=50K, and unmarried people earning >50K).
b5- Three decision paths of the depth-3 tree:
Path A: not married → capital-gain ≤ 7,055 → education-num ≤ 12.5 → predicts <=50K.
  13,086 vs 311 people (97.7% <=50K); 42.9% of the training set.
  Is it sensible? Yes. This is a person with a single income source (no spouse income, no investment income) working in a job that does not require higher education, so this path is very pure.
Path B: not married → capital-gain > 7,055 → age > 20.5 → predicts >50K.
  8 vs 273 people (97.2% >50K).
  Is it sensible? Yes. A high capital gain (from selling stocks or property) is a sign of an already wealthy person, and the age limit separates very young people. However, the group is small (281 people, about 1% of the training set).
Path C: married → education-num > 11.5 → capital-gain ≤ 5,095 → predicts >50K.
  1,433 vs 2,635 people (64.8% >50K); 13% of the training set.
  Is it sensible? Partly. Being married and highly educated is related to high income, but about one third of this group still earns <=50K. This uncertainty is the source of the false-positive category in Q2e (married, highly educated, but <=50K).
  #### Q4c – Random Forest
c1- A single tree reaches ~0.76–0.77 validation Macro-F1, while the forest reaches ~0.80. Each tree is trained on a different bootstrap sample and makes different errors; when the predictions are averaged, these errors partly cancel out, so the variance decreases.
c2- With max_depth = None, the gap between train and CV is ~0.19 (train 0.971, CV ~0.78). Averaging the memorizing trees limited the damage of overfitting, but the gap is still large. Therefore limiting the depth (max_depth = 20, CV 0.794–0.796) gave the best result.
c3- Going from 100 to 300 trees changed almost nothing (e.g., 0.7956 vs 0.7957). After 100 trees the average is already stable; more trees reduce the variance only very little and only increase the training time.
c4- Unexpectedly, plain bagging (max_features = 1.0) gave the lowest tree correlation (0.680), not sqrt (0.688). However, the differences are very small (0.680–0.688).
c5- In this dataset a few features are very dominant (marital-status, capital-gain). Whatever subset of features is selected, the trees make similar splits, so random feature selection could not clearly reduce the correlation between trees.
c6- Despite c4, in all three settings the forest is ~0.03–0.04 better than a single tree. The variance reduction works independently of the small differences in tree correlation; the main gain comes from averaging (bagging).
#### Q4d – Boosting
d1- Bagging (Random Forest): the trees are independent and trained in parallel, and their predictions are averaged, so the variance decreases. Boosting: the trees are trained sequentially, and each new tree focuses on the errors of the previous ones, so the bias decreases.
d2- With a small learning rate (0.05 or 0.1), each tree contributes only a little, so more trees are needed to reach the same score (e.g., AdaBoost lr = 0.1: 0.694 at 100 trees, 0.764 at 500).
d3- Gradient Boosting with lr = 0.2: the validation score peaks at ~237 trees (0.821) and then stays flat, while the train score keeps increasing (0.843 at 500 trees). The gap (0.843 − 0.820 = 0.023) is the beginning of slight overfitting.
d4- In AdaBoost, train and validation scores are almost the same (lr = 1.0: 0.789 / 0.796), and both are lower than Gradient Boosting. AdaBoost does not overfit, but its base learners (depth-1 stumps) are very simple, so it cannot reach the level of Gradient Boosting (the bias is still somewhat high).
d5- Grid boundary check: for Gradient Boosting (lr = 0.2) the curve peaks at ~237 trees and then becomes flat (0.8212 best, 0.8201 at 300, 0.8198 at 500), so the 300 trees selected by CV are enough. For AdaBoost (lr = 1.0), the curve is still rising slightly at 500 trees, so this is noted as a limitation.
Note: the "best number of trees" in this analysis is read from the validation set. This is fine for analysis, but the final models use the settings selected by CV (300 trees).
#### Q4e – Comparison and feature importance
e1- k-NN is the fastest to train (0.06 s) but the slowest at prediction (0.41 s on validation). k-NN learns nothing during training; it only stores the data. At prediction time, it computes the distances from each new person to the whole training set ("lazy learner").
e2- Decision Tree and Random Forest reach almost the same validation Macro-F1 (0.803), but the Decision Tree trains about 35 times faster (0.23 s vs 8.1 s) and, as a single tree, it is interpretable. Gradient Boosting gives the best score (validation Macro-F1 0.820, accuracy 0.876), but a sequential chain of 300 trees is hard to interpret. If explanations are needed (e.g., a credit decision), the Decision Tree is preferred; if the highest performance is needed, Gradient Boosting is preferred. Random Forest gives no extra gain over the Decision Tree on this data.
e3- Built-in (impurity) importance and permutation importance on the validation set agree on the top three features for both models: marital-status, capital-gain, education-num. The advantage of permutation importance is that it measures the effect on the real prediction performance on unseen (validation) data. (fnlwgt and education have zero importance because the pipeline drops them.)
e4- Cases in which feature importance can be misleading:
  (1) Correlated features: relationship has a high built-in importance in Random Forest (0.104, 5th) but a low permutation importance (0.012, 8th). relationship (Husband/Wife) and marital-status (Married) carry almost the same information; when one is shuffled, the model takes the same information from the other, so its permutation importance is low.
  (2) Bias towards continuous features: age has a higher built-in importance (0.124, 4th) than permutation importance (0.030, 5th). Built-in importance is computed on the training data and favours continuous features with many possible split points, such as age.
  (3) Used but not useful: sex has a built-in importance > 0 in Random Forest (0.012) but a permutation importance ≈ 0 (−0.0001). A feature can be used for splits during training but have no real contribution to predictions on new data.
e5- A feature being "important" does not mean that it causes the income. For example, we cannot say "getting married increases your income". Importance shows an association (correlation), not causation; being married may come together with other factors such as age, career stage or the spouse's income.
#### Q5a – Candidates and CV variation
a1- I compared six finalized candidates with their fixed hyperparameters from Q2 and Q4, on the same 5 CV folds: Logistic Regression (linear), Naive Bayes – Bernoulli (probabilistic), Random Forest and Gradient Boosting (ensembles), k-NN and Decision Tree.
a2- Gradient Boosting has the highest mean CV Macro-F1 (0.8122) and also the lowest standard deviation (0.0040). A low standard deviation means the model is only little affected by which part of the data it is trained on, so it is stable.
a3- Decision Tree has the highest standard deviation (0.0101). This is not surprising: the best tree has unlimited depth (train Macro-F1 0.97 in Q4b), and a deep single tree is very sensitive to small changes in the training data (high variance).
a4- The worst fold of Gradient Boosting (0.806) is higher than the best fold of k-NN (0.790) and Logistic Regression (0.785), so its advantage does not depend on the fold. The boxes of Decision Tree and Random Forest overlap a lot, so there is no clear difference between them.
a5- Naive Bayes has one fold that is clearly higher (0.734), but its standard deviation is still low (0.0044). This is a small deviation in a single fold; Naive Bayes is generally stable but it is the lowest-performing model (0.7260).
#### Q5b – Robustness (missing values)
Scenario: missing feature values (fields not filled in). In the validation set, 0%, 10%, 20%, 30% and 40% of the feature cells were set to missing at random; 3 different masks per level, and exactly the same masks for all models. The pipelines fill missing values with the median (numeric) and "Unknown" (categorical).
b1- The model that is best on clean data is not the best on corrupted data; the ranking changes. Gradient Boosting is first at 0% (0.820), but after about 15–20% missing values k-NN and Decision Tree overtake it, and at 40% it is second to last (0.641). Performance on clean data does not guarantee robustness.
b2- Gradient Boosting drops the most (21.8%). In Q4e, 38% of its built-in importance went to a single feature (marital-status). When a model depends strongly on a few features and these are replaced by "Unknown", it loses the information it trusts most, so its performance drops sharply.
b3- Naive Bayes (drop 5.3%) and k-NN (11.0%) are the most robust. Naive Bayes looks at each feature separately and multiplies the probabilities, so no single feature decides alone; if one feature is missing, the others still contribute. k-NN looks at the majority of 51 neighbours; a few missing values change the distances a little, but the majority of the neighbours usually stays the same.
b4- I consider around 10% missing values realistic. At this level, Gradient Boosting is still first (0.784 > Decision Tree 0.780 > Random Forest 0.775 > k-NN 0.770), but the gap becomes smaller.
b5- Limitation: the values were removed completely at random (MCAR), but in Q1a the real missingness was not random (workclass and occupation are missing together). Real missingness patterns may be different, so this experiment may not fully reflect real robustness.
#### Q5c – Paired bootstrap CI
Method: paired bootstrap on validation predictions; sampling unit = one validation example (person); 2,000 resamples; 95% percentile confidence interval of the Macro-F1 difference. Both models are scored on exactly the same resamples. The pairs were chosen by the CV ranking (best vs. runner-up, and best vs. the linear baseline), not by validation or test results.
- Gradient Boosting − Decision Tree: +0.0172, 95% CI [0.0100, 0.0246]; GB is better in 100% of the resamples.
- Gradient Boosting − Logistic Regression: +0.0447, 95% CI [0.0371, 0.0531]; GB is better in 100% of the resamples.
c1- Neither interval contains 0 (both lower limits are above 0), so on this validation set the advantage of Gradient Boosting cannot be explained by sampling chance.
c2- The difference between Gradient Boosting and Decision Tree (0.017) is small but real. Whether it is important depends on the application (e.g., if thousands of decisions are made, even a small difference can matter).
c3- What the interval does NOT allow us to conclude: (i) that Gradient Boosting would also be better on another dataset or in another year; (ii) that the difference would stay the same if the models were trained on a different training set or with a different seed — the bootstrap only resamples the evaluation data, the models are not retrained; (iii) that the difference is practically important; (iv) the validation set was used many times in Q2–Q5, so the validation scores may be slightly optimistic.
c4- The bootstrap is paired because otherwise the two models would be scored on different people; the difference would be mixed with the noise of "which people were sampled", and the interval would become unnecessarily wide.
c5- The difference between Gradient Boosting and Logistic Regression (0.045) is about 2.5 times larger than between Gradient Boosting and Decision Tree (0.017), and its interval is much further from 0. This is consistent with Q5a: the worst CV fold of Gradient Boosting is higher than the best fold of Logistic Regression, while Decision Tree is closer to Gradient Boosting.
#### Q5d – Multi-criteria selection
Scenario B: a marketing company that sends a campaign to high-income customers; explanations are not strictly required, but the marketing team should roughly understand why a customer is selected, and form data may have missing fields. Therefore I used balanced weights: performance 0.35, robustness 0.20, interpretability 0.10, cost 0.20, complexity 0.15.
Interpretability (1–5): LR 5, NB 4, k-NN 3, DT 4, RF 2, GB 2. Implementation complexity (1–5, lower is better): LR 2, NB 1, k-NN 2, DT 2, RF 4, GB 5. Each criterion was min-max normalized to 0–1 (times on a log scale).
d1- With my weights, Decision Tree wins (weighted score 0.804), followed by k-NN (0.674), Naive Bayes (0.585), Logistic Regression (0.567), Gradient Boosting (0.455) and Random Forest (0.390). Decision Tree is not the best in any criterion, but it is not bad in any of them: second in performance (CV Macro-F1 0.797), fast (training 0.24 s, inference 0.013 s), simple and readable. With balanced weights, the model that is good in every area wins.
d2- Gradient Boosting is the best in CV (0.812) but only 5th. The performance weight is only 0.35, and Gradient Boosting is among the worst in the other three criteria (robustness 0.641, training time 9.3 s, complexity 5). Its small advantage in performance (+0.015 over Decision Tree) does not compensate for these losses.
d3- The selection is stable: none of the one-at-a-time weight changes (×0.5 or ×1.5) changes the winner. With 5,000 random weightings, Decision Tree wins in 52.8% of the cases; the second candidate is Naive Bayes (33.1%), which wins when robustness, cost or complexity get a high weight. Gradient Boosting wins only in 0.2% of the cases.
d4- Limitation: min-max normalization stretches every criterion to 0–1, so small absolute differences (e.g., 0.015 Macro-F1, or training times of 0.24 s vs. 9.3 s that may not matter in practice) can look large. The result also depends on the normalization method and the scales of the criteria.
d5- In my opinion, performance could have been more important for a marketing campaign. However, even when the performance weight is increased by 50% (≈0.45), Decision Tree still wins; Gradient Boosting would only be selected when almost all the weight is on performance. I did not change the weights after seeing the result, because that would mean adjusting the selection rule to the result.
#### Q5e – Final test evaluation
After all decisions were frozen (results/frozen_config.json: scenario B, weights, scores, selection rule, selected model = Decision Tree), the test set was used once to evaluate all six candidates.
- Test Macro-F1: Gradient Boosting 0.8179, Random Forest 0.8064, Decision Tree 0.8023 (selected), k-NN 0.7838, Logistic Regression 0.7752, Naive Bayes 0.7257.
- Selected model (Decision Tree): test Macro-F1 0.8023 (CV 0.7973), accuracy 0.863, ROC-AUC 0.905, PR-AUC 0.786, recall of >50K 0.646.
e1- The test scores of all models are very close to their CV scores (difference ≤ 0.011). This shows that the protocol was reliable: the CV estimates were not optimistic and the models generalize well to new data. Keeping the test set untouched and fitting the preprocessing inside the pipeline worked.
e2- The only change in the ranking is that Random Forest and Decision Tree swapped places. This is not important: the difference between them is very small in CV and in test (0.002–0.004), and their boxes already overlapped in Q5a; it is a change at the noise level.
e3- Gradient Boosting is again the best on the test set, but this does not make the selection wrong. The selection rule was not based on performance only but on the balanced weights of scenario B, and it was frozen before looking at the test set. The test performance of Decision Tree is consistent with its CV estimate (0.797 → 0.802). The 0.016 advantage of Gradient Boosting is the real-world counterpart of the trade-off discussed in Q5d (performance vs. speed, simplicity and robustness). I did not change the selection after seeing the test results.