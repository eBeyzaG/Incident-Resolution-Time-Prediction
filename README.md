# IT Incident Resolution Time Prediction

A machine learning course project from my MSc. It predicts how long an IT service-desk incident will take to resolve, using an IT incident event log.

## Data

The [Incident management process enriched event log](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) from the UCI Machine Learning Repository, which contains ~141k events from a ServiceNow instance. It isn't included in this repo: download `incident_event_log.csv` and put it next to the notebook.

## Approach

1. **Preprocessing**: keep one record per incident (the `New` state with no reassignment) and compute the resolution time from `opened_at` and `resolved_at`. Then drop columns that are mostly unknown (`?`) or constant, encode the boolean and priority fields, and remove extreme outliers (over 1,000 hours).
2. **Regression**: Linear Regression, MLP and Decision Tree models, with forward feature selection over category, priority, `sys_mod_count`, contact type and the other fields.
3. **Classification reframing**: resolution time is binned into 5 classes (≤1 day, 1–5, 5–15, 15–30 and 30+ days). Then kNN, Naive Bayes, MLP, Logistic Regression, Decision Tree and SVM are compared, with GridSearchCV tuning for the best ones.

![Number of incidents per resolution-time class, heavily skewed towards ≤ 1 day](class_distribution.png)

## Results

| Task | Best model | Score |
|---|---|---|
| Regression (days) | MLP (category, priority, sys_mod_count, contact_type) | MSE ≈ 44 |
| 5-class classification | kNN (k = 13, all features) | accuracy ≈ 0.55, macro-F1 ≈ 0.27 |
| 5-class classification | MLP | accuracy ≈ 0.52, macro-F1 ≈ 0.23 |

![Best validation accuracy and macro-F1 per model, compared with the majority-class baseline](model_comparison.png)

The available ticket metadata turned out to be a weak predictor of resolution time. The classes are imbalanced: about half of all incidents are resolved within a day, so always predicting "≤ 1 day" already scores ≈ 0.49 accuracy. The best models only just beat that, and the low macro-F1 shows that the rarer long-running classes are hardly ever predicted correctly. The next steps would be features from the ticket text and from the incident's state history, and class-balanced training.

## Running

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook incident_resolution_time.ipynb
```

The notebook comments are in Turkish.
