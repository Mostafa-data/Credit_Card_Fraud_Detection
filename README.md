# Credit_Card_Fraud_Detection
This project explores transaction data and trains a logistic regression classifier to identify fraudulent transactions. The analysis is implemented in the Jupyter notebook `Credit Card Fraud Detection.ipynb`.

What the notebook code does

1. **Imports libraries** — Uses NumPy and pandas for data handling, Matplotlib and Seaborn for charts, and scikit-learn for preprocessing, splitting data, modeling, and evaluation.
2. **Loads the input files** — Reads `train.csv` and `test.csv` from the notebook's working directory into pandas DataFrames.
3. **Inspects training data** — Displays descriptive statistics and data types, then plots transaction time and amount distributions separately for genuine and fraudulent records. It also plots each anonymized feature by class.
4. **Creates time fields** — Converts `Time` from seconds to `Time_Hour`, and derives `Hour_of_Day` with modulo 24. These are used for exploration; the primary split excludes them.
5. **Scales transaction amounts** — Applies `StandardScaler` to `Transaction_Amount`, stores the result in `Transac_Amount`, and removes the original amount field.
6. **Splits the labeled data** — `split_data` removes the requested columns, separates `IsFraud` as the target, then uses an 80/20 stratified split with a fixed random state.
7. **Defines model and scoring helpers** — `get_predictions` fits a classifier and returns predicted classes and probabilities. `print_scores` is intended to report a confusion matrix, recall, precision, F1, accuracy, and ROC AUC.
8. **Trains with undersampling** — Selects all fraud rows and a random, equal-sized sample of genuine rows, then fits L1-regularized logistic regression to this balanced subset.
9. **Evaluates and writes predictions** — The notebook calculates metrics and creates `submission.csv` with test row IDs and predicted fraud probabilities.

## Files expected by the notebook

Place these files in the notebook's working directory before running it:

- `Credit Card Fraud Detection.ipynb`
- `train.csv` — labeled records, including an `IsFraud` target column
- `test.csv` — records to score, with the same input features but no target column

The notebook expects `id`, `Time`, `feat1` through `feat28`, and `Transaction_Amount` fields. The training file must also contain `IsFraud`.

## Dependencies

Install the following Python packages in the environment used by Jupyter:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
jupyter
```

## Running the notebook

Open `Credit Card Fraud Detection.ipynb` in Jupyter and run the cells from top to bottom after placing the input CSV files in the working directory. The final cell writes `submission.csv` to that directory. Its `IsFraud` column contains probabilities for the positive class, rather than binary class labels.

## Implementation notes

- The notebook's scaling comment says values are standardized between -1 and 1, but `StandardScaler` standardizes to mean 0 and unit variance; it does not constrain values to that range.
- The scaler is fit separately on the training and test data. For a consistent inference pipeline, fit the scaler on training amounts and use that fitted scaler to transform test amounts.
- `print_scores` calls `confusion_matix`, which is misspelled; the imported scikit-learn function is `confusion_matrix`. The helper also reads `y_test` from global notebook state instead of accepting it as an argument.
- The final test prediction call sends `x_test_final` to a helper whose first argument after the classifier is named `x_train`; it then tries to fit the model on that test data and predict using the training split as if it were the test set. In addition, the training and test feature arrays may differ because the training split drops derived time columns while the test preparation drops only `id` and `Time`. As written, this section may fail or produce invalid results; align the feature columns and fit the model on the intended labeled training data before generating test predictions.
- The undersampling indices are selected from DataFrame index labels and then passed to `.iloc`, which uses row positions. This only behaves as intended when the DataFrame index matches its row positions; reset the index or use `.loc` for label-based selection.
- The evaluation in the undersampling section predicts on the full training dataset, which includes the data used to fit the model. Those scores are not a held-out estimate of performance.
- The test amount scaler is fit on the test data independently, and the test preprocessing should match the training feature preparation before inference.

## Output

`submission.csv` contains:
- `id` — copied from `test.csv`
- `IsFraud` — predicted probability that the row is fraudulent
- `id` — copied from `test.csv`
- `IsFraud` — predicted probability that the row is fraudulent
