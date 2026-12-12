# FraudShield AI

FraudShield AI uses XGBoost to flag suspicious credit card transactions for human review. The project explores how a review threshold changes false alarms, missed fraud, and estimated cost.

## Run the offline demo

Download [FraudShield.html](FraudShield.html) and open it in a desktop browser. The demo runs locally without Python or a server. Uploaded CSV files stay in the browser.

1. **Threshold lab** compares the default cutoff with the cutoff chosen on validation data.
2. **Transaction inspector** replays selected test transactions and shows which features raise or lower the model score.
3. **Batch scoring** provides a sample CSV, flags rows using the active threshold, and exports scores as CSV.

## Results on the held-out test set

The same XGBoost model was evaluated at both thresholds on 56,746 transactions, including 95 recorded fraud cases.

| Metric | Default (0.50) | Validation-selected (0.98) |
| --- | ---: | ---: |
| Fraud detected | 77 / 95 | 69 / 95 |
| False alarms | 90 | 9 |
| Fraud missed | 18 | 26 |
| Estimated cost (dataset units) | 4,617.79 | 6,251.89 |

The validation-selected cutoff produced 81 fewer false alarms and missed eight additional fraud cases. On the test set, estimated cost increased by 1,634.10 units.

The simulation charges 5 units for each flagged transaction and counts the full amount of every missed fraud as a loss. It assumes a review prevents the full loss on a flagged fraud. These are modeling assumptions for the experiment.

## Data and evaluation

The [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 transactions and 492 recorded fraud cases before duplicate removal. The raw dataset is kept outside version control.

After removing duplicate rows, the experiment uses stratified random splits for training (64%), validation (16%), and testing (20%). The validation set selects the cutoff. The test set measures the resulting trade-off. Scores are uncalibrated, and V1 through V28 are anonymized features whose real-world meanings are unavailable.

## Project files

| File | Purpose |
| --- | --- |
| `FraudShield.html` | Standalone browser demo |
| `main.py` | Dataset exploration and charts |
| `train_model.py` | Logistic regression baseline |
| `optimize.py` | XGBoost training and validation threshold search |
| `cost_analysis.csv` | Estimated validation cost at each candidate threshold |
| `test.js` | Offline scoring, explanation, and threshold checks |

Run the offline logic checks from the project folder with `node test.js`.

## Author

Dharshan J V
