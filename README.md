# Churn-prediction
# Customer Churn Prediction

Predicting which broadband customers are about to leave, so a retention team with a limited call budget can contact the right people first.

## The problem

A mid-sized internet and TV provider loses about 1 in 3 customers. The retention team only finds out when a customer calls to cancel, which is too late. They can make about **2,000 retention calls per month** (5% of 40,000 customers), and every wasted offer costs money, so **ranking who to call first** matters more than a yes/no prediction.

## Result

If the team calls the **top-ranked 5% of customers**, about **85 out of every 100 calls reach someone who really was leaving**. A random call list reaches about 35 out of 100.

| Model | Precision in top 5% | Lift vs. random |
|---|---|---|
| **Logistic Regression** | **84.8%** | **2.46x** |
| SVM | 80.0% | 2.32x |
| Naive Bayes | 79.8% | 2.32x |
| KNN | 77.8% | 2.26x |
| Decision Tree | 72.0% | 2.09x |

**How to read this:** the models were tested on 12,000 customers they had never seen. For each model, I ranked those customers by predicted churn risk, took the top 600 (the same 5% share as 2,000 out of 40,000), and checked how many truly churned. Lift is that precision divided by the overall churn rate (about 34.5%).

I chose these ranking metrics over plain accuracy because accuracy treats all customers equally, while the business can only act on a small top slice of the list. Logistic Regression won, and it is also the easiest model to explain.

## Why customers leave

Read from the Logistic Regression coefficients (features were standardized, so sizes are comparable):

**Higher churn risk**
- Higher monthly charges (strongest driver)
- Fiber optic internet
- Paying by electronic check (smaller effect)
- More support calls

**Lower churn risk**
- Two-year contract (strongest protective factor), and one-year contract
- Longer tenure
- Having tech support and online security

Month-to-month customers are the baseline group, so the contract result means they are the main flight risk.

> These are statistical patterns, not proven causes. For example, customers with tech support may simply be more engaged. Fixes should be tested before a full rollout.

## Approach

1. Cleaned the data: filled missing `age`, `total_charges` (monthly charges × tenure) and `payment_method`; merged "No internet" into "No" for add-on services; removed the ID column.
2. Dropped `total_charges` (nearly the same information as monthly charges × tenure), `senior_citizen` and `paperless_billing`.
3. One-hot encoded categorical columns and standardized features.
4. Stratified 70/30 train/test split, so the churn rate is equal in both parts.
5. Trained five models: Logistic Regression, KNN, Gaussian Naive Bayes, Decision Tree (max depth 5) and SVM.
6. Compared them by precision in the top 5% of the risk ranking and lift, not by accuracy.

## Limitations and next steps

- Results come from a single train/test split. Cross-validation would confirm the ranking holds.
- The dataset is simulated, so real-world numbers would differ.
- `support_calls` may partly reflect customers who are already trying to cancel. In a real project I would confirm when this field is recorded, since that affects whether it is a true early-warning signal.
- The model predicts who will leave, not who will respond to an offer. Uplift modeling would address that.
- A dollar estimate of savings (leavers reached × offer success rate × contract value − offer costs) needs real contract values and offer costs.

## Files

- `churn_analysis.ipynb`: the full analysis
- `customer_churn_40k.csv`: simulated dataset (40,000 customers)

## How to run

1. Install the libraries: `pip install numpy pandas matplotlib seaborn scikit-learn`
2. Keep the CSV in the same folder as the notebook.
3. Open the notebook and run all cells.
