# Flipkart Customer Service Satisfaction (CSAT) Prediction

## Project Overview
This project builds an end-to-end machine learning classification pipeline in **Google Colab** to predict **Flipkart Customer Satisfaction (CSAT) scores (1–5)** from historical customer support interaction data. By analyzing operational attributes such as response time, issue category and sub-category, agent shift, tenure, communication channel, and customer remark signals, the project identifies the primary drivers of satisfaction and provides actionable recommendations to improve service quality.

## Objectives
- Audit and analyze **85,907** Flipkart customer support interaction records (**20 columns**)
- Identify key operational drivers influencing CSAT scores (`1–5`)
- Build, benchmark, and tune multi-class classification models while handling severe class imbalance (`CSAT 5 = 69.4%`)
- Translate model outputs into actionable recommendations for Flipkart customer support operations

## Dataset
- **Source:** Flipkart Customer Support dataset (`Customer_support_data.csv` — **85,907 rows × 20 columns**)
- **Target Variable:** `CSAT Score` (`1` to `5`, heavily imbalanced toward score `5`)
- **Key Features Used:**
  - Engineered response time (`response_time_mins`, clipped at `>= 0`)
  - Temporal flag (`is_weekend`; noisy `reported_dayofweek` and `reported_hour` dropped)
  - Behavioral & missingness signals (`has_remarks`, `remarks_len`, `has_order_id`)
  - Operational metadata (`channel_name`, `category`, `Sub-category`, `Agent Shift`, `Tenure Bucket`, `Manager`, `Supervisor`)
  - Order details (`Item_price`, `Product_category` with missing values imputed as `'Unknown'`)

## Technologies Used
- **Language & Environment:** Python, Google Colab
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning & Balancing:** Scikit-learn (`ColumnTransformer`, `RandomizedSearchCV`), imbalanced-learn (`SMOTE`), XGBoost, LightGBM, CatBoost

## Project Workflow
1. **Data Loading & Structural Auditing** — Verified shapes, dtypes, missingness (missing values bar plot), and class imbalance.
2. **Exploratory Data Analysis (EDA)** — Univariate/bivariate analysis, a **6×6 pair plot** (`n = 1,500`), and a **17×17 high-dimensional Pearson correlogram**.
3. **Data Wrangling & Feature Engineering** — Datetime parsing, `response_time_mins` calculation, missingness/text-length extraction, `is_weekend` flag, and dropping ultra-sparse/ID/noisy columns (`connected_handling_time`, `reported_dayofweek`, `reported_hour`, etc.).
4. **Leakage-Free Preprocessing & Balancing** — Train/test split (`66,223` train / `16,556` test, **14 features**), train-only median imputation and 99th-percentile capping, `ColumnTransformer` encoding/scaling, and **SMOTE** applied strictly to the training set.
5. **Model Benchmarking (5 Models)** — Evaluated Logistic Regression, Random Forest, LightGBM, XGBoost, and CatBoost on Accuracy, Weighted Precision/Recall/F1, and Macro F1.
6. **Hyperparameter Tuning & Interpretation** — Tuned **CatBoost** with `RandomizedSearchCV`, analyzed the class-level report, and extracted the **Top 15 CSAT drivers** with business recommendations.

## Model Comparison Results
| Rank | Model | Accuracy | Weighted F1 | Macro F1 | Train Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **CatBoost (Phase 5 Tuned)** | 0.6823 | **0.6190** | 0.2522 | — |
| 1 (default) | **CatBoost (Phase 4 Default)** | 0.6863 | 0.6188 | 0.2514 | 622.16 |
| 2 | **XGBoost** | 0.6766 | 0.6164 | 0.2522 | 53.18 |
| 3 | **LightGBM** | **0.6868** | 0.6153 | 0.2451 | **24.27** |
| 4 | **Random Forest** | 0.5782 | 0.5899 | **0.2803** | 54.98 |
| 5 | **Logistic Regression** | 0.3272 | 0.3975 | 0.2178 | 56.14 |

- **Class-Level Highlights (Tuned CatBoost):** Strongly predicts **CSAT 5** (`0.8130` F1, `0.9163` recall) and flags **CSAT 1** detractors (`0.3712` F1, `0.4240` precision); middle classes (**CSAT 2–4**) remain challenging (`0.0137`–`0.0455` F1) due to severe class imbalance.

## Key Drivers & Insights
1. **`response_time_mins` (`11.78`)** — #1 controllable driver; CSAT 1 waits a median of `21 mins` vs. `5 mins` for CSAT 5.
2. **`Sub-category_Reverse Pickup Enquiry` (`4.48`) & Returns (`category_Returns`: `2.33`, `Sub-category_Return request`: `2.16`)** — Major issue-driven pain points.
3. **`Agent Shift_Morning` (`3.63`) & `Agent Shift_Evening` (`2.38`)** — Morning shift trails peers in average CSAT (`4.19`).
4. **`channel_name_Inbound` (`3.54`) & `Tenure Bucket_>90` (`3.12`)** — Inbound volume and agent experience strongly shape outcomes.
5. **`remarks_len` (`2.64`) & `has_remarks` (`2.38`)** — Detailed customer remarks act as an early warning signal for dissatisfaction.

## Future Improvements
- **NLP on `Customer Remarks`:** Add TF-IDF, sentiment scores, or transformer embeddings (e.g., DistilBERT/RoBERTa) to better separate middle ratings (**CSAT 2–4**).
- **Reframed Targets:** Evaluate binary (**At-Risk `1–3` vs. Satisfied `4–5`**) or 3-class framing for higher detractor recall.
- **Richer Order Data:** Integrate internal delivery delay, seller rating, and return-history features to replace the ~80% missing order fields.
- **Native Categorical Handling:** Compare CatBoost's native `cat_features` and `SMOTE-NC` against One-Hot Encoding + standard `SMOTE`.
- **Deployment:** Build a lightweight **FastAPI / Streamlit** dashboard with **SHAP** per-ticket explanations for real-time escalation alerts.

## Author
**Saurabh Mishra**  
M.Sc. Data Science – St. Xavier’s College, Kolkata  
[GitHub](https://github.com/mishrasaurabh1211-ai) | [LinkedIn](https://www.linkedin.com/in/saurabh-mishra-99081737a)
