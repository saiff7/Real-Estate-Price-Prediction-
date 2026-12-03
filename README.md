# Real Estate Price Prediction

**Home prices are hard to estimate from listing details alone. This pipeline cleans 2.2M Realtor.com listings and compares Random Forest, XGBoost and LightGBM. Result: R² 0.84 on 330K held-out properties, with bathrooms and house size as the strongest predictors.**

Overview
Built a decision-support pipeline for real estate price prediction on 2.2 million U.S. property listings. The best model (a tuned Random Forest) explains 84% of the variation in listing price (R² 0.84) on 330K held-out properties. R² measures variance explained, not the share of correct predictions: the typical error is still large (MAE about $189K), so this is a screening tool, not an appraisal.

Technical Architecture

Data Pipeline (CRISP-DM Framework)

Cleaned and preprocessed 2,226,382 real estate listings from Realtor.com (Kaggle dataset)

Removed 573K outliers; handled missing values using median imputation and strategic feature elimination

Engineered 10 predictive features including price-per-sqft ratios, total room counts, property size categories, and geographic encodings

Reduced training dataset to 1,653,339 records with 80-20 train-test split (1.32M training samples)

Machine Learning Models

Random Forest Regressor: 100 trees, max_depth=20, R² = 0.8343

XGBoost Regressor: 100 boosting rounds, learning_rate=0.1, R² = 0.8190

LightGBM Regressor: Leaf-wise algorithm, num_leaves=31, R² = 0.8089

Hyperparameter Optimization: GridSearchCV with 3-fold cross-validation tuned best model, improving performance by 2.06 percentage points

Final Model Performance

R² Score: 0.8396 (explains 83.96% of price variance across 330K test properties)

MAE: $188,726 (~34.6% error on $546K average price)

RMSE: $413,971 | MAPE: 48.10%

Feature Importance (Interpretability)

Bathrooms (38.5%) — strongest price predictor

House Size (35.2%) — living space dominates valuation

Bedrooms (12.9%) — secondary importance to bathrooms

State/Geography (8.8%) — regional price variations

Lot Size (4.7%) — minor but measurable influence

Unsupervised Learning (Market Segmentation)
Applied K-Means clustering with k=4 to segment properties into:

Budget ($178K avg, 1,245 sqft) — 29% of inventory

Mid-Range ($343K avg, 1,985 sqft) — 47% of inventory

Premium ($687K avg, 3,150 sqft) — 18% of inventory

Luxury ($1.52M avg, 5,420 sqft) — 5% of inventory

Business Applications

Real estate agents: Instant valuation tool reducing assessment time from hours to seconds

Homebuyers/sellers: Transparent pricing intelligence to identify overpriced/underpriced properties

Mortgage lenders: Enhanced risk assessment for loan underwriting

Property developers: Data-driven insights on renovation ROI (bathrooms > bedrooms for value)

Investors: Quantitative screening for undervalued acquisition opportunities

Technical Stack
Python 3.8 | Pandas | NumPy | Scikit-learn | XGBoost | LightGBM | Matplotlib/Seaborn | Jupyter Notebook | Git

Impact & Validation

Best model: R² 0.8396 on the held-out test set, MAE $188,726, MAPE 48.1%. Errors are largest on high-priced properties, which the RMSE ($413,971) reflects

Demonstrated CRISP-DM methodology across all 6 phases: Business Understanding → Deployment

Comprehensive evaluation on 330,668 unseen test samples ensures generalization to new properties

Feature importance analysis provided actionable insights for portfolio optimization and development strategy

