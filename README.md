# BigMart-Sales-Prediction-XGBoost-
Problem Statement
Retail stores struggle to predict how much of each product will sell across different outlets. Accurate sales forecasting helps stores manage inventory better, reduce waste, and improve profitability. This project builds a machine learning model to predict the sales (Item_Outlet_Sales) of products across BigMart stores based on item and outlet characteristics.

### Dataset

Source: https://www.kaggle.com/code/abbasseifossadat/bigmart-sales-data/input

Size: 8,523 observations, 12 variables

Target Variable: Item_Outlet_Sales — the sales of a product at a particular store

### Variable Description

Item_Identifier: Unique product ID

Item_Weight: Weight of the product

Item_Fat_Content: Whether the product is low fat or regular

Item_Visibility: % of display area allocated to the product

Item_Type: Category of the product

Item_MRP: Maximum Retail Price

Outlet_Identifier: Unique store ID

Outlet_Establishment_Year: Year the store was established

Outlet_Size: Size of the store

Outlet_Location_Type: Type of city the store is in

Outlet_Type: Whether the store is a grocery store or supermarket

Item_Outlet_Sales: Sales of the product (target variable)

### Exploratory Data Analysis (EDA)

Missing Values: Item_Weight had missing values filled using the group mean by Item_Type. Outlet_Size missing values were filled using the mode per Outlet_Type. Item_Visibility had zero values (physically impossible) which were replaced with the group mean by Item_Type.

Target Distribution: Item_Outlet_Sales is right-skewed, meaning most products have low-to-moderate sales with a few very high-selling outliers.

Outlier Removal: Outliers in Item_Outlet_Sales were removed using the IQR method, reducing the dataset from 8,523 to a cleaner set of observations.

Item_Fat_Content: Had inconsistent labels (low fat, LF, reg) which were standardized to Low Fat and Regular.

Item_MRP showed the strongest positive correlation with Item_Outlet_Sales among all numerical features.

### Feature Engineering

Action                        ----                      Reason

Created Outlet_Age from Outlet_Establishment_Year: Age of a store is more meaningful than the raw year

Dropped Item_Identifier:                           Unique product code — no predictive value, would  explode feature space if encoded

Dropped Outlet_Identifier:                         Unique store code — all useful store information is already captured by Outlet_Type, Outlet_Size, and Outlet_Location_Type

Standardized Item_Fat_Content labels:              Inconsistent labels were causing the model to treat the same category as different

Log-transformed Item_Outlet_Sales:                 Target variable was right-skewed; log-transform improves model performance

### Data Preprocessing

Categorical variables (Item_Fat_Content, Item_Type, Outlet_Size, Outlet_Location_Type, Outlet_Type) were encoded using OneHotEncoding.
Data was split into 80% training and 20% testing sets.

### Modeling
Algorithm: XGBoost Regressor
XGBoost (Extreme Gradient Boosting) was chosen because it handles mixed data types well, is robust to outliers, and consistently performs well on structured/tabular data. It builds an ensemble of decision trees sequentially, where each tree corrects the errors of the previous one.

### Metrics

Metric                         Value       Why It Was Used

MAE (Mean Absolute Error)      731.57      Easy to interpret (average error in actual sales units)

RMSE (Root Mean Squared Error) 1045813.29  Penalizes large errors more, useful since sales can vary widely

R² Score                       67.77%      Measures how much variation in sales the model explains

Cross-Validation R²            69.74%      Confirms the model performs consistently across different data splits, not just one test set

MAE and RMSE were calculated on actual sales values (after reversing log-transform) for human interpretability. R² was calculated on log-scale for a more accurate measure of model fit.

### Key Findings


Item MRP is the strongest predictor of sales — higher-priced items tend to sell more in value terms.

Outlet Type matters significantly — Supermarket Type 1 stores consistently outperform grocery stores in sales.

Older stores tend to have higher sales — established outlets have built a customer base over time.

Item visibility alone is not a strong predictor — just because a product takes up more shelf space doesn't mean it sells more.

Low Fat products outsell Regular products — reflecting a broader consumer shift toward healthier options.

### What I Learned
This project was my first hands-on experience using XGBoost for regression, and it taught me several important things:

XGBoost is sensitive to data quality — fixing missing values properly (group mean instead of global mean) and removing outliers made a noticeable difference in R², improving it from 52% to nearly 70%.

Hyperparameter tuning matters — using default XGBoost settings gave weaker results. Tuning n_estimators, learning_rate, and max_depth pushed performance significantly higher.

Log-transforming a skewed target variable improves model fit — the model struggled with the raw skewed sales values but performed much better after the transformation.

Feature engineering beats adding more data — creating Outlet_Age from Outlet_Establishment_Year was a simple change that gave the model a more meaningful feature to learn from.

Cross-validation is important for trust — a single train/test split can be misleading. Seeing that my cross-validation R² (69.74%) closely matched my test R² (67.77%) gave me confidence that the model is genuinely learning patterns and not just memorizing the training data.
