import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report



df = pd.read_csv("dataset\\dataset.csv")
#print(df.head())

#print(df.isnull().sum())

nulls = df.isnull().sum() 
high_nulls = nulls[nulls > len(df) * 0.5]
# print(high_nulls.sort_values(ascending=False)) 
# print(len(high_nulls))

good_cols = df.columns.difference(high_nulls.index)
df_clean = df[good_cols]
# print(df_clean.head())

# To view all the columns in the cleaned DataFrame to get an idea.
#print(df_clean.columns.tolist())

# To make the columns for the final dataset.
cols = [
    "age",
    "female",
    "educ",
    "inc_q",
    "emp_in",
    "urbanicity",
    "internet_use",
    "regionwb",
    "account"
]

df_final = df_clean[cols]

# print(df_final.head())
# print(df_final.shape)
# print(df_final.isnull().sum())

df_final = df_final.dropna()

# print(df_final.shape)
# print(df_final.isnull().sum().sum())

df_encoded = pd.get_dummies(df_final, drop_first=True)

df_encoded = df_encoded.copy()

# Only convert bools
bool_cols = df_encoded.select_dtypes(include='bool').columns
df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

# print(df_encoded.head())
# print(df_encoded.dtypes)

X = df_encoded.drop("account", axis=1)
y = df_encoded["account"]



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% for testing
    random_state=42     # keeps results consistent
)

# print(y_train.value_counts())
# print(y_test.value_counts())

# model = LogisticRegression(max_iter=1000)
model = LogisticRegression(max_iter=1000, class_weight='balanced') #this is make not having balance more accurate, but it is not the best way to handle imbalance. We will try other methods later.
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.coef_[0]
}).sort_values('importance', ascending=False)

print(feature_importance.head(10))