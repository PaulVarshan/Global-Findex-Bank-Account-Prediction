from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier


def train2(df):
    X = df.drop("account", axis=1)
    y = df["account"]

    # categorical_cols = [ "regionwb", "educ", "inc_q", "urbanicity", "female", "emp_in"]
    categorical_cols = [  "educ", "inc_q", "urbanicity", "female", "emp_in"]
    numeric_cols = ["age", "internet_use"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_cols),
            ("num", StandardScaler(), numeric_cols)
        ]
    )

    #  Logistic Regression pipeline
    log_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])

    #  Random Forest pipeline
    rf_pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42,  class_weight='balanced'))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    log_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    return log_pipeline, rf_pipeline, X_test, y_test
