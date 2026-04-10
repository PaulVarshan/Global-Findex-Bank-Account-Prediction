from src.data_preprocessing import load_and_clean_data
from src.train_model import train

from sklearn.metrics import accuracy_score, classification_report
import pandas as pd


def main():
	# Step 1: load + preprocess
	df = load_and_clean_data("dataset/dataset.csv")

	# Step 2: train
	model, X_test, y_test, feature_names = train(df)

	# Step 3: predict
	y_pred = model.predict(X_test)

	# Step 4: evaluate
	print("Accuracy:", accuracy_score(y_test, y_pred))
	print(classification_report(y_test, y_pred))

	# Step 5: feature importance
	feature_importance = pd.DataFrame(
		{
			"feature": feature_names,
			"importance": model.coef_[0],
		}
	).sort_values("importance", ascending=False)

	print(feature_importance.head(10))


if __name__ == "__main__":
	main()