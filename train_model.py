import joblib
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]


def train_and_save(output_path: str = "model.joblib") -> str:
    """Train the Titanic DecisionTreeClassifier and save it with joblib."""
    df = sns.load_dataset("titanic")[["survived"] + FEATURES].copy()
    df["sex"] = (df["sex"] == "female").astype(int)

    X = df[FEATURES].copy()
    y = df["survived"].copy()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Impute missing ages strictly from training-set group medians
    medians = X_train.groupby(["pclass", "sex"])["age"].median()
    fallback = X_train["age"].median()
    group_fill = X_train.set_index(["pclass", "sex"]).index.map(medians)
    X_train["age"] = X_train["age"].fillna(pd.Series(group_fill, index=X_train.index))
    X_train["age"] = X_train["age"].fillna(fallback)

    model = DecisionTreeClassifier(max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    joblib.dump(model, output_path)
    return output_path


if __name__ == "__main__":
    saved = train_and_save("model.joblib")
    print(f"Saved trained model to {saved}")
