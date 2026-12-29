import numpy as np
import pandas as pd

df = pd.read_csv("Titanic-Dataset.csv")
print("Shape:", df.shape)
print(df.dtypes)
print("Missing before cleaning:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
print(df["Age"].isnull().sum())
print(df.isnull().sum())
print("Missing Age:", df["Age"].isna().sum())
df = df.drop(columns=["Cabin", "PassengerId", "Ticket", "Name"], errors="ignore")
df.head()




import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# 1. Select features

NUMERIC = ["Age", "SibSp", "Parch", "Fare"]

CATEGORICAL = ["Pclass", "Sex", "Embarked"]

X = df[NUMERIC + CATEGORICAL]
y = df["Survived"]


# 2. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# 3. Numerical preprocessing

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])


# 4. Categorical preprocessing

categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore"))
])


# 5. Combine preprocessing

preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", categorical, CATEGORICAL)
])


# 6. Create multiple models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "SVM": SVC(
        kernel="rbf"
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42
    )
}


# 7. Train and evaluate models

results = []
trained_models = {}

for name, classifier in models.items():

    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", classifier)
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predicted = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predicted)
    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predicted, labels=[0, 1]))

    print("\nClassification Report:")
    print(classification_report(y_test, predicted, zero_division=0))


# 8. Compare all models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# 9. Select best model based on test accuracy

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# 10. Save best model

joblib.dump(best_model, "best_titanic_model.pkl")

print("\nBest model saved successfully!")




import joblib
import numpy as np
import pandas as pd

joblib.dump(model, "titanic-model.joblib")

print("Saved model: titanic-model.joblib")

reloaded = joblib.load("titanic-model.joblib")

print("Model loaded successfully!")

payload = {
    "Age": 25,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 50.0,
    "Pclass": 1,
    "Sex": "female",
    "Embarked": "S"
}

row = pd.DataFrame([payload])


yes_column = list(reloaded.classes_).index(1)


prediction = reloaded.predict(row)[0]


probability = reloaded.predict_proba(row)[0, yes_column]

print("Prediction:", "Survived" if prediction == 1 else "Did not survive")

print("Survival probability:", round(probability, 4))

print("Survival percentage:", round(probability * 100, 2), "%")

np.testing.assert_array_equal(
    reloaded.predict(X_test),
    predicted
)

np.testing.assert_allclose(
    reloaded.predict_proba(X_test),
    model.predict_proba(X_test)
)

print("Model verification successful!")




import mlflow

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Titanic Survival Prediction")

with mlflow.start_run():

    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("split_seed", 42)
    mlflow.log_param("test_size", 0.2)

    mlflow.log_param(
        "features",
        "Age,SibSp,Parch,Fare,Pclass,Sex,Embarked"
    )

    mlflow.log_param(
        "numeric_features",
        "Age,SibSp,Parch,Fare"
    )

    mlflow.log_param(
        "categorical_features",
        "Pclass,Sex,Embarked"
    )

    mlflow.log_param(
        "preprocessing",
        "SimpleImputer,StandardScaler,OneHotEncoder"
    )


    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(
            y_test, predicted, zero_division=0
        ),
        "recall": recall_score(
            y_test, predicted, zero_division=0
        ),
        "f1": f1_score(
            y_test, predicted, zero_division=0
        )
    })

    mlflow.log_artifact("titanic-model.joblib")

    print("Titanic experiment logged successfully!")
