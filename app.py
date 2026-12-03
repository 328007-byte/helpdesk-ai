from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# Page setup
# -----------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner machine learning app that reads "
    "a support request and predicts whether it belongs to "
    "Technology, Billing, or Account Access."
)

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)


# -----------------------------
# Dataset validation
# -----------------------------

DATA_FILE = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


@st.cache_data
def load_and_validate_data(csv_contents):
    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    required_columns = {"request", "category"}

    if not required_columns.issubset(data.columns):
        raise ValueError(
            "Your CSV must contain the columns 'request' and 'category'."
        )

    data = data[["request", "category"]].copy()

    if data.isnull().any().any():
        raise ValueError(
            "Your CSV contains missing values. Please check every request and category."
        )

    data["request"] = data["request"].astype(str).str.strip()
    data["category"] = data["category"].astype(str).str.strip()

    if (data["request"] == "").any() or (data["category"] == "").any():
        raise ValueError(
            "Your CSV contains blank requests or categories."
        )

    if len(data) != 90:
        raise ValueError(
            f"Your dataset must contain exactly 90 requests. Found {len(data)}."
        )

    actual_counts = data["category"].value_counts().to_dict()

    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            "Your dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return data


# -----------------------------
# Train and evaluate model
# -----------------------------

@st.cache_resource
def train_model(csv_contents):
    data = load_and_validate_data(csv_contents)

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using the separate test data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), data["category"].value_counts()


# -----------------------------
# Load the existing CSV
# -----------------------------

if not DATA_FILE.exists():
    st.error(
        "The file tickets.csv was not found. "
        "Place your existing tickets.csv file in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8-sig")

    if not csv_contents.strip():
        raise ValueError("Your CSV file is empty.")

    data = load_and_validate_data(csv_contents)

    model, accuracy, test_count, category_counts = train_model(csv_contents)

except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Dataset problem: {error}")
    st.stop()

except Exception as error:
    st.error(f"Something went wrong while loading the dataset: {error}")
    st.stop()


# -----------------------------
# Dataset information
# -----------------------------

st.header("Dataset Overview")

st.write("Your model is trained using 90 fictional support requests.")

count_columns = st.columns(3)

for column, category in zip(
    count_columns,
    ["Technology", "Billing", "Account Access"]
):
    column.metric(
        label=category,
        value=int(category_counts.get(category, 0))
    )


# -----------------------------
# Model evaluation
# -----------------------------

st.header("Model Performance")

performance_columns = st.columns(2)

performance_columns[0].metric(
    "Test Accuracy",
    f"{accuracy:.1%}"
)

performance_columns[1].metric(
    "Test Examples",
    test_count
)

st.caption(
    "Accuracy measures how many predictions were correct on the "
    "fictional test data. It does not measure how confident the model "
    "is about an individual prediction."
)


# -----------------------------
# Request classification
# -----------------------------

st.header("Classify a Support Request")

st.write(
    "Enter a customer's support request below. "
    "The AI model will predict its category."
)

request_text = st.text_area(
    "Customer Request",
    height=160,
    placeholder="Example: My laptop keeps freezing when I open programs..."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not request_text.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([request_text.strip()])[0]

        st.success("Classification complete!")

        st.subheader("Predicted Category")

        st.markdown(
            f"### {prediction}"
        )


# -----------------------------
# Example requests
# -----------------------------

st.header("Example Requests")

st.write("Try entering one of these examples:")

st.markdown("""
- **Technology:** My computer keeps restarting without warning.
- **Billing:** I was charged twice for the same subscription.
- **Account Access:** I forgot my password and cannot sign in.
""")


# -----------------------------
# How it works
# -----------------------------

st.header("How It Works")

st.markdown("""
1. **Load the dataset:** The app reads your existing tickets.csv file.
2. **Validate the data:** It checks the columns, missing values, and category counts.
3. **Split the data:** 80% is used for training and 20% for testing.
4. **Convert text into numbers:** TF-IDF helps the model process words and phrases.
5. **Train the model:** Logistic Regression learns patterns from the training requests.
6. **Make predictions:** The trained model predicts a category for a new request.
""")

st.caption(
    "This app processes requests locally. It does not save submitted "
    "requests or send them to external services."
)