import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load CSV
data = pd.read_csv("data/borrowing_history.csv")

# Remove spaces
data.columns = data.columns.str.strip()

print("CSV Columns:", data.columns)

# Convert Issue_Date to datetime
data["Issue_Date"] = pd.to_datetime(data["Issue_Date"])

# Extract month name
data["Month"] = data["Issue_Date"].dt.month_name()

# Encoders
month_encoder = LabelEncoder()
book_encoder = LabelEncoder()

# Encode values
data["Month"] = month_encoder.fit_transform(data["Month"])
data["Book_Title"] = book_encoder.fit_transform(data["Book_Title"])

# Training
X = data[["Month"]]
y = data["Book_Title"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)


def predict_book(month):
    try:
        month_encoded = month_encoder.transform([month])

        prediction = model.predict([[month_encoded[0]]])

        result = book_encoder.inverse_transform(prediction)

        return result[0]

    except:
        return "Invalid Month"


if __name__ == "__main__":
    month = input("Enter month: ")
    print("Predicted Book:", predict_book(month))