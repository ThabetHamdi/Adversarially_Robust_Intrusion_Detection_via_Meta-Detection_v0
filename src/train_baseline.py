from preprocessing import load_and_clean
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load data
path = "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
X, y = load_and_clean(path)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train simple MLP
clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=20, random_state=42)
clf.fit(X_train, y_train)

# Evaluate
y_pred = clf.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
