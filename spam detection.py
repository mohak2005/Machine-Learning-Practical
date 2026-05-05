from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")
data = fetch_20newsgroups(subset='train')
X = data.data
y = data.target

print("Vectorizing text data...")
vectorizer = TfidfVectorizer(stop_words='english')
X_transformed = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_transformed, y, test_size=0.2, random_state=42)

print("\n--- Naive Bayes ---")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_acc = nb_model.score(X_test, y_test)
print(f"Naive Bayes Accuracy: {nb_acc:.4f}")

print("\n--- K-Nearest Neighbors ---")
for k in [3, 5, 7]:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train)
    knn_acc = knn_model.score(X_test, y_test)
    print(f"KNN (k={k}) Accuracy: {knn_acc:.4f}")

print("\n--- Logistic Regression ---")
# L2 Regularization (Standard)
lr_model_l2 = LogisticRegression(penalty='l2', max_iter=1000)
lr_model_l2.fit(X_train, y_train)
lr_acc_l2 = lr_model_l2.score(X_test, y_test)
print(f"Logistic Regression (L2) Accuracy: {lr_acc_l2:.4f}")

# L1 Regularization (Lasso)
lr_model_l1 = LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000)
lr_model_l1.fit(X_train, y_train)
lr_acc_l1 = lr_model_l1.score(X_test, y_test)
print(f"Logistic Regression (L1) Accuracy: {lr_acc_l1:.4f}")