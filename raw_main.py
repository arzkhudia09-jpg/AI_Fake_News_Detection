import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


fake_df = pd.read_csv("dataset/raw_dataset/Fake.csv")
true_df = pd.read_csv("dataset/raw_dataset/True.csv")

# Reviewing Dataset
print("Fake News shape: \n",fake_df.shape)
print("True News shape: \n",true_df.shape)



print("Fake dataset missing values: \n",fake_df.isnull().sum())
print("True dataset missing values: \n",true_df.isnull().sum())



# Labels
fake_df["label"] = 0
true_df["label"] = 1

print("Fake Dataset Sample: \n", fake_df.head())
print("True Dataset Sample: \n", true_df.head())
print("Fake Dataset columns: \n", fake_df.columns)
print("True Dataset columns: \n", true_df.columns)

# # Merge datasets
# combined_df = pd.concat([fake_df, true_df], ignore_index=True)

# # print("Combined shape: \n", combined_df.shape)

# # print("Duplicate rows: \n", combined_df.duplicated().sum())

# # print("Class distribution: \n", combined_df["label"].value_counts())

# # Visualisation
# # sns.countplot(x="label", data=combined_df)
# # plt.title("Fake vs True News distribution")
# # plt.xlabel("lable")
# # plt.ylabel("count")
# # plt.savefig("images/class_distribution.png")
# # plt.show()

# combined_df = combined_df.drop_duplicates()
# # print("Duplicate rows: \n", combined_df.duplicated().sum())
# # print("Shape after removing duplicates: \n",combined_df.shape)

# combined_df["article_length"] = combined_df["text"].apply(len)
# # print("Artical distribution: \n",combined_df["article_length"].describe())

# # filter to filter out short articles
# combined_df = combined_df[combined_df["article_length"] >= 50]
# # print("combined_df shape: \n", combined_df.shape)
# # print("Subject distribution: \n",combined_df["subject"].value_counts())

# # Installing NLTK resources

# # nltk.download("stopwords")
# # nltk.download("punkt")
# # nltk.download("punkt_tab")

# # Cleaning function
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize

# stop_words = set(stopwords.words("english"))

# def clean_text(text):

#     text = str(text).lower()
#     text = re.sub(r"http\S+", "", text)
#     text = re.sub(r"www\S+", "", text)
#     text = re.sub(r"[^a-zA-Z\s]", " ", text)

#     tokens = text.split()
#     tokens = [
#         word
#         for word in tokens
#         if word not in stop_words
#     ]

#     return " ".join(tokens)

# # Making final text column

# combined_df["content"] = (
#     combined_df["title"] + " " + combined_df["text"]
# )

# combined_df["cleaned_content"] = (
#     combined_df["content"].apply(clean_text)
# )


# # Verifying cleaning
# # print("\nORIGINAL\n",combined_df["content"].iloc[0])
# # print("\nCleaned\n",combined_df["cleaned_content"].iloc[0])

# # Saving cleaned dataset
# # combined_df.to_csv(
# #     "dataset/cleaned_dataset/cleaned.csv",
# #     index=False
# # )

# # Reviewing Short articles
# # short_articles = combined_df[combined_df["article_length"] < 50]
# # print("Short article shape: \n", short_articles.shape)
# # print("Example short articles: \n", short_articles[["title", "text"]].head())
# # print(combined_df.columns)

# # Creating feature matrix

# vectorizer = TfidfVectorizer(max_features = 5000)

# x = vectorizer.fit_transform(combined_df["cleaned_content"])
# y = combined_df["label"]

# # print("Feature matrix shape: \n", x.shape)

# # print(vectorizer.get_feature_names_out()[ : 20])


# # Applying train_test_split
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42, stratify = y)

# # Verifying split
# # print("Training shape: \n", x_train.shape)
# # print("Testing shape: \n", x_test.shape)

# # Applying logistic regression

# # logreg = LogisticRegression(max_iter = 1000, random_state = 42)
# # logreg.fit(x_train, y_train)
# # y_pred = logreg.predict(x_test)

# # Evaluating model

# # print("============= LogisticRegression Results =============")

# # accuracy = accuracy_score(y_test, y_pred)
# # print(f"Accuracy: {accuracy: .4f}\n")

# # print("Classification report: \n", classification_report(y_test, y_pred))

# # Adding confusion matrix

# # cm = confusion_matrix(y_test, y_pred)
# # print("Confusion Matiax: \n", cm)

# # Visualizing confusion matrix

# # plt.figure(figsize=(6,5))
# # sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
# # plt.title("LogisticRegression Confusion Matix")
# # plt.xlabel("Predicted")
# # plt.ylabel("Actual")
# # plt.savefig("images/logistic_regression_confusion_matrix.png")
# # plt.show()


# # Training Model
# # knn = KNeighborsClassifier(n_neighbors = 5)

# # knn.fit(x_train, y_train)
# # knn_pred = knn.predict(x_test)

# # Evaluation
# # print("========= KNN Results =========")
# # print("Accuracy: ", accuracy_score(y_test, knn_pred))
# # print("Classification Report: ", classification_report(y_test, knn_pred))

# # Adding confusion matrix

# # knn_cm = confusion_matrix(y_test, knn_pred)
# # print("Confusion Matiax: \n", knn_cm)

# # Visualizing confusion matrix

# # plt.figure(figsize=(6,5))
# # sns.heatmap(knn_cm, annot=True, fmt="d", cmap="Blues")
# # plt.title("KNN Confusion Matix")
# # plt.xlabel("Predicted")
# # plt.ylabel("Actual")
# # plt.savefig("output/plots/knn_confusion_matrix.png")
# # plt.show()


# # Applying Random Forest

# # rf = RandomForestClassifier(n_estimators = 100, random_state = 42, n_jobs = 1)

# # rf.fit(x_train, y_train)
# # rf_pred = rf.predict(x_test)

# # print("=========== Random Forest Results ===========")
# # print("Accuracy: ", accuracy_score(y_test, rf_pred))
# # print("Classification Report: ", classification_report(y_test, rf_pred))

# # confusion matix
# # rf_cm = confusion_matrix(y_test, rf_pred)
# # print("Confusion Matrix Of RF\n",rf_cm)

# # Visualizing confusion matrix

# # plt.figure(figsize=(6,5))
# # sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Blues")
# # plt.title("Random Forest Confusion Matix")
# # plt.xlabel("Predicted")
# # plt.ylabel("Actual")
# # plt.savefig("output/plots/random_forest_confusion_matrix.png")
# # plt.show()

# # Applying Nueral network

# mlp = MLPClassifier(hidden_layer_sizes = (100,), max_iter = 300, random_state = 42)
# mlp.fit(x_train, y_train)
# mlp_pred = mlp.predict(x_test)

# # Evaluation

# print("=========== Neural Network Result ===========")
# print("Accuracy: ", accuracy_score(y_test, mlp_pred))
# print("Classification Report: ", classification_report(y_test, mlp_pred))

# # confusion matrix

# mlp_cm = confusion_matrix(y_test, mlp_pred)
# print("Confusion Matrix: \n", mlp_cm)

# # Visualizing confusion matrix

# plt.figure(figsize=(6,5))
# sns.heatmap(mlp_cm, annot=True, fmt="d", cmap="Blues")
# plt.title("Neural Network Confusion Matix")
# plt.xlabel("Predicted")
# plt.ylabel("Actual")
# plt.savefig("output/plots/neural_network_confusion_matrix.png")
# plt.show()