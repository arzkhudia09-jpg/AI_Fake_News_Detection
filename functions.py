import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def load_dataset(path_true, path_fake, path_save):
    fake_df = pd.read_csv(path_fake)
    true_df = pd.read_csv(path_true)

    # Labels
    fake_df["label"] = 0
    true_df["label"] = 1

    # Merge datasets
    combined_df = pd.concat([fake_df, true_df], ignore_index=True)

    # Visualisation
    sns.countplot(x="label", data=combined_df)
    plt.title("Fake vs True News distribution")
    plt.xlabel("Lable")
    plt.ylabel("count")
    plt.savefig(path_save)
    plt.show()

    return combined_df



# Cleaning function
def clean_dataset(combined_df):
    from nltk.corpus import stopwords

    # droping duplicate
    combined_df = combined_df.drop_duplicates()
    combined_df["article_length"] = combined_df["text"].apply(len)

    # filter to filter out short articles
    combined_df = combined_df[combined_df["article_length"] >= 50]

    stop_words = set(stopwords.words("english"))

    def clean_text(text):

        text = str(text).lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"www\S+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        tokens = text.split()
        tokens = [
            word
            for word in tokens
            if word not in stop_words
        ]

        return " ".join(tokens)

    # Making final text column

    combined_df["content"] = (combined_df["title"] + " " + combined_df["text"])

    combined_df["cleaned_content"] = (combined_df["content"].apply(clean_text))

    # Saving cleaned dataset
    combined_df.to_csv("dataset/cleaned_dataset/cleaned.csv", index=False)
    return combined_df

# Creating feature matrix
def featured_dataset(combined_df):
    vectorizer = TfidfVectorizer(max_features = 5000)

    x = vectorizer.fit_transform(combined_df["cleaned_content"])
    y = combined_df["label"]

    # Applying train_test_split
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42, stratify = y)

    # Verifying split
    # print("Training shape: \n", x_train.shape)
    # print("Testing shape: \n", x_test.shape)
    return x_train, x_test, y_train, y_test


# Plot confusion Matrix function
def visualize(cm, title, path):
    # Visualizing confusion matrix
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(path)
    plt.show()
    return

# Algorithm functions

# Applying logistic regression
def logistic_regression(x_train, x_test, y_train, y_test,path):
    logreg = LogisticRegression(max_iter = 1000, random_state = 42)
    logreg.fit(x_train, y_train)
    y_pred = logreg.predict(x_test)

    # Evaluating model
    print("============= LogisticRegression Results =============")
    accuracy = accuracy_score(y_test, y_pred)
    print("Classification report: \n", classification_report(y_test, y_pred))

    # Adding confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matiax of Logistic Regression: \n", cm)

    # Visualizing confusion matrix
    path = path + "/logistic_regression_confusion_matrix.png"
    visualize(cm, "LogisticRegression Confusion Matix", path)
    return accuracy


# Applying KNN 
def knn(x_train, x_test, y_train, y_test, path):
    knn = KNeighborsClassifier(n_neighbors = 5)

    knn.fit(x_train, y_train)
    knn_pred = knn.predict(x_test)

    # Evaluation
    print("========= KNN Results =========")
    accuracy = accuracy_score(y_test, knn_pred)
    print("Classification Report of KNN: ", classification_report(y_test, knn_pred))

    # Adding confusion matrix
    knn_cm = confusion_matrix(y_test, knn_pred)
    print("Confusion Matiax: \n", knn_cm)

    # Visualizing confusion matrix
    path = path + "/knn_confusion_matrix.png"
    visualize(knn_cm, "KNN Confusion Matix", path)
    return accuracy

# Applying Random Forest
def random_forest(x_train, x_test, y_train, y_test, path):
    rf = RandomForestClassifier(n_estimators = 100, random_state = 42, n_jobs = -1)
    rf.fit(x_train, y_train)
    rf_pred = rf.predict(x_test)

    # Evaluation
    print("=========== Random Forest Results ===========")
    accuracy =  accuracy_score(y_test, rf_pred)
    print("Classification Report: ", classification_report(y_test, rf_pred))

    # confusion matix
    rf_cm = confusion_matrix(y_test, rf_pred)
    print("Confusion Matrix Of Random Forest:\n",rf_cm)

    # Visualizing confusion matrix
    path = path + "/random_forest_confusion_matrix.png"
    visualize(rf_cm, "Random Forest Confusion Matix", path)
    return accuracy


# Applying Nueral network
def neural_network(x_train, x_test, y_train, y_test, path):

    mlp = MLPClassifier(hidden_layer_sizes = (100,), max_iter = 300, random_state = 42)
    mlp.fit(x_train, y_train)
    mlp_pred = mlp.predict(x_test)

    # Evaluation
    print("=========== Neural Network Result ===========")
    accuracy = accuracy_score(y_test, mlp_pred)
    print("Classification Report: ", classification_report(y_test, mlp_pred))

    # confusion matrix
    mlp_cm = confusion_matrix(y_test, mlp_pred)
    print("Confusion Matrix of Neural Network: \n", mlp_cm)

    # Visualizing confusion matrix
    path = path + "/neural_network_confusion_matrix.png"
    visualize(mlp_cm, "Neural Network Confusion Matix", path)
    return accuracy

