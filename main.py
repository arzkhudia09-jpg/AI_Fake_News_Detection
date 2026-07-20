from functions import (load_dataset,
clean_dataset, 
featured_dataset, 
logistic_regression, 
knn,
random_forest,
neural_network
)

def main():
    fake_df = "dataset/raw_dataset/Fake.csv"
    true_df = "dataset/raw_dataset/True.csv"

    # Loading Datasets
    combined_df = load_dataset(true_df, fake_df, "images/class_distribution.png")

    # Cleaning Datasets
    combined_df = clean_dataset(combined_df)

    # Featuring datasets: Spliting Dataset in Train Dataset and Test Dataset
    x_train, x_test, y_train, y_test = featured_dataset(combined_df)

    # Now apply algorithms

    # Logistic Regression
    # accuracy = logistic_regression(x_train, x_test, y_train, y_test, "output")

    # KNN
    # accuracy = knn(x_train, x_test, y_train, y_test, "output")

    # Random Forest
    accuracy = random_forest(x_train, x_test, y_train, y_test, "output")

    # Neural Network
    # accuracy = neural_network(x_train, x_test, y_train, y_test, "output")

    print("Accuracy: ", accuracy)

if __name__ == "__main__":
    main()