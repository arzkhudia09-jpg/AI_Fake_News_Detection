# AI-Based Fake News Detection

An AI and Natural Language Processing (NLP) project developed during the **IICT 45-Day Summer Internship**. The project analyzes news article text, identifies misleading patterns, and classifies each article as **fake (0)** or **real (1)**.

## Project Overview

Fake news can spread misinformation and influence public opinion. This project compares four machine learning models trained on news article text and evaluates each approach using accuracy, precision, recall, F1-score, and confusion matrices.

The implemented models are:

- Logistic Regression
- K-Nearest Neighbors
- Random Forest
- Neural Network (MLPClassifier)

## Intern Details

- **Program:** IICT 45-Day Summer Internship
- **Project Type:** Machine Learning / NLP
- **Domain:** Information Verification
- **Task:** Binary news article classification
- **Developer:** Arz

## Dataset

The project uses the Fake and Real News Dataset with the following combined columns:

| Column | Description |
|---|---|
| `title` | Headline of the news article |
| `text` | Full article text |
| `label` | Target class: `1` for real news and `0` for fake news |

The original dataset contained 44,898 records:

| Dataset | Records |
|---|---:|
| Fake news | 23,481 |
| Real news | 21,417 |
| Total | 44,898 |

Before training, the project removes duplicate records and articles with fewer than 50 characters. The dataset contains 43,853 records after cleaning.

Place the dataset files at:

```text
dataset/raw_dataset/Fake.csv
dataset/raw_dataset/True.csv
```

The dataset is not included in every clone of this repository. Download `Fake.csv` and `True.csv` from the Fake and Real News Dataset and place them in `dataset/raw_dataset/` before running the project.

## Methodology

### 1. Data Loading

The project loads both CSV files with Pandas, adds binary labels, and combines them into a single dataset.

### 2. Text Cleaning

The cleaning pipeline:

- Removes duplicate records
- Filters articles shorter than 50 characters
- Combines the title and article text
- Converts text to lowercase
- Removes URLs
- Removes numbers and special characters
- Removes English stopwords

### 3. Feature Extraction

The cleaned article text is converted into numerical features using **TF-IDF** (`TfidfVectorizer`) with a maximum of 5,000 features.

### 4. Train-Test Split

The data is split into:

- 80% training data
- 20% testing data

A fixed `random_state=42` and stratified splitting are used to ensure reproducible results.

### 5. Model Training and Evaluation

The project trains four models and measures:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Model Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.07% | 99.00% | 99.00% | 99.00% |
| K-Nearest Neighbors | 72.92% | 66.00% / 93.00% | 96.00% / 48.00% | 79.00% / 63.00% |
| **Random Forest** | **99.83%** | **100.00%** | **100.00%** | **100.00%** |
| Neural Network | 99.20% | 99.00% | 99.00% | 99.00% |

**Random Forest achieved the highest accuracy, precision, recall, and F1-score.** Logistic Regression and the Neural Network also produced strong results, while KNN was less effective in the high-dimensional TF-IDF feature space.

## Confusion Matrix

The Random Forest confusion matrix shows:

- 4,519 fake news articles correctly classified
- 4,237 real news articles correctly classified
- 10 fake news articles classified as real
- 5 real news articles classified as fake

![Random Forest Confusion Matrix](output/random_forest_confusion_matrix.png)

## Sample Visualizations

### Model Accuracy Comparison

![Model Accuracy Comparison](images/model_accuracy_comparison.png)

### Class Distribution

![Fake vs Real News Distribution](images/class_distribution.png)

## Project Structure

```text
AI_Fake_News_Detection/
|-- main.py                  # Modular workflow entry point
|-- functions.py             # Loading, cleaning, modeling, and plotting functions
|-- raw_main.py              # Additional experimental and exploratory script
|-- requirements.txt         # Project dependencies file
|-- dataset/
|   |-- raw_dataset/
|   |   |-- Fake.csv
|   |   `-- True.csv
|   `-- cleaned_dataset/
|       `-- cleaned.csv
|-- images/
|   `-- class_distribution.png
|   `-- model_accuracy_comparison.png
|-- output/
|   |-- *_confusion_matrix.png
|-- report/
|   |-- IEEE_Report.pdf
|   `-- report_notes.txt
`-- Project Details/
    `-- project_work_1.pdf
```

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow scripts for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

The first run also requires the NLTK English stopword list:

```python
import nltk
nltk.download("stopwords")
```

### 3. Prepare directories

Create the required dataset and output folders if they do not already exist:

```powershell
New-Item -ItemType Directory -Force dataset\raw_dataset,dataset\cleaned_dataset,images,output
```

Place `Fake.csv` and `True.csv` in `dataset\raw_dataset`.

## Usage

From the project root, run the complete default training script:

```powershell
python main.py
```

The default script loads and cleans the datasets, creates TF-IDF features, trains the Random Forest model, prints the accuracy, and saves the confusion matrix.

The modular functions in `functions.py` can also train the other available models. Uncomment the desired model call in `main.py`:

```python
# accuracy = logistic_regression(x_train, x_test, y_train, y_test, "output")
# accuracy = knn(x_train, x_test, y_train, y_test, "output")
accuracy = random_forest(x_train, x_test, y_train, y_test, "output")
# accuracy = neural_network(x_train, x_test, y_train, y_test, "output")
```

## Generated Outputs

Running the project creates or updates:

- `dataset/cleaned_dataset/cleaned.csv`
- `images/class_distribution.png`
- `images/model_accuracy_comparison.png`
- `output/random_forest_confusion_matrix.png`
- Confusion matrices for the other selected models

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

## Limitations

- The system performs static text-based classification and cannot verify whether a claim is factual.
- Accuracy may vary when processing articles that differ from the training dataset.
- The model may learn patterns associated with specific sources or publication styles.
- The saved results are evaluation results and do not include a deployed web or news verification interface.

## Conclusion

The project demonstrates that machine learning and NLP can effectively classify fake and real news text. After cleaning and TF-IDF vectorization, Random Forest provided the best overall performance for this dataset, achieving 99.83% accuracy.

Logistic Regression and the Neural Network also achieved excellent results. KNN demonstrated that distance-based methods can be less effective for high-dimensional text features.

## Report

The detailed internship report is available in [report/IEEE_Report.pdf](report/IEEE_Report.pdf).
