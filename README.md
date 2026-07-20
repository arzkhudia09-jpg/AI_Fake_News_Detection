# AI-Powered Fake News Detection Using Text Classification

## Overview

This project uses Natural Language Processing (NLP) and Machine Learning techniques to classify news articles as Fake or Real.

The system performs:

- Data Cleaning
- Text Preprocessing
- TF-IDF Feature Extraction
- Machine Learning Classification
- Model Comparison

## Dataset

Source:
Fake.csv and True.csv

Total Records: 44,898

After Cleaning:
43,853 records

## Technologies Used

- Python
- Pandas
- Scikit-Learn
- NLTK
- Matplotlib
- Seaborn

## Machine Learning Models

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Random Forest
4. Neural Network (MLP)

## Results

| Model | Accuracy |
|---------|---------|
| KNN | 72.92% |
| Logistic Regression | 99.07% |
| Neural Network | 99.20% |
| Random Forest | 99.83% |

Best Model:
Random Forest (99.83%)

## Project Structure

dataset/
images/
output/
functions.py
main.py

## How to Run

python main.py