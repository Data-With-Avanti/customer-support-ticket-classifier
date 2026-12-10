# Customer Support Ticket Classifier

# Customer Support Ticket Classification using NLP

## Project Overview

Customer support teams receive a large number of queries every day. Manually reviewing and assigning each ticket to the appropriate department can be time-consuming and inefficient.

This project uses **Natural Language Processing (NLP) and Machine Learning** to automatically classify customer support tickets into their respective support categories based on the ticket subject and description.

The objective is to explore text classification techniques, compare different machine learning algorithms, and evaluate their effectiveness in automating ticket categorization.

## Objectives

- Preprocess and clean customer support ticket data.
- Convert textual data into numerical features using TF-IDF.
- Train and compare multiple machine learning classification models.
- Evaluate model performance using standard classification metrics.
- Visualize category distribution and model performance.
- Predict the category of a new customer support ticket.

## Dataset

The project uses the [Multilingual Customer Support Tickets dataset](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets).

The English-language records are selected for this experiment.

**Features used:**
- `subject` – Subject of the customer support ticket.
- `body` – Detailed description of the customer's issue.
- `queue` – Target category used for classification.

## Methodology

### 1. Data Preprocessing
- Selected English-language tickets.
- Handled missing values.
- Combined ticket subjects and descriptions.
- Converted text to lowercase.
- Removed URLs, special characters and unnecessary spaces.
- Removed duplicate and conflicting ticket records.
- Retained categories with sufficient training examples.

### 2. Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) is used to convert textual information into numerical representations.

The improved model combines:
- **Word-level TF-IDF:** Captures individual words and word sequences.
- **Character-level TF-IDF:** Captures character patterns and variations in text.

### 3. Machine Learning Models

Three approaches are evaluated:

1. Logistic Regression
2. Linear Support Vector Machine (Linear SVM)
3. Hybrid TF-IDF with Tuned Linear SVM

GridSearchCV is used to tune the Linear SVM hyperparameters.

### 4. Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Visualizations

The project includes visual analysis to understand the dataset and model performance:

- Ticket category distribution
- Model performance comparison
- Confusion matrix
- Correct vs. incorrect predictions
- Actual vs. predicted category distribution
- Important words and character features influencing classification

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Kaggle Notebooks

## Results

The initial model comparison achieved approximately **69% accuracy with Linear SVM**.

The final model's performance is evaluated using the same test dataset, allowing comparison across accuracy, precision, recall and F1-score.

The results demonstrate how NLP-based machine learning can help automate customer support ticket categorization, while also highlighting the challenges of classifying tickets with overlapping descriptions.

## Future Improvements

- Experiment with advanced NLP techniques such as Word2Vec and transformer-based embeddings.
- Explore additional classification algorithms.
- Improve classification performance through better feature engineering.
- Develop an interactive interface for real-time ticket classification.
- Extend the system to support multiple languages.

## Conclusion

This project demonstrates an end-to-end NLP-based text classification workflow, from dataset preprocessing and feature extraction to model training, evaluation and visualization.

It provides practical insight into applying machine learning to a real-world customer support automation problem.

<img width="1137" height="537" alt="image" src="https://github.com/user-attachments/assets/230d0490-df1b-48b3-bfa9-17bc303bba58" />
<img width="1121" height="566" alt="image" src="https://github.com/user-attachments/assets/e5883f9e-8c6a-44b3-8c7e-bd6ff58d6dc3" />
