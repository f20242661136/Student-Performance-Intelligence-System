\# Student Performance Intelligence System



An end-to-end Machine Learning project that analyzes student academic data, predicts final grades, identifies potential academic risk, and explores student groups using unsupervised learning.



\## Features



\- \*\*Grade Prediction:\*\* Predicts students' final grades using regression.

\- \*\*Academic Risk Detection:\*\* Classifies students as At Risk or Not At Risk.

\- \*\*Risk Probability:\*\* Estimates the probability of belonging to the at-risk class.

\- \*\*Student Clustering:\*\* Uses K-Means to explore student groups.

\- \*\*Web Application:\*\* Interactive interface built using Flask.



\## Machine Learning Algorithms



\### Regression

\- Linear Regression

\- Decision Tree Regressor

\- Random Forest Regressor

\- Gradient Boosting Regressor



\### Classification

\- Logistic Regression

\- Decision Tree Classifier

\- Random Forest Classifier



\### Clustering

\- K-Means

\- PCA for dimensionality reduction and visualization



\## Technologies



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Matplotlib and Seaborn

\- Flask

\- HTML and CSS

\- Joblib



\## Dataset



Source: \[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)



The dataset contains academic, demographic, family, and social information collected from two Portuguese schools.



\## Model Evaluation



Regression, classification, and clustering were evaluated using appropriate metrics, including:



\- MAE, RMSE, R²

\- Accuracy, Precision, Recall, F1-score

\- Silhouette Score and Davies-Bouldin Index



The baseline Random Forest regression model achieved:



\- MAE: 2.99

\- RMSE: 3.75

\- R²: 0.314



The balanced Logistic Regression classifier achieved approximately 0.60 F1-score for the at-risk class.



K-Means clustering achieved a silhouette score of approximately 0.066, indicating weak cluster separation.



\## Installation



1\. Clone the repository.

2\. Create and activate a Python virtual environment.

3\. Install dependencies:



```bash

pip install -r requirements.txt

```



4\. Run the application from the project root:



```bash

python app/app.py

```



5\. Open the local Flask address shown in the terminal.



\## Important Limitations



\- Predictions are estimates, not guaranteed academic outcomes.

\- The dataset comes from Portuguese schools and may not generalize to other education systems.

\- Clusters are exploratory and have weak separation.

\- The models should not be used as the sole basis for consequential decisions about students.



\## License and Attribution



Dataset: UCI Student Performance Dataset, CC BY 4.0.



This project is intended for educational and research purposes.

