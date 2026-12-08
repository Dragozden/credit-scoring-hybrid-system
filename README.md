# Hybrid-Based Decision Rule System

## Project Overview
In many business and clinical contexts, machine learning models must be both highly accurate and strictly interpretable. Black-box models often fail to meet compliance and transparency requirements. This project addresses this challenge by focusing on rule-based machine learning systems. 

The primary objective was the development, implementation, and rigorous comparison of multiple rule-based models. The core deliverable of this research is the design of a **custom hybrid rule system** that combines various analytical approaches to optimize decision-making boundaries while maintaining high interpretability.

## Technologies and Tools
* **Language:** Python 3.x
* **Libraries:** Pandas, Scikit-Learn, NumPy
* **Environment:** Jupyter Notebook / Google Colab

## Methodology

### 1. Exploratory Data Analysis & Preprocessing
Before model construction, the dataset underwent a comprehensive preprocessing pipeline to ensure optimal input quality for rule extraction:
* **Data Cleaning:** Identification and handling of missing values and outliers.
* **Feature Engineering:** Transformation of variables to highlight underlying data distributions suitable for rule-based splits.
* **Encoding & Scaling:** Standardizing numerical features and encoding categorical variables using Scikit-Learn pipelines.

### 2. Baseline Rule-Based Modeling
To establish a performance benchmark, standard rule-based algorithms (such as Decision Trees/CART methodologies) were implemented. These models served as the baseline to evaluate the effectiveness of the custom hybrid approach.

### 3. Custom Hybrid Rule Implementation
The core innovation of this project is the custom hybrid model. 
* **Design:** It integrates multiple analytical rules and heuristic conditions rather than relying on a single algorithmic approach.
* **Mechanism:** The system evaluates data instances through a cascading set of decision rules, combining the strengths of different analytical techniques to reduce classification errors and handle edge cases that traditional single-tree models misclassify.

### 4. Model Evaluation and Comparative Analysis
The models were evaluated using a robust validation strategy. The comparative analysis focused on standard classification metrics:
* **Accuracy:** To measure overall correctness.
* **Precision & Recall:** Critical for understanding the model's performance on imbalanced segments of the data.
* **F1-Score:** To provide a harmonic mean of precision and recall.
* **Interpretability Trade-off:** A qualitative assessment of how easily domain experts can understand the generated rules.

## How to Run the Notebook

1. **Clone the repository:**
    ```bash
    git clone https://github.com/Dragozden/credit-scoring-hybrid-system.git
    cd credit-scoring-hybrid-system
    ```

2. **Set up the environment:**
    It is recommended to use a virtual environment. Install the necessary dependencies:
    ```bash
    pip install pandas numpy scikit-learn jupyter
    ```

3. **Launch Jupyter Notebook:**
    Navigate to the project directory and start the Jupyter environment to view and execute the `.ipynb` file:
    ```bash
    jupyter notebook
    ```
    *(Alternatively, the notebook can be imported directly into Google Colab).*

## Key Findings
* The project explores the trade-off between predictive accuracy and rule transparency by comparing a custom hybrid decision-rule approach with baseline models.
* Consult the notebook for the experimental results and evaluation context. No production deployment or independent validation is claimed.

## Future Scope
* **Algorithmic Optimization:** Refactoring the custom hybrid rule logic into a standalone, reusable Python class adhering to the Scikit-Learn `BaseEstimator` API for seamless integration into standard ML pipelines.
* **Scalability Testing:** Evaluating the hybrid model's execution time and memory complexity on larger, high-dimensional datasets.
