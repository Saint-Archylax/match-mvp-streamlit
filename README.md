# Dota 2 Match Outcome and MVP Prediction Using Machine Learning

Machine learning project that analyzes Dota 2 match data to perform two esports analytics tasks:

1. **Match Outcome Prediction** – Predicts whether the Radiant team wins or loses based on match statistics.
2. **Most Valuable Player (MVP) Prediction** – Identifies the player most likely to be the MVP using individual performance metrics.

The project compares three machine learning algorithms: **Logistic Regression**, **Decision Tree**, and **Random Forest**, using match-level and player-level statistics from a public Dota 2 dataset.

## Features

### Match Outcome Prediction

* Predicts match winners using team-level statistics
* Evaluates multiple machine learning models
* Compares performance using standard classification metrics
* Analyzes the impact of feature selection on prediction accuracy

### MVP Prediction

* Creates a custom MVP scoring system
* Classifies players as MVP or Non-MVP
* Uses player performance statistics such as:

  * Kills
  * Deaths
  * Assists
  * Gold
  * Hero Damage
  * Tower Damage
  * Experience Per Minute
* Evaluates model effectiveness in identifying high-impact players

### Interactive Web Application

* Streamlit-based interface
* Allows users to input match and player statistics
* Generates real-time predictions using trained models

## Dataset

The project uses the public Dota 2 Matches Dataset from Kaggle:

* Match-level statistics
* Player-level statistics
* 50,000 matches
* 500,000 player records

Dataset Source:
https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches

## Machine Learning Models

* Logistic Regression
* Decision Tree
* Random Forest

## MVP Scoring Formula

The MVP label was generated using a custom scoring formula:

Score = Kills + (0.5 × Assists) − Deaths + (0.0001 × Hero Damage) + (0.0002 × Tower Damage)

The player with the highest score in each match is labeled as the MVP.

## Results

### Match Outcome Prediction

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 99.11%   |
| Decision Tree       | 99.31%   |
| Random Forest       | 99.43%   |

**Best Model:** Random Forest (99.43%)

### MVP Prediction

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 94.79%   |
| Decision Tree       | 92.41%   |
| Random Forest       | 94.68%   |

**Best Model:** Logistic Regression (94.79%)

### Reduced Feature Experiment

When strong building-related features (tower and barracks status) were removed:

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 52.91%   |
| Decision Tree       | 51.32%   |
| Random Forest       | 51.25%   |

This demonstrates that final-game building statistics are highly influential for match outcome prediction.

## Technologies Used

* Python
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Streamlit
* Jupyter Notebook

## Project Structure

* **data/** – Dataset files
* **notebooks/** – Data preprocessing, training, and evaluation notebooks
* **models/** – Trained machine learning models
* **app/** – Streamlit web application
* **results/** – Evaluation reports and confusion matrices

## Key Findings

* Random Forest achieved the highest accuracy for match outcome prediction.
* Logistic Regression achieved the highest accuracy for MVP prediction.
* Building-related features strongly influence match outcome classification.
* Player statistics can effectively identify MVP candidates using machine learning.
* Simple machine learning models can provide valuable insights for esports analytics.

## Future Improvements

* Use draft-phase and early-game statistics for realistic win prediction.
* Incorporate real MVP labels from professional matches.
* Address class imbalance using oversampling and class weighting techniques.
* Explore advanced models such as XGBoost, LightGBM, and Neural Networks.
* Integrate live match data for real-time esports analytics.
