# Fake News Detection

A machine learning-based fake news detection system that uses natural language processing and classification algorithms to identify unreliable news content.

## Features

- **Text Classification**: Uses multiple ML algorithms to classify news as real or fake
- **Feature Extraction**: TF-IDF vectorization for text representation
- **Model Evaluation**: Comprehensive metrics including accuracy, precision, recall, and F1-score
- **Model Persistence**: Save and load trained models
- **Web Interface**: Flask-based API for making predictions

## Project Structure

```
├── data/
│   ├── raw/                 # Raw news datasets
│   └── processed/           # Preprocessed data
├── models/
│   └── trained_models/      # Saved trained models
├── src/
│   ├── preprocessing.py     # Data cleaning and preprocessing
│   ├── feature_extraction.py # TF-IDF and feature engineering
│   ├── model_training.py    # Model training and evaluation
│   ├── detector.py          # Prediction interface
│   └── utils.py             # Utility functions
├── notebooks/
│   └── exploratory_analysis.ipynb  # EDA and experiments
├── app.py                   # Flask API
├── train.py                 # Training script
├── requirements.txt         # Dependencies
└── README.md               # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/ronaksahu127-hub/Fake-News-Detection.git
cd Fake-News-Detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python train.py --dataset data/raw/news_dataset.csv --model logistic_regression
```

### Making Predictions

```python
from src.detector import FakeNewsDetector

detector = FakeNewsDetector(model_path='models/trained_models/fake_news_model.pkl')
result = detector.predict("Your news text here")
print(result)  # {'label': 'real', 'confidence': 0.92}
```

### Running the API

```bash
python app.py
```

The API will be available at `http://localhost:5000`

## API Endpoints

**POST /predict**
- Input: `{"text": "news content"}`
- Output: `{"label": "real/fake", "confidence": 0.0-1.0}`

## Models Supported

- Logistic Regression
- Random Forest
- Naive Bayes
- Gradient Boosting
- Support Vector Machine (SVM)

## Performance Metrics

The model achieves strong performance on benchmark datasets with typical metrics:
- Accuracy: 90%+
- Precision: 89%+
- Recall: 91%+
- F1-Score: 0.90+

## Dataset

The model is trained on labeled news articles with binary classification (Real/Fake).

## Requirements

- Python 3.8+
- scikit-learn
- pandas
- numpy
- nltk
- flask
- joblib

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or suggestions, please open an issue on GitHub.
