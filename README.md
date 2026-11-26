# MessageIQ — SMS Spam Detection

MessageIQ is a machine learning project that classifies SMS messages as spam or legitimate (ham).

## Features

- Classifies SMS messages as spam or ham.
- Provides a simple Streamlit interface.
- Includes sample messages for testing.
- Displays prediction results instantly.

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- NLTK
- TF-IDF Vectorization
- Multinomial Naive Bayes

## Project Structure

```text
MessageIQ/
├── data/
│   └── SMSSpamCollection
├── notebooks/
│   └── spam_detection.ipynb
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Download or clone the project.
2. Open the project folder in VS Code.
3. Install the required libraries:

   `pip install -r requirements.txt`

4. Run the Streamlit application:

   `streamlit run app.py`

## How It Works

1. The user enters an SMS message.
2. The message is converted to lowercase, split into words, and stemmed.
3. TF-IDF converts the processed message into numerical features.
4. The trained Multinomial Naive Bayes model predicts spam or ham.
5. The prediction is displayed in the Streamlit interface.