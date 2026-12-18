# SMS Shield – AI-Based SMS Spam Detection

## Project Overview
SMS Shield is a Machine Learning web application that classifies SMS messages as **SPAM** or **LEGITIMATE**. It helps users identify suspicious and unwanted messages using Natural Language Processing and Machine Learning.

## Objectives
- Detect spam and fraudulent SMS messages.
- Classify messages automatically using Machine Learning.
- Provide a simple and user-friendly web interface.
- Demonstrate an end-to-end ML workflow from preprocessing to prediction.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Flask
- HTML
- CSS
- Joblib

## Machine Learning Workflow
1. Load the SMS Spam Collection dataset.
2. Clean and preprocess text messages.
3. Convert text into numerical features using TF-IDF.
4. Train a Multinomial Naive Bayes classifier.
5. Evaluate model performance using accuracy, precision, recall, and F1 score.
6. Save the trained model using Joblib.
7. Deploy the model through a Flask web application.

## Model Evaluation

### Original Dataset Test Results
- Accuracy: 98.16%
- Precision: 97.46%
- Recall: 87.79%
- F1 Score: 92.37%

### Additional Unseen Message Test
- Accuracy: 90%
- Precision: 100%
- Recall: 80%
- F1 Score: 88%

Note: The additional test used 20 manually created messages. These results are preliminary and should not be interpreted as a reliable measure of real-world performance.

## Project Features
- SMS text input
- Automated spam detection
- Legitimate message identification
- Flask-based web interface
- Saved ML model for predictions

## Project Structure
```text
SMS_Spam_Detection/
├── dataset/
│   └── spam.csv
├── models/
│   └── spam_model.pkl
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   └── evaluate_unseen.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/TrishaMallaiah/SMS_Spam_Detection.git
```

### 2. Open the project folder
```bash
cd SMS_Spam_Detection
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Flask application
```bash
python app.py
```

### 5. Open in browser
```text
http://127.0.0.1:5000
```

## Future Enhancements
- Improve spam recall using more diverse real-world SMS data.
- Add confidence scores for predictions.
- Improve model evaluation using larger unseen test datasets.
- Deploy the application online.

## Author
Trisha Mallaiah Doragolla

## GitHub Repository
https://github.com/TrishaMallaiah/SMS_Spam_Detection
