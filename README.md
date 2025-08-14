# SMS Spam Shield - Machine Learning Application

## 📝 Project Overview
A Streamlit-based web application that classifies SMS messages as spam or legitimate (ham) using a Multinomial Naive Bayes classifier. The model was trained on a dataset of 5,574 SMS messages with 87.28% accuracy.

## 🚀 Features
- **Modern UI**: Clean interface with animations and responsive design
- **Real-time classification**: Instantly analyzes messages
- **Sample messages**: Pre-loaded examples for quick testing
- **Confidence scores**: Shows prediction certainty
- **Mobile-friendly**: Works on all device sizes

## ⚙️ Technical Stack
- **Machine Learning**: Multinomial Naive Bayes classifier
- **NLP Processing**: TF-IDF vectorization with NLTK preprocessing
- **Web Framework**: Streamlit
- **Dependencies**: 
  - Python 3.7+
  - scikit-learn, pandas, nltk, joblib
  - Full list in `requirements.txt`

## 🚀 Getting Started

### Installation
```bash
git clone https://github.com/ShubhamMallick/Spam_Detector_Web_App.git
cd Spam_Detector_Web_App
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK resources:
```bash
python -c "import nltk; nltk.download('stopwords')"
```

## 🏃 Running the Application
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 🧠 Model Training
The machine learning model is trained in `train.ipynb` which:
1. Loads and preprocesses the SMS dataset
2. Performs TF-IDF vectorization
3. Trains a Multinomial Naive Bayes classifier
4. Evaluates performance with accuracy metrics and confusion matrix
5. Saves the model as `model.joblib` and vectorizer as `vectorizer.joblib`

To retrain the model:
1. Open `train.ipynb` in Jupyter
2. Run all cells
3. The new model will be saved automatically

## 📂 Project Structure
```
Spam_Detector/
├── app.py              # Streamlit application
├── train.ipynb         # Model training notebook
├── model.joblib        # Trained ML model
├── vectorizer.joblib   # TF-IDF vectorizer
├── spam.csv            # Original dataset
├── requirements.txt    # Python dependencies
├── push.ps1            # GitHub deployment script
└── README.md           # This file
```

## 📊 Dataset
The `spam.csv` dataset contains:
- 5,574 SMS messages
- Two columns: `label` (ham/spam) and `message`
- Originally from the UCI Machine Learning Repository

## 📜 License
MIT License - see [LICENSE](LICENSE) for details

## 🤝 Contributing
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a pull request

## 🌐 GitHub Repository
Find this project on GitHub: [Spam_Detector_Web_App](https://github.com/ShubhamMallick/Spam_Detector_Web_App.git)
