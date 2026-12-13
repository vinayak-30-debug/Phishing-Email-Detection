# 🛡️ Phishing Email Detection using Machine Learning

A Machine Learning-based phishing email detection system developed using Python and Scikit-learn. This project classifies emails as **Safe** or **Phishing** by analyzing their textual content using **TF-IDF Vectorization** and multiple Machine Learning algorithms.

The project was developed as part of the **Thiranex Cybersecurity Internship** to demonstrate the application of Machine Learning in cybersecurity.

---

## 📑 Table of Contents

- [📌 Features](#-features)
- [🛠️ Technologies Used](#️-technologies-used)
- [📂 Project Structure](#-project-structure)
- [⚙️ Installation](#️-installation)
- [📁 Dataset](#-dataset)
- [🌐 Web Interface](#-web-interface)
- [🚀 Usage](#-usage)
- [📊 Machine Learning Models Compared](#-machine-learning-models-compared)
- [📈 Model Performance](#-model-performance)
- [📸 Results](#-results)
- [📚 Concepts Used](#-concepts-used)
- [🎯 Learning Outcomes](#-learning-outcomes)
- [🚀 Future Enhancements](#-future-enhancements)
- [⚠️ Disclaimer](#️-disclaimer)
- [👨‍💻 Author](#-author)
- [⭐ Support](#-support)

---

## 📌 Features

- 📧 Detects whether an email is **Safe** or **Phishing**
- 🧹 Data preprocessing and cleaning
- 🔤 TF-IDF text feature extraction
- 🤖 Trains and compares multiple ML algorithms
- 📊 Model evaluation using:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Confusion Matrix
- 🏆 Automatically selects the best-performing model
- 💾 Saves the trained model using Joblib
- ⚡ Interactive email prediction script
- 📈 Model accuracy comparison graph
- 📉 Confusion matrix visualization

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

---

## 📂 Project Structure

```
Phishing-Email-Detection/
│
├── dataset/
│   └── Phishing_Email.csv
│
├── model/
│   ├── phishing_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── screenshots/
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── app.py                    ← Streamlit web interface
├── utils/                    ← shared utilities
│   ├── __init__.py
│   ├── paths.py              ← central path configuration
│   └── data_loader.py        ← shared data loading & cleaning
│
├── train_model.py
├── test_model.py
├── phishing_detector.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/vinayak-30-debug/Phishing-Email-Detection.git

cd Phishing-Email-Detection
```

### 2. Create Virtual Environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📁 Dataset

This project uses the **Phishing Email Dataset**, containing legitimate and phishing email text. The source CSV has 18,650 rows. During loading, the project removes missing or invalid records, strips email text, excludes placeholder text (`empty`), removes duplicate email texts, and drops any email text associated with conflicting labels. In the current dataset, this leaves 17,521 unique emails (10,978 safe and 6,543 phishing).

Columns:

- Email Text
- Email Type

---

## 🌐 Web Interface

A Streamlit web app is included for browser-based predictions.

```bash
streamlit run app.py
```

On Windows, using the included virtual environment:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Features:
- Paste any email text and get an instant Safe / Phishing verdict
- Confidence breakdown (phishing probability, safe probability, risk meter)
- Safety tips shown when a phishing email is detected

---

## 🚀 Usage

### Train the Model

```bash
python train_model.py
```

On Windows, using the included virtual environment:

```powershell
.\venv\Scripts\python.exe train_model.py
```

The script will:

- Clean and deduplicate email text before creating the hold-out split
- Split the emails into training and test sets
- Fit TF-IDF inside each cross-validation fold and on the training set only, avoiding vocabulary leakage from the test set
- Compare Multinomial Naive Bayes, Logistic Regression, and Random Forest using weighted F1
- Report accuracy, weighted F1, ROC-AUC, precision, recall, and confusion matrices
- Save the best classifier and its training-fitted vectorizer
- Generate updated evaluation graphs in `screenshots/`

Cross-validation runs on the training partition. Exact repeated email text is deduplicated; near-duplicate messages are not currently detected. Run training again after updating the code to regenerate metrics, model files, and charts.

---

### Predict an Email

```bash
python phishing_detector.py
```

Example:

```
============================================================
       🛡️  Phishing Email Detector
============================================================

Paste the email text below.
When done, press Enter on a blank line:

Congratulations!
You have won $10,000.
Click here to claim your reward.

```

Output

```
============================================================
🚨 Result     : Phishing Email
📊 Confidence : 98.47%
============================================================
```

---

## 📊 Machine Learning Models Compared

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest Classifier

The best-performing model is selected by weighted F1 score, which accounts for both classes and their precision/recall balance.

---

## 📈 Model Performance

Run `python train_model.py` to generate current metrics. The values previously listed here came from an older split and training procedure, so they have been removed. The latest run prints the results in the terminal and updates the charts below.

---

## 📸 Results

### Model Accuracy Comparison

![Model Accuracy Comparison](screenshots/model_comparison.png)

---

### Confusion Matrix

![Confusion Matrix](screenshots/confusion_matrix.png)

## 📚 Concepts Used

- Machine Learning
- Text Classification
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Data Preprocessing
- Feature Extraction
- Model Evaluation
- Binary Classification
- Cybersecurity

---

## 🎯 Learning Outcomes

Through this project, I learned:

- Data preprocessing techniques
- Text feature extraction using TF-IDF
- Training and evaluating multiple ML models
- Comparing model performance
- Saving trained ML models
- Building a phishing email prediction system
- Applying Machine Learning in cybersecurity

---

## 🚀 Future Enhancements

- Deep Learning (LSTM/BERT)
- ~~Email URL analysis~~ ✅ Done — `utils/url_analyzer.py`
- Attachment scanning
- Real-time email monitoring
- ~~Web interface using Flask or Streamlit~~ ✅ Done — `app.py`
- Email header analysis
- API deployment

---


## 👨‍💻 Author

**Vinayak D**

Computer Science Engineering Student

Cybersecurity & Data Science Enthusiast

GitHub:
https://github.com/vinayak-30-debug



---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
