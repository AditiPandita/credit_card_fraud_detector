# 💳 Credit Card Fraud Detection System

A Machine Learning-based application designed to detect fraudulent credit card transactions by analyzing transaction patterns and classifying them as legitimate or fraudulent. The system utilizes data preprocessing, feature engineering, and predictive modeling techniques to improve fraud detection accuracy and assist financial institutions in identifying suspicious activities.

---

## 🚀 Features

- 💳 Detect fraudulent credit card transactions
- 📊 Data preprocessing and cleaning
- ⚙️ Feature engineering and normalization
- 🤖 Machine Learning-based classification
- 📈 Model evaluation using performance metrics
- 📉 Fraud probability prediction
- 📋 Visual analysis of transaction data
- 💾 Efficient handling of large transaction datasets

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Machine Learning Libraries
- Scikit-learn
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn

### Development Environment
- Jupyter Notebook
- VS Code

### Version Control
- Git
- GitHub

---

## 📂 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── dataset/
│   └── creditcard.csv
│
├── notebooks/
│   └── FraudDetection.ipynb
│
├── models/
│   └── trained_model.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   └── utils.py
│
├── images/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### Clone the Repository

```bash
git clone https://github.com/AditiPandita/Credit-Card-Fraud-Detection.git
```

```bash
cd Credit-Card-Fraud-Detection
```

---

### Create a Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Run the Project

```bash
python train_model.py
```

For prediction:

```bash
python predict.py
```

---

## 📊 Dataset

The project uses the **Credit Card Fraud Detection Dataset**, which contains anonymized credit card transactions. The dataset includes both fraudulent and legitimate transactions and is highly imbalanced, making fraud detection a challenging classification problem.

---

## 🔍 Workflow

1. Load transaction dataset
2. Clean and preprocess data
3. Handle missing values (if any)
4. Perform feature scaling
5. Split data into training and testing sets
6. Train Machine Learning model
7. Evaluate model performance
8. Predict fraudulent transactions

---

## 📈 Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

---

## 💻 Core Functionalities

- Data preprocessing
- Feature engineering
- Fraud classification
- Transaction prediction
- Performance visualization
- Model evaluation

---

## 📈 Future Enhancements

- Deep Learning-based fraud detection
- Real-time transaction monitoring
- Web dashboard for visualization
- Explainable AI (XAI)
- API deployment using FastAPI
- Cloud deployment
- Integration with banking systems

---

## 🎯 Applications

- Banking
- Digital Payments
- Financial Institutions
- E-commerce Platforms
- Online Payment Gateways
- Risk Management Systems

---

## 📸 Screenshots

Include screenshots of:

- Data Visualization
- Correlation Heatmap
- Model Accuracy
- Confusion Matrix
- Prediction Output

---

## 🤝 Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Added new feature"
```

4. Push the branch

```bash
git push origin feature-name
```

5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License.

---

## 👩‍💻 Author

**Aditi Pandita**

B.Tech Information Technology  
Vishwakarma Institute of Technology, Pune

📧 Email: aditipandita2216@gmail.com

GitHub: https://github.com/AditiPandita

LinkedIn: https://www.linkedin.com/in/aditipandita

---

## ⭐ Support

If you found this project helpful, please consider giving it a ⭐ on GitHub.
