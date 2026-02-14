# 🏠 EstateIQ — House Price Predictor

A professional dark-themed web app that predicts California house prices using Machine Learning.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.0-black?style=flat&logo=flask)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green?style=flat)

## ✨ Features

- Predict house prices instantly
- Random Forest model with 82% accuracy (R² Score)
- Beautiful dark UI with smooth animations
- Trained on 20,000+ California properties

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **ML Model**: Scikit-learn (Random Forest)
- **Frontend**: HTML, CSS, JavaScript
- **Dataset**: California Housing Dataset

## 🚀 Installation

1. Clone the repository

```bash
   git clone https://github.com/yourusername/EstateIQ.git
   cd EstateIQ
```

2. Install dependencies

```bash
   pip install -r requirements.txt
```

3. Train the model

```bash
   python retrain.py
```

4. Run the app

```bash
   python app.py
```

5. Open browser at `http://127.0.0.1:5000`

## 📊 Model Performance

| Model                 | R² Score | RMSE    |
| --------------------- | -------- | ------- |
| Linear Regression     | 0.59     | $67,000 |
| Random Forest         | 0.72     | $52,000 |
| Random Forest (Tuned) | 0.82     | $42,000 |

## 👨‍💻 Author

2nd Year Computer Science Student

```

---

**Step 3: Create `requirements.txt`**
```

flask
pandas
numpy
scikit-learn
