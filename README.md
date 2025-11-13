# 👁️ Diabetic Retinopathy Detection with Machine Learning and Web Interface

This project detects **diabetic retinopathy** from retinal images using both classical machine learning and deep learning techniques. It also includes a **Django-based web interface** that allows users to upload images and get predictions interactively.

---

## 📁 Project Structure

```

├── assets/                  # Visuals for documentation
├── retinopathy_web/         # Django web interface
│   ├── detector/            # ML logic connected to web
│   ├── retina\_detection/    # Django app configuration
│   ├── media/               # Uploaded images
│   ├── models/              # Web app-specific models
│   ├── db.sqlite3           # Django database
│   └── manage.py            # Django entry point
├── models/                  # Trained ML/DL models
├── notebooks/               # EDA and model training notebooks
├── src/                     # Source code split into modules
├── main.py                  # Main runner for local prediction (CLI)
├── requirements.txt         # Required packages
└── README.md                # Project documentation

````
---

## 🚀 How to Run the Project

### 1. 🔧 Install Dependencies

```bash
pip install -r requirements.txt
````

---

### 2. 🧠 Run the Main Pipeline (without web interface)

```bash
python main.py
```

This will:

* Preprocess the image
* Extract features
* Predict using classical or deep learning model
* Print the result

---

### 3. 🌐 Run the Web Interface

```bash
cd retinopathy_web
python manage.py runserver
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
You can upload images and get predictions on the web page.

---

## 🖼️ Web Interface Preview

![Web Interface](assets/your_interface_image.png)

---

## 🔍 Models Used

* Classical ML: `RandomForest`, `SVM`, `KNN`, `DecisionTree`, `AdaBoost`, `GradientBoosting`
* Ensemble Models: `XGBoost`, `CatBoost`, Hybrid Voting
* Deep Learning: `VGG16` (with transfer learning)

---

## 📌 Notes

* The **web and the ML pipeline are fully modularized**.
* Code is written to be clean, reusable and well-commented.
* The uploaded images are automatically saved and removed as needed in the `media/` folder.


