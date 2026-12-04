# 🍎 Fruit Quality Grading System

## 📌 Project Overview

The **Fruit Quality Grading System** is a Machine Learning and IoT-based project designed to identify fruits and classify their quality using image processing and deep learning techniques.

The system uses a camera to capture fruit images and applies trained deep learning models to predict the fruit type and its quality.

The project aims to automate fruit quality inspection and reduce manual classification efforts.

## 🎯 Objectives

- Identify different types of fruits using images.
- Classify fruit quality automatically.
- Compare the performance of three deep learning models.
- Capture fruit images using a camera.
- Integrate hardware components such as a conveyor belt, motor, and sensors.
- Store captured images and prediction results in a database.
- Display prediction results through a graphical user interface.

## 🧠 Machine Learning Models

Three deep learning models are used in this project:

1. **EfficientNetB0**
2. **MobileNetV2**
3. **ResNet50**

The models are trained to recognize fruit types and their quality categories.

Their prediction performance and accuracy can be compared to evaluate the models.

## ⚙️ Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- Deep Learning
- Machine Learning
- SQLite Database
- IoT and Hardware Integration

## 🔄 System Workflow

1. Fruit is placed on the conveyor belt.
2. An IR sensor detects the fruit.
3. The conveyor motor stops temporarily.
4. A camera captures the fruit image.
5. The captured image is processed.
6. The three trained deep learning models perform prediction.
7. Fruit type and quality results are displayed.
8. Captured images and prediction results are stored in the database.

## 🏗️ Project Structure

```text
Fruit_Quality_Project/
│
├── app.py
├── database.py
├── iot_controller.py
├── prediction.py
│
├── models/
│   ├── fruit_grading_model.keras
│   ├── fruit_grading_model_compatible.keras
│   ├── mobilenetv2_fruit_grading_model.keras
│   ├── mobilenetv2_fruit_grading_model_compatible.keras
│   ├── resnet50_fruit_grading_model.keras
│   └── resnet50_fruit_grading_model_compatible.keras
│
├── test_images/
├── captured_images/
├── database/
└── .gitignore
```

## 🗄️ Database

The database is used to store:

- Captured fruit images and their details.
- Fruit classification results.
- Prediction information.
- Model-related output records.

## 🔌 Hardware Components

The proposed hardware system includes:

- Conveyor belt
- DC motor
- IR sensor
- Camera
- Microcontroller
- Fruit holders

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Hariesh-Mathav-07/Fruit-Quality-Grading-System.git
```

### 2. Open the project folder

```bash
cd Fruit-Quality-Grading-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install the required Python packages

Install the dependencies required by the project and its application.

### 6. Run the application

```bash
python app.py
```

## 📊 Expected Output

The system is designed to display:

- Predicted fruit type.
- Predicted fruit quality.
- Prediction results from the trained models.
- Model accuracy comparison.
- Stored prediction history.

## 🔮 Future Enhancements

- Improve prediction accuracy.
- Enhance real-time fruit classification.
- Complete hardware automation.
- Improve the graphical user interface.
- Support additional fruit categories.

## 👨‍💻 Author

**Hariesh Mathav**

GitHub: https://github.com/Hariesh-Mathav-07

---

⭐ If you find this project interesting, consider giving the repository a star!
