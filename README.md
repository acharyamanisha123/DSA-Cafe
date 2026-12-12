# ☕ DSA Café – AI-Powered DSA Learning Platform

**Learn Data Structures and Algorithms. Explain your understanding. Get AI-powered feedback.**

DSA Café is an interactive, café-themed learning platform designed to help students learn and practise Data Structures and Algorithms (DSA) in C.

Unlike traditional learning platforms that mainly focus on providing answers, DSA Café encourages students to explain concepts in their own words. Its AI-powered evaluation system analyses their explanations using semantic similarity and concept coverage, then classifies responses as **Correct, Partial, or Incorrect**.

## ✨ Key Features

### 1. ☕ Café Home
- Interactive landing page.
- Welcoming café-themed interface.
- Current-session summary.

### 2. 💻 Coding Table
- Seven beginner-friendly C programming challenges.
- Provides hints and reference solutions.
- Uses regular-expression-based checks to inspect submitted source code.
- Designed to help beginners practise basic programming logic.

*Note: Coding Table performs source-text checks. It does not compile or execute C programs.*

### 3. 🤖 AI Barista
The core machine-learning feature of DSA Café.

- Select a DSA question and submit an explanation in your own words.
- Uses Sentence Transformers to generate semantic embeddings.
- Evaluates required and optional concepts.
- Calculates semantic similarity and concept coverage.
- Uses a trained Support Vector Machine (SVM) classifier.
- Classifies answers into:
  - Correct
  - Partial
  - Incorrect
- Displays matched concepts, missing concepts, feedback and reference explanations.

### 4. 📊 Progress Dashboard
- Summarises learning activity.
- Tracks AI Barista and Coding Table activity.
- Reads locally saved progress records.

### 5. 📚 DSA Question Library
- Contains 30 curated questions.
- Covers six fundamental DSA topics:
  - Arrays
  - Linked Lists
  - Stacks
  - Queues
  - Trees
  - Graphs

## 🧠 How the AI Evaluation Works

The AI Barista combines semantic understanding with concept-based evaluation.

**Evaluation Pipeline:**

1. **Student Input:** The learner selects a question and submits an explanation.
2. **Semantic Embeddings:** The Sentence Transformer model converts the student's answer, reference answer and question into numerical representations.
3. **Concept Matching:** The concept evaluation system identifies required and optional concepts using predefined rubrics and alternative concept phrases.
4. **Feature Engineering:** Semantic features and concept coverage are combined into a feature matrix.
5. **ML Classification:** A trained SVM classifier predicts whether the answer is Correct, Partial or Incorrect.
6. **Feedback Generation:** The application displays the prediction, semantic similarity, concept coverage, matched and missing concepts, and a reference explanation.

### Machine Learning Approach

| Component | Technology |
|---|---|
| Semantic Model | all-MiniLM-L6-v2 |
| Classifier | Support Vector Machine (SVM) |
| Kernel | RBF |
| Text Processing | Custom text normalization and concept matching |
| Feature Engineering | Sentence embeddings, cosine similarity and concept coverage |
| Model Serialization | Joblib and Pickle |

The model uses semantic information and concept coverage together instead of relying only on exact keyword matching.

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **NLP / Semantic Processing:** Sentence Transformers
- **Data Processing:** Pandas, NumPy
- **Scientific Computing:** SciPy
- **Model Storage:** Joblib, Pickle
- **Frontend / Application:** Streamlit
- **Development Environment:** Google Colab
- **Version Control:** Git and GitHub
- **Deployment:** Streamlit Community Cloud

## 📂 Project Structure

```text
DSA-Cafe/
│
├── app.py
├── README.md
├── requirements.txt
│
└── model_artifacts/
    ├── combined_semantic_svm.pkl
    ├── question_rubrics.pkl
    ├── concept_aliases.pkl
    ├── optional_concepts.pkl
    ├── semantic_model/
    │
    └── streamlit_learning_modules.pkl
```

*The exact repository structure may include additional files such as datasets, notebooks and supporting resources.*

## 📊 Dataset

The project uses a curated question bank and student-style answer records for model development and evaluation.

| Dataset | Records |
|---|---:|
| Training Dataset | 1,200 |
| Independent Test Dataset | 300 |
| Total | 1,500 |
| Question Bank | 30 |

The dataset covers six DSA topics, with five questions per topic.

**Note:** The student-style answer dataset is constructed for project development and testing. It should not be interpreted as a collection of real student submissions.

## 🚀 Running the Application Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd DSA-Cafe
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

The application will open in your browser at the local Streamlit address.

**Important:** Ensure that the required model artifacts are present in the expected `model_artifacts` folder before running the application.

## ☁️ Model Training and Deployment

The project follows a three-part workflow:

- **Google Colab:** Dataset preparation, semantic feature generation, model training, evaluation and artifact export.
- **GitHub:** Stores application source code and exported model resources.
- **Streamlit Community Cloud:** Hosts and runs the Streamlit application.

Updated model artifacts must be committed to the connected GitHub repository before the hosted application can use them.

## 🎯 Project Objective

The goal of DSA Café is to make learning Data Structures and Algorithms more interactive and understanding-focused.

By encouraging students to explain concepts instead of simply memorising definitions, the platform aims to provide more meaningful feedback and help learners identify gaps in their understanding.

## ⚠️ Current Limitations

- AI evaluation is based on the trained model and predefined concept rubrics; predictions may not always reflect the full correctness of an explanation.
- Coding Table checks source-code patterns but does not compile or execute programs.
- The dataset is project-created and requires validation on real student responses.
- Progress is stored using a local Pickle file, so persistent storage across cloud restarts is not guaranteed.

## 👩‍💻 Developed With

Built as a learning-focused machine-learning and web application project to explore the integration of Natural Language Processing, Machine Learning and interactive educational tools.

**DSA Café – Where learning meets a little coffee and AI! ☕**
