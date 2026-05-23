# 🧠 NeuroFuzz.AI – Explainable Student Performance Predictor (v2.0)

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![React](https://img.shields.io/badge/Frontend-React_19_/_Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![Tailwind CSS](https://img.shields.io/badge/Styling-Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white)](https://tailwindcss.com)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

An advanced, industry-grade **hybrid intelligent system** that merges **Mamdani Fuzzy Logic** and **PyTorch-based Feedforward Neural Networks** to predict student performance. 

Unlike traditional "black-box" machine learning models that lack accountability, **NeuroFuzz.AI** bridges the gap between raw prediction accuracy and human interpretability. It features a stunning, high-fidelity dark-mode developer dashboard designed for educational recruiters, enabling real-time telemetry, model latency auditing, and complete explainability of the decision-making process.

---

## 📸 Interactive Dashboard Telemetry

The application features a beautifully polished real-time dashboard that visually maps inputs onto fuzzy sets and outputs confidence profiles:

<div align="center">
  <table>
    <tr>
      <td align="center"><b>🔴 Case A: Poor Performance</b></td>
      <td align="center"><b>🟡 Case B: Average Performance</b></td>
      <td align="center"><b>🟢 Case C: Good Performance</b></td>
    </tr>
    <tr>
      <td><img src="assets/poor_prediction.png" width="280px" alt="Poor Performance Predictor Output"/></td>
      <td><img src="assets/average_prediction.png" width="280px" alt="Average Performance Predictor Output"/></td>
      <td><img src="assets/good_prediction.png" width="280px" alt="Good Performance Predictor Output"/></td>
    </tr>
    <tr>
      <td><i>Inputs: Att: 52%, Ass: 30%, Test: 10%<br><b>Result: POOR (99.42% Conf)</b></i></td>
      <td><i>Inputs: Att: 52%, Ass: 30%, Test: 64%<br><b>Result: AVERAGE (64.67% Conf)</b></i></td>
      <td><i>Inputs: Att: 91%, Ass: 90%, Test: 91%<br><b>Result: GOOD (52.05% Conf)</b></i></td>
    </tr>
  </table>
</div>

---

## 🧠 System Architecture

The NeuroFuzz.AI pipeline connects a linguistic explanation layer (Fuzzy Engine) directly to a modern gradient-descent optimization layer (Neural Network).

```mermaid
graph TD
    %% Define Nodes
    In[📥 Raw Numerical Inputs: Attendance, Assignment, Test] --> Fuzz[📐 Fuzzification Layer: Low / Medium / High]
    Fuzz --> Rules[📜 Mamdani Rule Base: IF-THEN Inference]
    Rules --> Defuzz[📊 Defuzzification: Centroid Aggregation]
    Defuzz -->|Crisp Intermediate Score: 0 - 100| NN[🧠 PyTorch Neural Network: 3-Layer MLP]
    NN --> Softmax[⚖️ Softmax Activation Layer]
    Softmax --> OutputClass[🎯 Output: Poor / Average / Good Class]
    Softmax --> OutputConf[📈 Output: Softmax Probability Distribution]

    %% Styling
    style In fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#fff
    style Fuzz fill:#0f172a,stroke:#818cf8,stroke-width:2px,color:#fff
    style Rules fill:#0f172a,stroke:#a855f7,stroke-width:2px,color:#fff
    style Defuzz fill:#0f172a,stroke:#ec4899,stroke-width:2px,color:#fff
    style NN fill:#0f172a,stroke:#10b981,stroke-width:2px,color:#fff
    style Softmax fill:#0f172a,stroke:#eab308,stroke-width:2px,color:#fff
    style OutputClass fill:#1e1b4b,stroke:#4f46e5,stroke-width:3px,color:#fff
    style OutputConf fill:#064e3b,stroke:#059669,stroke-width:3px,color:#fff
```

### ⚙️ Core Technical Workflow

1. **Fuzzification Layer**: Raw numerical percentage scores (Attendance, Assignments, Exams) are converted to fuzzy membership grades across three domains: `Low`, `Medium`, and `High` using custom membership functions (triangular and trapezoidal).
2. **Explainable Inference (Rule Base)**: A highly-transparent, expert-guided Mamdani rule base evaluates parameters. This acts as the *explainability layer*, allowing educators to easily audit decisions (e.g., *“IF Assignment is High AND Test is Medium → Performance is Good”*).
3. **Defuzzification (Centroid Method)**: The aggregated fuzzy rules are defuzzified into a crisp score (`0` to `100`).
4. **PyTorch Neural Network (Learning Layer)**: The intermediate crisp score is fed into a 3-layer deep neural network trained via Backpropagation to classify the student into `Poor`, `Average`, or `Good` performance classes and output a precise confidence metric using Softmax activations.

---

## ⚡ Tech Stack & Developer Toolkit

### 🔧 Backend Engine
* **FastAPI** — High-performance, asynchronous REST API layer.
* **PyTorch** — Deep learning framework running the classification and confidence model.
* **scikit-fuzzy & NumPy** — Industrial fuzzy control system construction and mathematical operations.
* **Pydantic** — Strict data parsing and request validation.

### 🎨 Frontend UI
* **React 19 & Vite** — Next-generation frontend build environment featuring ultra-fast Hot Module Replacement (HMR).
* **Tailwind CSS** — Utility-first styling for rich glassmorphic dashboard panels.
* **Recharts** — Dynamic Canvas/SVG drawing engine displaying live fuzzy set manifolds.
* **Framer Motion** — Production-grade fluid transitions and tensor computation micro-animations.
* **Lucide Icons** — Minimalist vector iconography.

---

## ⚙️ Quick-Start Installation Guide

Ensure you have [Python 3.10+](https://python.org) and [Node.js 18+](https://nodejs.org) installed on your system.

### 1. Backend Server Setup

```bash
# Clone the repository
git clone https://github.com/mvmohitverma31/NeuroFuzz.AI.git
cd NeuroFuzz.AI

# Create and activate a virtual environment
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

# Install all requirements
pip install -r requirements.txt
pip install packaging

# Run the FastAPI API server with Hot Reloading
uvicorn backend.api:app --reload
```
*The FastAPI backend will spin up instantly at `http://localhost:8000`.*

### 2. Frontend Setup

```bash
# Navigate to the frontend directory
cd frontend

# Install npm dependencies
npm install

# Start the Vite React development server
npm run dev
```
*The React developer portal will launch at `http://localhost:5173`. Open it in your browser.*

---

## 📊 API Telemetry & Schema Reference

### **Endpoint:** `POST /predict`
Submits student parameters to the hybrid inference engine.

#### **Request Body Schema:**
```json
{
  "attendance": 75.0,
  "assignment": 65.0,
  "test": 12.0
}
```

#### **Response Body Schema:**
```json
{
  "inputs": {
    "attendance": 75.0,
    "assignment": 65.0,
    "test": 12.0
  },
  "fuzzy_score": 62.200520833333336,
  "nn_prediction": "Average",
  "confidence": 60.18105149269104,
  "probabilities": {
    "Poor": 0.15654893219470978,
    "Average": 0.6018105149269104,
    "Good": 0.24164056777954102
  }
}
```

---

## 🔮 Engineering Roadmap
- [ ] **Adaptive Neuro-Fuzzy Inference System (ANFIS)**: Implement backpropagation of fuzzy parameters to dynamically tune fuzzy rule membership functions directly in training.
- [ ] **Dockerization**: Complete multi-stage build containerization with `docker-compose` orchestrating python backend and static frontend.
- [ ] **Real-world Academic Datasets**: Train on actual historical university gradebooks to test predictive accuracy against classic Random Forest and XGBoost alternatives.
- [ ] **AI-driven Recommendations**: Return personalized feedback tips (e.g. *"Increase attendance by 10% to move performance class to Good"*).

---

## 🤝 Contribution & License

This project is licensed under the MIT License. Contributions, issue tickets, and architectural refactoring ideas are welcome! 

Developed with 💻 and 🧠 by **Mihir Sehgal**.
