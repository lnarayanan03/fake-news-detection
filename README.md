# Fake News Detection with Ensemble Deep Learning

This project implements a fake news detection system using an ensemble of deep learning models trained on three datasets. It features:

* A **FastAPI backend** to serve the trained models and handle ensemble predictions
* A **Streamlit frontend** that allows users to input news content and receive predictions
* An integrated **LLaMA-based explanation system** that provides human-readable justifications using Wikipedia evidence

---

## 🔧 Installation Instructions

1. **Clone this repository:**

```bash
git clone https://github.com/yourusername/fake-news-detection.git
cd fake-news-detection
```

2. **Install required Python packages:**

```bash
pip install -r requirements.txt
```

3. **(Optional) Set up LLaMA via Ollama:**
   If you want the explanation functionality:

```bash
ollama pull llama3
```

Make sure the Ollama server is running locally.

---

## 🚀 Running the Application

### 1. Start the FastAPI Backend

This starts the ensemble prediction API service.

```bash
uvicorn backend.ensemble_api:app --reload
```

* Runs at: `http://localhost:8000`
* Swagger UI docs: `http://localhost:8000/docs`

### 2. Start the Streamlit Frontend

This launches a UI for user-friendly interaction.

```bash
streamlit run frontend/streamlit_app.py
```

You can now input a news claim or article snippet and get a fake/real classification with explanation.

---

## 📁 Project Structure Overview

```
FakeNewsDetectionProject/
├── backend/              # FastAPI backend code
│   └── ensemble_api.py
├── frontend/             # Streamlit user interface
│   └── streamlit_app.py
├── notebooks/            # Jupyter notebooks for training models
│   ├── liar_fake_news_detection.ipynb
│   ├── fever_fake_news_detection.ipynb
│   └── fnn_fake_news_detection.ipynb
├── data/                 # Source datasets (CSV/JSONL)
│   ├── liar_fake.csv
│   ├── fever.jsonl
│   └── ...
├── models/               # Trained PyTorch model weights (.pt)
├── requirements.txt      # Dependency list
├── README.md             # This file
└── .gitignore            # File exclusion patterns
```

---

## 🧠 Model Architectures

Three neural models are used, each trained on a distinct dataset:

| Domain        | Dataset     | Model Architecture |
| ------------- | ----------- | ------------------ |
| Political     | LIAR        | Attention BiLSTM   |
| Fact-check    | FEVER       | TextCNN            |
| News articles | FakeNewsNet | CNN-BiLSTM         |

The final system uses a **domain-aware ensemble**, meaning predictions from the above models are weighted based on the input text's type.

---

## 🤖 LLaMA Explanation System

To improve transparency:

* The system first fetches related evidence using the Wikipedia API
* Then, a LLaMA model (via Ollama) generates a justification that classifies the claim as:

  * `SUPPORTED`
  * `CONTRADICTED`
  * `NOT CLEAR`

This explanation is displayed under each prediction.

---

## 👥 Authors and Contributions

| Name              | Contribution % |
| ----------------- | -------------- |
| Lakshmi Narayanan | 50%            |
| Vaishak           | 50%            |

---

## 📦 Requirements

All dependencies are listed in `requirements.txt` and can be installed using pip:

```bash
pip install -r requirements.txt
```

---

## 📝 Notes

* Model files (`.pt`) and large datasets are excluded from version control
* The repository will be made public after grading is complete

## Datasets

The datasets are not stored in this repo (they are public). Download them into `datasets/`:

- `datasets/liar/`: LIAR (train/valid/test .tsv), https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
- `datasets/fnn/`: FakeNewsNet CSVs (politifact_/gossipcop_ fake/real), https://github.com/KaiDMML/FakeNewsNet/tree/master/dataset
- `datasets/fever/`: FEVER (train.jsonl, shared_task_dev.jsonl, shared_task_test.jsonl), https://fever.ai/dataset/fever.html
