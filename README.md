## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Google Colab or Jupyter Notebook
- Internet connection for downloading pretrained models and datasets

### 1. Clone the Repository

```bash
git clone https://github.com/Rehan-stack/hallcination-detectionrag-based-final-project-code.git

cd hallcination-detectionrag-based-final-project-code
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -m spacy validate
```

You can also verify the main libraries:

```bash
python -c "import numpy, pandas, torch, transformers, spacy, sklearn; print('Environment successfully configured!')"
```

### 📦 Dependencies

| Category | Libraries |
|---|---|
| Data Processing | NumPy, Pandas, PyArrow |
| Scientific Computing | SciPy |
| Machine Learning | Scikit-learn, PyTorch |
| Visualisation | Matplotlib |
| NLP | spaCy, Transformers, SentencePiece |
| Model Optimisation | Accelerate, BitsAndBytes |
| Dataset Management | Hugging Face Datasets, Hugging Face Hub |
| Configuration | Protobuf |
| Testing | Pytest |

The complete dependency list and minimum version requirements are available in [`requirements.txt`](requirements.txt).
