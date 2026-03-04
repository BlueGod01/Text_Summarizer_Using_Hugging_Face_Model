# Text Summarizer Using HuggingFace

An end-to-end Machine Learning Operations (MLOps) project for text summarization. This project fine-tunes the `google/pegasus-cnn_dailymail` neural network model on the **SAMSum dataset** to generate highly accurate and context-aware summaries of text. The application includes a training pipeline and a FastAPI-based web frontend for inference and retraining.

## 🚀 Tech Stack

- **Core language**: Python 3.11
- **Deep Learning Framework**: PyTorch
- **NLP Libraries**: HuggingFace `transformers`, `datasets`, `evaluate`
- **Metrics**: `sacrebleu`, `rouge_score`
- **Web Framework**: FastAPI, Uvicorn
- **Cloud/Integration**: Boto3 (AWS S3)
- **Utilities**: `pandas`, `py7zr`, `tqdm`, `PyYAML`

## 🏗️ Project Architecture & Workflow

The project is structured around a modular MLOps architecture. The workflow follows these sequential stages:

1. **Update Configuration files**: Set paths and model parameters in `config/config.yaml` and `params.yaml`.
2. **Update Entity classes**: Define custom data classes for the pipeline configuration (`src/.../entity`).
3. **Update Configuration Manager**: Reads configurations and prepares them for pipeline components.
4. **Update Components**:
   - **Data Ingestion**: Downloads the ZIP dataset from the source URL and extracts it.
   - **Data Transformation**: Tokenizes the text data using the Pegasus tokenizer.
   - **Model Trainer**: Fine-tunes the Pegasus model on the SAMSum dataset.
   - **Model Evaluation**: Evaluates the trained model against the testing test using Rouge metrics and saves the output to `metrics.csv`.
5. **Create Pipelines**: Integrates components into `TrainingPipeline` and `PredictionPipeline`.
6. **Front-End / APIs**: Exposes `/train` and `/predict` routes via FastAPI (`app.py`).

## ⚙️ Setup and Installation

Follow these steps to set up the project locally on your machine.

### 1. Clone the repository
```cmd
git clone <your-repo-link>
cd textsummarizer_huggingface
```

### 2. Create a virtual environment
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```cmd
pip install -r requirements.txt
```

### 4. Run the application
Start the FastAPI server:
```cmd
python app.py
```
After starting the server, open your web browser and navigate to:
- **Swagger UI**: [http://localhost:8080/docs](http://localhost:8080/docs)

## 💻 Usage

Once the FastAPI server is running, you can interact with the endpoints directly through the Swagger UI:

- **`GET /train`**: Triggers `main.py` which executes the full training pipeline (Ingestion -> Transformation -> Training -> Evaluation).
- **`POST /predict`**: Accepts raw text as input, processes it through the `PredictionPipeline`, and returns the summarization output.
- **`GET /`**: Redirects to the API documentation (Swagger UI).