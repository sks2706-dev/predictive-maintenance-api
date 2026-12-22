# Predictive Maintenance API

An end-to-end machine learning inference service for classifying industrial machine failures using operational sensor data.

The project covers the complete workflow from data exploration, feature engineering and model development to REST API serving, containerization, automated testing and continuous delivery.

## Features

- Multiclass machine failure classification using Random Forest.
- Domain-inspired feature engineering.
- REST API built with FastAPI.
- Request validation using Pydantic.
- Reproducible, pinned Python dependencies.
- Docker-based application packaging.
- Automated unit and API integration tests.
- GitHub Actions CI/CD pipeline.
- Automated Docker image publishing to GitHub Container Registry.

## System Architecture

```mermaid
flowchart TD
    A[AI4I 2020 Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training and Evaluation]
    D --> E[Serialized Random Forest Model]

    subgraph Docker Container
        F[HTTP Request] --> G[FastAPI and Pydantic Validation]
        G --> H[Inference Preprocessing]
        H --> I[Model Inference]
        I --> J[JSON Response]
    end

    E --> I
```

## Dataset

The project uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) from the UCI Machine Learning Repository.

The dataset contains 10,000 synthetic industrial machine observations, including temperature, rotational speed, torque, tool wear and machine type.

### Failure Classes

| Class | Description |
|---|---|
| 0 | Normal |
| 1 | Tool Wear Failure (TWF) |
| 2 | Heat Dissipation Failure (HDF) |
| 3 | Power Failure (PWF) |
| 4 | Overstrain Failure (OSF) |

## Machine Learning

Random Forest and HistGradientBoosting classifiers were evaluated using stratified data splitting, cross-validation and hyperparameter experimentation.

The final Random Forest model was selected based on classification performance and false-alarm behaviour.

### Feature Engineering

Three additional features are derived from the original sensor measurements:

| Feature | Calculation |
|---|---|
| Temperature difference | Process temperature − Air temperature |
| Mechanical power | Torque × Rotational speed × 2π / 60 |
| Overstrain indicator | Tool wear × Torque |

Machine type is numerically encoded, producing a total of nine model input features.

The same preprocessing logic is applied during inference to maintain consistency with model training.

### Model Evaluation

| Metric | Approximate score |
|---|---:|
| Test accuracy | 98.25% |
| Test macro F1-score | 0.74 |
| Cross-validation macro F1-score | 0.776 |

Macro F1-score was considered alongside accuracy because of the imbalanced distribution of machine failure classes.

## Tech Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.13 |
| Data processing | NumPy, Pandas |
| Machine learning | Scikit-learn |
| Model serialization | Joblib |
| API framework | FastAPI |
| Input validation | Pydantic |
| ASGI server | Uvicorn |
| Testing | Pytest, HTTPX2 |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Container registry | GitHub Container Registry |
| Version control | Git, GitHub |

## Getting Started

### Option 1: Run using Docker (Recommended)

Pull the published Docker image:

```bash
docker pull ghcr.io/sks2706-dev/predictive-maintenance-api:latest
```

Start the container:

```bash
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/sks2706-dev/predictive-maintenance-api:latest
```

The application will be available at:

- API: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health endpoint: http://localhost:8000/health

### Option 2: Run locally

Clone the repository:

```bash
git clone https://github.com/sks2706-dev/predictive-maintenance-api.git
cd predictive-maintenance-api
```

Create an isolated environment:

```bash
conda create -n maintenance-api python=3.13 -y
conda activate maintenance-api
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the API:

```bash
python -m uvicorn app:app --reload
```

### Option 3: Build the Docker image locally

```bash
docker build -t predictive-maintenance-api:1.0 .
docker run --rm -p 127.0.0.1:8000:8000 predictive-maintenance-api:1.0
```

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Application and model health |
| POST | `/predict` | Machine failure classification |

### Prediction Request

Send a POST request to `/predict` with the following JSON body:

```json
{
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
    "type": "M"
}
```

### Example Response

```json
{
    "prediction": 0,
    "failure_type": "Normal"
}
```

### Input Parameters

| Parameter | Unit |
|---|---|
| air_temperature | Kelvin |
| process_temperature | Kelvin |
| rotational_speed | RPM |
| torque | Nm |
| tool_wear | Minutes |
| type | L, M or H |

Invalid or missing input parameters return an HTTP 422 validation error.

## Automated Testing

The project includes 12 automated tests covering API behaviour and preprocessing correctness.

### API Tests

- Home endpoint.
- Health endpoint.
- Valid prediction request.
- Invalid machine type.
- Negative tool wear.
- Missing required fields.

### Preprocessing Tests

- Output dimensions.
- Feature ordering.
- Machine type encoding.
- Temperature difference calculation.
- Mechanical power calculation.
- Overstrain calculation.

Install development dependencies and execute the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

## CI/CD Pipeline

The GitHub Actions workflow automates software verification and container image delivery.

```mermaid
flowchart TD
    A[Push or Pull Request] --> B[Install Dependencies]
    B --> C[Run Automated Tests]
    C --> D{Tests Passed?}
    D -->|No| E[Pipeline Fails]
    D -->|Yes| F[Build Docker Image]
    F --> G{Push to Main?}
    G -->|No| H[CI Complete]
    G -->|Yes| I[Publish Image to GHCR]
```

### Continuous Integration

- Sets up an isolated Python environment on a GitHub-hosted runner.
- Installs pinned dependencies.
- Executes the automated test suite.
- Verifies Docker image build compatibility.

### Continuous Delivery

After successful CI checks on a push to the main branch, the Docker image is automatically built and published to GitHub Container Registry.

Images are tagged with `latest` and the corresponding Git commit SHA.

## Project Structure

```text
predictive-maintenance-api/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── data/
│   └── ai4i2020.csv
├── tests/
│   ├── test_api.py
│   └── test_preprocessing.py
├── app.py
├── preprocessing.py
├── final_model.joblib
├── end-to-end-predictive-maintenance.ipynb
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## Limitations

- The model is trained on synthetic industrial data and has not been validated on real industrial machinery.
- Class imbalance affects performance on rare failure categories, particularly tool wear failure.
- The model classifies machine conditions from supplied measurements rather than forecasting remaining useful life.
- Automated software tests verify application behaviour and preprocessing correctness, not real-world predictive reliability.
- The CI/CD pipeline publishes container images but does not deploy the application to a live production server.

## Acknowledgements

- UCI Machine Learning Repository — [AI4I 2020 Predictive Maintenance Dataset]{https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset}.
- Scikit-learn, FastAPI, Docker and GitHub Actions open-source ecosystems.
