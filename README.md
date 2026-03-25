# MLOps Batch Job — Task 0 Technical Assessment

A minimal MLOps-style batch job in Python that demonstrates **reproducibility**, **observability**, and **deployment readiness**.

## What It Does

1. Loads configuration from a YAML file (`config.yaml`)
2. Reads a 10,000-row OHLCV dataset (`data.csv`)
3. Computes a **rolling mean** on the `close` column
4. Generates a **binary signal** (1 if close > rolling mean, else 0)
5. Outputs structured **metrics JSON** and detailed **logs**

## Project Structure

```
├── run.py              # Main processing script
├── config.yaml         # Configuration (seed, window, version)
├── data.csv            # Input OHLCV dataset (10,000 rows)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Docker build configuration
├── metrics.json        # Sample output (generated after run)
├── run.log             # Sample log (generated after run)
└── README.md           # This file
```

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the batch job
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build & Run

```bash
# Build the Docker image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

## Configuration

The `config.yaml` file contains:

```yaml
seed: 42       # Random seed for reproducibility
window: 5      # Rolling mean window size
version: "v1"  # Version identifier
```

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

## Rolling Mean Approach

- The rolling mean is computed using a window of 5 (configurable via `config.yaml`).
- The first `window - 1` rows produce NaN values (insufficient data for the window).
- NaN rows are excluded from signal computation — signal defaults to 0 for those rows.
- Signal rate is computed only over valid (non-NaN) rows.

## Error Handling

The script validates:
- Config file exists and contains required fields (`seed`, `window`, `version`)
- Input CSV exists, is non-empty, and contains the `close` column
- All validation errors produce a structured error JSON in `metrics.json`
