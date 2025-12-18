# Embedding Benchmark Test Workflow

This document details the testing procedure for the `main.py` embedding benchmark script. It covers the algorithm logic, environment setup, execution steps, and results verification.

## 1. Algorithm Overview

The `main.py` script is designed to benchmark the performance (execution time) of three different embedding backends as data volume scales logarithmically.

### 1.1 Core Components
*   **Data Generation**: The script generates synthetic text data simulating medical/strain records (e.g., `A/new caledonia/20/99...`).
*   **Backends Tested**:
    1.  **SentenceTransformer**: Uses the `sentence-transformers` library (default: `BAAI/bge-m3`).
    2.  **Ollama**: Connects to a local Ollama service (default model: `bge-m3`).
    3.  **HuggingFace**: Uses raw `transformers` library (`AutoTokenizer`, `AutoModel`) with manual pooling.
*   **Measurement Logic**:
    *   **Warmup**: Runs a small batch first to ensure models are loaded and caches are primed.
    *   **Repetition**: Logic is executed 3 times per size/backend.
    *   **Synchronization**: For CUDA devices, `torch.cuda.synchronize()` is called to ensure precise timing.
    *   **Cleanup**: Garbage collection and CUDA cache clearing are performed between runs to ensure fairness.

### 1.2 Benchmark Flow
1.  **Initialization**: Models are loaded into memory once. Ollama service availability is checked.
2.  **Data Prep**: CSV files are pre-generated for sizes $10, 100, 1000, \dots$ up to `max_amount`.
3.  **Execution Loop**:
    *   For each size:
        *   Load data from CSV.
        *   Run SentenceTransformer benchmark -> Record Mean/Std Time.
        *   Run Ollama benchmark -> Record Mean/Std Time.
        *   Run HuggingFace benchmark -> Record Mean/Std Time.
4.  **Reporting**: Saves results to `benchmark_results.csv` and generates a logic-scale plot `benchmark_results.png`.

---

## 2. Prerequisites

### 2.1 System Requirements
*   **OS**: Windows, Linux, or MacOS.
*   **Python**: Version 3.8 or higher.
*   **Ollama**: Must be installed and running locally.
    *   [Download Ollama](https://ollama.com)
    *   **Pull the Model**: Ensure you have the `bge-m3` model (or your configured model) pulled.
        ```bash
        ollama pull bge-m3
        ```

### 2.2 Python Dependencies
The dependencies are listed in `requirement.txt`:
*   `ollama`
*   `sentence-transformers`
*   `pandas`
*   `python-dotenv`
*   `torch`
*   `transformers`
*   `matplotlib`

---

## 3. Setup Instructions

1.  **Clone/Navigate to Directory**:
    ```bash
    cd c:..\..\embedding_test
    ```

2.  **Create Virtual Environment (Optional but Recommended)**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate   # Windows
    # source venv/bin/activate # Linux/Mac
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirement.txt
    ```

4.  **Environment Configuration**:
    Create a `.env` file in the root directory if you want to override defaults.
    ```ini
    # .env example
    SENTENCE_TRANSFORMERS_MODEL_NAME=BAAI/bge-m3
    OLLAMA_MODEL_NAME=bge-m3
    HUGGINGFACE_MODEL_NAME=BAAI/bge-m3
    ```

---

## 4. Running the Test

### 4.1 Standard Run
Run the script with default settings (max 10,000 items).
```bash
python main.py
```

### 4.2 Customizing Size
To test with a larger or smaller dataset cap, use the `--max_amount` flag.
```bash
# Test up to 100,000 items
python main.py --max_amount 100000

# Quick test (up to 100 items only)
python main.py --max_amount 100
```

---

## 5. Verifying Results

After execution, check the following artifacts in the directory:

### 5.1 Console Output
You should see output indicating progress:
```text
Benchmark Sizes: [10, 100, 1000, 10000]
...
--- Benchmarking Size: 1000 ---
Running SentenceTransformer...
ST: 0.1234s (+/- 0.0010)
Running Ollama...
Ollama: 1.5678s (+/- 0.0200)
Running HuggingFace (Local)...
HF: 0.1300s (+/- 0.0015)
...
Plot saved to benchmark_results.png
```

### 5.2 Data Files
*   `benchmark_results.csv`: Contains the raw timings.
    *   Columns: `backend`, `n_texts`, `time_mean`, `time_std`.
*   `benchmark_results.png`: Visual plot comparing the performance lines.

### 5.3 Correctness Checks
*   **Linearity**: Time should generally increase linearly with data size ($N$).
*   **Order of Magnitude**:
    *   SentenceTransformer and HuggingFace (Local GPU) should be roughly similar and fast.
    *   Ollama might be slower depending on network overhead (HTTP) and model quantization, or faster if heavily optimized, but usually incurs HTTP overhead.

---

## 6. Troubleshooting

| Issue | Possible Cause | Solution |
| :--- | :--- | :--- |
| `Ollama connection refused` | Ollama service is not running. | Run `ollama serve` in a separate terminal. |
| `Model not found` (Ollama) | Model not pulled. | Run `ollama pull bge-m3`. |
| `CUDA out of memory` | Batch size (64) too large for GPU. | Reduce `BATCH_SIZE` constant in `main.py` (line 18). |
| `SyntaxError` | Code corruption. | Ensure the latest fix for `measure_time` function is applied. |
| `Slow Performance` | Running on CPU instead of GPU. | Check `Device: cpu` in output. Install `torch` with CUDA support. |
