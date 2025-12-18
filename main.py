import argparse
import os
import time
import gc
import torch
import pandas as pd
import ollama
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import matplotlib.pyplot as plt
import dotenv
import numpy as np

# Load env
dotenv.load_dotenv()

# Constants
BATCH_SIZE = 64
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
ST_MODEL_NAME = os.getenv('SENTENCE_TRANSFORMERS_MODEL_NAME', 'BAAI/bge-m3')
OLLAMA_MODEL_NAME = os.getenv('OLLAMA_MODEL_NAME', 'bge-m3')
HF_MODEL_NAME = os.getenv('HUGGINGFACE_MODEL_NAME', 'BAAI/bge-m3')

# Global Model Placeholders
st_model = None
hf_tokenizer = None
hf_model = None

def init_models():
    """Initialize models once to avoid overhead during benchmarking."""
    global st_model, hf_tokenizer, hf_model
    
    print("Initializing SentenceTransformer...")
    st_model = SentenceTransformer(ST_MODEL_NAME, device=DEVICE)
    
    print("Initializing HuggingFace Transformers...")
    hf_tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_NAME)
    hf_model = AutoModel.from_pretrained(HF_MODEL_NAME).to(DEVICE)
    
    # Ollama is a service, just check if it's responsive
    print("Checking Ollama service...")
    try:
        ollama.list()
    except Exception as e:
        print(f"Warning: Ollama service might be down: {e}")

def generate_mockup_data(amount):
    """Generate in-memory data list."""
    return [f'A/new caledonia/20/99 (H1N1) like strain derived used IVR-116 (SUBS) {i}' for i in range(amount)]

def setup_data_files(sizes):
    """Pre-generate CSV files for all target sizes."""
    print("Pre-generating data files...")
    for size in sizes:
        filename = f'mockup_data_{size}.csv'
        if not os.path.exists(filename):
            data = generate_mockup_data(size)
            pd.DataFrame({'text': data}).to_csv(filename, index=False)
            print(f"Created {filename}")
        else:
            print(f"Found {filename}")

def run_sentence_transformer(data):
    # SentenceTransformer handles batching internally efficiently
    st_model.encode(data, convert_to_tensor=True, batch_size=BATCH_SIZE, show_progress_bar=False)

def run_ollama(data):
    # Batch processing for Ollama
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i + BATCH_SIZE]
        try:
            ollama.embed(model=OLLAMA_MODEL_NAME, input=batch)
        except AttributeError:
             # Fallback
            for text in batch:
                ollama.embeddings(model=OLLAMA_MODEL_NAME, prompt=text)

def run_huggingface(data):
    # Manual batching for HF
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i + BATCH_SIZE]
        inputs = hf_tokenizer(batch, padding=True, truncation=True, return_tensors='pt').to(DEVICE)
        
        with torch.no_grad():
            outputs = hf_model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
            # Force consumption of tensor to ensure computation is done
            _ = embeddings.cpu() 

def measure_time(func, data, warmup_batches=2):
    """Measure execution time with warm-up and CUDA sync."""
    # Warmup
    warmup_data = data[:BATCH_SIZE * warmup_batches] if len(data) > BATCH_SIZE else data
    if warmup_data:
        func(warmup_data)
    
    times = []
    # repeated measures
    for _ in range(3):
        # Cleanup
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
        
        start = time.perf_counter()
        func(data)
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        times.append(end - start)
        
    return np.mean(times), np.std(times)

def plot_results(results):
    df = pd.DataFrame(results)
    
    plt.figure(figsize=(10, 6))
    
    for backend in df['backend'].unique():
        subset = df[df['backend'] == backend]
        plt.plot(subset['n_texts'], subset['time_mean'], marker='o', label=backend)
        plt.fill_between(subset['n_texts'], 
                         subset['time_mean'] - subset['time_std'], 
                         subset['time_mean'] + subset['time_std'], alpha=0.2)
    
    plt.xscale('log')
    plt.yscale('linear')
    plt.xlabel('Number of Texts (log scale)')
    plt.ylabel('Time (seconds)')
    plt.title(f'Embedding Performance Benchmark ({DEVICE}, batch={BATCH_SIZE})')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    
    plot_file = 'benchmark_results.png'
    plt.savefig(plot_file)
    print(f"Plot saved to {plot_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_amount", type=int, default=10000)
    args = parser.parse_args()

    # Define log-scale sizes: 10, 100, 1000, 10000... up to max_amount
    sizes = [10**i for i in range(1, 10) if 10**i <= args.max_amount]
    if sizes[-1] < args.max_amount: # Ensure exact max amount is included if needed, or just stick to log steps
        pass # strict log steps 10, 100, 1000, 10000 are better for plot

    print(f"Benchmark Sizes: {sizes}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Device: {DEVICE}")

    # 1. Setup Data
    setup_data_files(sizes)
    
    # 2. Init Models
    init_models()
    
    results = []

    # 3. Running Benchmark
    for size in sizes:
        print(f"\n--- Benchmarking Size: {size} ---")
        
        # Simulating Real I/O: Read from file
        filename = f'mockup_data_{size}.csv'
        df = pd.read_csv(filename)
        data = df['text'].tolist()
        
        # Benchmark SentenceTransformer
        print("Running SentenceTransformer...")
        mean_time, std_time = measure_time(run_sentence_transformer, data)
        results.append({'backend': 'SentenceTransformer', 'n_texts': size, 'time_mean': mean_time, 'time_std': std_time})
        print(f"ST: {mean_time:.4f}s (+/- {std_time:.4f})")
        
        # Benchmark Ollama
        print("Running Ollama...")
        mean_time, std_time = measure_time(run_ollama, data)
        results.append({'backend': 'Ollama', 'n_texts': size, 'time_mean': mean_time, 'time_std': std_time})
        print(f"Ollama: {mean_time:.4f}s (+/- {std_time:.4f})")
        
        # Benchmark HuggingFace
        print("Running HuggingFace (Local)...")
        mean_time, std_time = measure_time(run_huggingface, data)
        results.append({'backend': 'HuggingFace', 'n_texts': size, 'time_mean': mean_time, 'time_std': std_time})
        print(f"HF: {mean_time:.4f}s (+/- {std_time:.4f})")

    # 4. Save and Plot
    pd.DataFrame(results).to_csv('benchmark_results.csv', index=False)
    plot_results(results)

if __name__ == '__main__':
    main()
