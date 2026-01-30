import os
import sys

# Add the src directory to path to ensure imports work correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from openai_secrets import OPENAI_API_KEY

except ImportError:
    print("CRITICAL ERROR: secrets.py not found in src/. Please create it with your API Key.")
    OPENAI_API_KEY = ""

# --- PATHS ---
# Robust path finding: Goes one level up from 'src' to 'ir-assignment3', then into 'data'
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)

COURSE_FILE = os.path.join(DATA_DIR, "course-pages.json")
WEBSITE_FILE = os.path.join(DATA_DIR, "website-scraped.json")

# --- PARAMETERS ---
# Assignment 4.1: Chunk size 100-300 words. 
# We use ~1000 chars to approximate 200 words.
CHUNK_SIZE = 1000  
CHUNK_OVERLAP = 200 

# Assignment 4.2: Embedding Model
# "The sentence embedder should be able to run locally."
EMBEDDING_MODEL = 'all-MiniLM-L6-v2' 

# Assignment 4.3: Top-k
# "1 is too small, 20 likely too big." -> 5 is optimal.
TOP_K = 5 

# Assignment 4.4: Model
GENERATION_MODEL = "gpt-4o"