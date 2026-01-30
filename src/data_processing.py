import json
import pandas as pd
import os
import config

def load_and_chunk_robust(file_paths):
    """
    Loads JSON data and splits it into passages.
    
    ASSIGNMENT REQUIREMENT 4.1:
    - "Split the dataset into passages (e.g., 100–300 words)."
    - "Explain... preprocessing steps."
    
    COURSE NOTES LINK:
    - Slide 20 (Chunking): "Split large documents into smaller chunks... Chunks are ideally semantically coherent."
    - We implement a 'Rich Header' strategy to maintain semantic coherence even when a chunk is split from the title.
    """
    chunks_data = []
    
    for path in file_paths:
        if not os.path.exists(path):
            print(f"❌ Warning: File not found: {path}")
            continue
            
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, dict): data = [data] # Ensure list format
            
        print(f"Processing {len(data)} documents from {os.path.basename(path)}...")
        
        for doc in data:
            # --- PREPROCESSING (Req 4.1) ---
            # We extract metadata to create a context-rich header.
            # This prevents "orphan chunks" (chunks with text but no context of which course they belong to).
            title = doc.get('course_title', doc.get('title', 'Untitled'))
            url = doc.get('url', '')
            
            details = doc.get('course_details', {})
            credits = details.get('credits', '')
            lecturers = details.get('lecturers', [])
            if isinstance(lecturers, list):
                lecturers = ", ".join(lecturers)
            
            # --- RICH HEADER CREATION ---
            # Slide 7 (RAG Example): Note how context [D1] is explicit. We do the same here.
            header = f"SOURCE: {title}. "
            if credits: header += f"CREDITS: {credits}. "
            if lecturers: header += f"LECTURERS: {lecturers}. "
            
            # Gather content
            content_parts = []
            sections = doc.get('course_description_sections', {})
            if isinstance(sections, dict):
                for key, val in sections.items():
                    if val: content_parts.append(f"{key}: {val}")
            
            if 'content' in doc and doc['content']:
                content_parts.append(str(doc['content']))
            if 'full_content' in doc and doc['full_content']:
                content_parts.append(str(doc['full_content']))
                
            full_text = "\n".join(content_parts)
            # Cleaning: remove excessive whitespace
            full_text = " ".join(full_text.split()) 
            
            # --- CHUNKING LOGIC ---
            words = full_text.split()
            if not words: continue 
            
            # Sliding window to respect the 100-300 word requirement
            # Config uses character approx, here we use word count directly for precision
            step = 250 # Words per chunk
            overlap = 30
            
            for i in range(0, len(words), step - overlap):
                chunk_words = words[i : i + step]
                chunk_body = " ".join(chunk_words)
                
                final_chunk_text = f"{header}\nCONTENT: {chunk_body}"
                
                if len(chunk_words) > 10: 
                    chunks_data.append({
                        "title": title,
                        "text": final_chunk_text,
                        "url": url,
                        "original_doc": title
                    })

    df = pd.DataFrame(chunks_data)
    print(f" Total Chunks Created: {len(df)}")
    return df