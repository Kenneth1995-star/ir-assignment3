from openai import OpenAI
import config

client = OpenAI(api_key=config.OPENAI_API_KEY)

def generate_rag_answer(query, retrieved_df):
    """
    Generates answer using Context + GPT-4o.
    
    ASSIGNMENT REQUIREMENT 4.4:
    - "Use GPT-4o... Insert retrieved passages into a prompt."
    
    COURSE NOTES LINKING:
    - Slide 18 (RAG Based on Fixed LLMs): Shows the pipeline of 'Query + Relevant Documents -> LLM -> Answer'.
    - We use Instruction Prompting as suggested in Slide 17.
    """
    
    # Context Construction
    context_text = "\n\n".join([
        f"--- Source: {row['title']} ---\n{row['text']}" 
        for _, row in retrieved_df.iterrows()
    ])
    
    system_prompt = """You are a helpful assistant for the University of Antwerp Computer Science department.
    Use the provided context to answer the student's question.
    If the answer is explicitly found in the context, output it.
    If the answer is NOT found, state: "I cannot find this information in the documents."
    Do not invent facts."""
    
    user_prompt = f"Question: {query}\n\nContext:\n{context_text}"
    
    try:
        response = client.chat.completions.create(
            model=config.GENERATION_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0 # Low temp for factual answers
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = f"Error: {e}"
        
    return {
        "answer": answer,
        "context": retrieved_df
    }

def generate_baseline_answer(query):
    """
    Baseline for Evaluation (No Context).
    Required for Section 4.5 comparison.
    """
    try:
        response = client.chat.completions.create(
            model=config.GENERATION_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": query}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"