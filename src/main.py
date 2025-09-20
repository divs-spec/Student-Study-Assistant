from groq import Groq

def load_document(file_path):
    """
    Load text from a file and return its content.

    Args:
        file_path (str): Path to the text file.

    Returns:
        str: Entire file content as a single string.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, chunk_size=300, overlap=50):
    """
    Split the text into chunks of specified size with overlap.

    Args:
        text (str): The full document text.
        chunk_size (int): Maximum number of words per chunk.
        overlap (int): Number of overlapping words between chunks.

    Returns:
        list: List of text chunks (each as a string).
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        if end >= len(words):
            break
        start = end - overlap  # step back for overlap

    return chunks


def score_chunk(chunk, keywords):
    """
    Compute a score for a chunk based on overlapping keywords.

    Args:
        chunk (str): A text chunk.
        keywords (set): Set of keywords from the question.

    Returns:
        int: Number of overlapping words.
    """
    words = set(chunk.lower().split())
    return len(words & keywords)


def get_best_chunk(chunks, question):
    """
    Select the chunk that best matches the question.

    Args:
        chunks (list): List of text chunks.
        question (str): User's input question.

    Returns:
        str: The chunk with the highest keyword overlap.
    """
    keywords = set(question.lower().split())
    best_score = -1
    best_chunk = ""

    for chunk in chunks:
        score = score_chunk(chunk, keywords)
        if score > best_score:
            best_score = score
            best_chunk = chunk

    return best_chunk


def build_prompt(context, question):
    """
    Format the prompt with context and the question.

    Args:
        context (str): Best-matching text chunk.
        question (str): User's input question.

    Returns:
        str: Prompt string formatted for the LLM.
    """
    return f"""Context:
{context}

Question: {question}
Answer:"""


def get_answer_from_groq(prompt, api_key):
    """
    Send the prompt to the Groq API and return the model's answer.

    Args:
        prompt (str): The input prompt containing context + question.
        api_key (str): Groq API key provided by the user.

    Returns:
        str: Model-generated answer.
    """
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_completion_tokens=512,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    print("Loading document...")
    doc_content = load_document("document.txt")

    print("Splitting into chunks...")
    chunks = chunk_text(doc_content)

    # Ask user question
    question = input("Enter your question: ").lower()

    # Find best chunk
    best_chunk = get_best_chunk(chunks, question)

    # Build prompt
    prompt = build_prompt(best_chunk, question)

    # Call Groq API
    api_key = input("Enter your Groq API key: ")
    answer = get_answer_from_groq(prompt, api_key)

    print("\nAnswer:")
    print(answer.strip())
