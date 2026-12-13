import os
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Target folder where uploaded Week 02 documents will be stored
DOCS_DIR = Path(r"C:\Users\bitra\Desktop\TXON\WEEK 2")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from Week 2 folder, Week 1 folder, or current working directory
load_dotenv(DOCS_DIR / ".env")
load_dotenv(Path(r"C:\Users\bitra\Desktop\TXON\WEEK 1\.env"))
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.groq.com/openai/v1",
)

FALLBACK_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]


def upload_txt_files() -> list[Path]:
    """Prompts the user to upload/select one or more .txt files and stores them in DOCS_DIR."""
    print("\n--- Upload Text Documents ---")
    print("1. Open file picker dialog to select .txt file(s)")
    print("2. Enter .txt file path(s) manually in terminal")
    print(f"3. Use existing .txt file(s) already in '{DOCS_DIR}'")
    choice = input("Choose an option (1, 2, or 3): ").strip()

    selected_paths: list[Path] = []

    if choice == "1":
        print("Opening file selector window...")
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            file_paths = filedialog.askopenfilenames(
                title="Select .txt Document(s) for Q&A",
                filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
            )
            root.destroy()
            selected_paths = [Path(p) for p in file_paths if p]
        except Exception as e:
            print(f"Could not open file dialog ({e}). Falling back to manual path input.")
            choice = "2"

    if choice == "2":
        raw_input = input("Enter full path(s) to your .txt file(s) (separate multiple paths with commas): ").strip()
        for item in raw_input.split(","):
            clean_path = item.strip().strip('"').strip("'")
            if clean_path:
                selected_paths.append(Path(clean_path))

    elif choice == "3":
        existing = sorted(DOCS_DIR.glob("*.txt"))
        if not existing:
            print(f"No .txt files found in '{DOCS_DIR}'.")
        return existing

    elif choice != "1":
        print("Invalid choice.")
        return []

    if not selected_paths:
        print("No files were selected.")
        return []

    uploaded_files: list[Path] = []
    for src_path in selected_paths:
        if not src_path.exists() or not src_path.is_file():
            print(f"Warning: File not found -> '{src_path}'")
            continue
        if src_path.suffix.lower() != ".txt":
            print(f"Warning: Skipping non-.txt file -> '{src_path.name}'")
            continue

        dest_path = DOCS_DIR / src_path.name
        # Copy into DOCS_DIR unless the user picked a file already inside DOCS_DIR
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)
            print(f"Uploaded '{src_path.name}' -> '{dest_path}'")
        else:
            print(f"Loaded '{dest_path.name}' from '{DOCS_DIR}'")

        uploaded_files.append(dest_path)

    return uploaded_files


def load_paragraphs(file_paths: list[Path]) -> list[dict]:
    """Loads the uploaded .txt files and splits them into non-empty paragraphs."""
    chunks = []
    for txt_path in file_paths:
        content = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        # Split by blank lines first; if single-spaced, split by individual lines
        raw_parts = content.split("\n\n") if "\n\n" in content else content.splitlines()
        for idx, part in enumerate(raw_parts, start=1):
            cleaned = " ".join(part.split())
            if cleaned:
                chunks.append(
                    {
                        "source": txt_path.name,
                        "paragraph_num": idx,
                        "text": cleaned,
                    }
                )
    return chunks


def retrieve_relevant_paragraphs(
    question: str, chunks: list[dict], top_k: int = 3, min_score: float = 0.05
) -> list[tuple[dict, float]]:
    """Uses TF-IDF and cosine similarity to rank paragraphs against the user's question."""
    corpus = [c["text"] for c in chunks]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([question])

    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    ranked_indices = similarities.argsort()[::-1]

    results = []
    for idx in ranked_indices[:top_k]:
        score = float(similarities[idx])
        if score >= min_score:
            results.append((chunks[idx], score))
    return results


def get_available_models() -> list[str]:
    """Fetches active chat models accessible to your Groq API key."""
    try:
        models_page = client.models.list()
        excluded = ("whisper", "orpheus", "guard", "safeguard")
        live_models = [
            m.id
            for m in models_page.data
            if not any(tag in m.id.lower() for tag in excluded)
        ]
        return list(dict.fromkeys(FALLBACK_MODELS + live_models))
    except Exception:
        return FALLBACK_MODELS


def answer_from_context(question: str, matched_chunks: list[tuple[dict, float]]) -> tuple[str, str]:
    """Passes matched context paragraphs and the question to the LLM for a grounded answer."""
    context_blocks = []
    for chunk, score in matched_chunks:
        context_blocks.append(
            f"[Source: {chunk['source']} | Paragraph {chunk['paragraph_num']} | Score: {score:.2f}]\n"
            f"{chunk['text']}"
        )
    formatted_context = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a strict Document Q&A assistant. "
        "Answer the user's question using ONLY the provided context passages below. "
        "Do not use outside knowledge or make assumptions. "
        "If the context does not contain enough information to answer the question, respond exactly with: "
        "'I cannot answer this based on the provided documents.' "
        "Cite the source filename(s) in your answer."
    )

    user_prompt = (
        f"CONTEXT:\n{formatted_context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:"
    )

    last_error = None
    for model_id in get_available_models():
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=300,
                temperature=0.1,
            )
            content = response.choices[0].message.content
            if content:
                return content.strip(), model_id
        except Exception as e:
            last_error = e
            continue

    raise RuntimeError(f"All Groq models failed. Last error: {last_error}")


def main():
    if not API_KEY:
        print("Error: GROQ_API_KEY not found. Please add it to your .env file.")
        return

    print("=== Document Keyword Search & Q&A ===")
    print(f"Storage Folder: {DOCS_DIR}")

    active_files = upload_txt_files()
    if not active_files:
        print("No valid .txt files loaded. Exiting.")
        return

    chunks = load_paragraphs(active_files)
    if not chunks:
        print("The uploaded .txt file(s) are empty. Exiting.")
        return

    loaded_names = sorted({c["source"] for c in chunks})
    print(f"\nProcessed {len(chunks)} paragraphs across {len(loaded_names)} file(s): {', '.join(loaded_names)}")
    print("Type 'upload' to add/change files, or 'exit' to quit.\n")

    while True:
        question = input("Ask a question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if question.lower() == "upload":
            new_files = upload_txt_files()
            if new_files:
                active_files = list(dict.fromkeys(active_files + new_files))
                chunks = load_paragraphs(active_files)
                loaded_names = sorted({c["source"] for c in chunks})
                print(f"Updated corpus: {len(chunks)} paragraphs across {', '.join(loaded_names)}\n")
            continue

        matches = retrieve_relevant_paragraphs(question, chunks, top_k=3)

        if not matches:
            print("\nNo matching paragraphs found in your uploaded documents.")
            print("Answer: I cannot answer this based on the provided documents.\n")
            continue

        print("\n--- Retrieved Context ---")
        for chunk, score in matches:
            print(f"• [{chunk['source']} - ¶{chunk['paragraph_num']}] (similarity: {score:.3f}): {chunk['text']}")

        print("\nGenerating grounded answer...")
        try:
            answer, used_model = answer_from_context(question, matches)
            print(f"\n[Model: {used_model}]")
            print("=" * 45)
            print(answer)
            print("=" * 45 + "\n")
        except Exception as e:
            print(f"\nAPI Error: {e}\n")


if __name__ == "__main__":
    main()