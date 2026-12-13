# Document Q&A

A Python application that searches uploaded `.txt` documents with TF-IDF and
uses a Groq-hosted model to answer questions from the retrieved context.

## Setup

1. Clone the repository and open the project folder:

   ```powershell
   git clone https://github.com/akhilbitra100/TXON_02.git
   cd TXON_02
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the dependencies:

   ```powershell
   pip install python-dotenv openai scikit-learn
   ```

4. Create `.env` from the example and add your Groq API key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `GROQ_API_KEY` in `.env` to your Groq API key.

5. Run the application:

   ```powershell
   python doc.py
   ```

The application lets you select `.txt` files, upload them, and ask questions
about their content.
