DocExtract v0.1: turn one messy invoice into clean, validated JSON.

Works with any provider that supports structured outputs through the OpenAI format
(Gemini, OpenAI, Claude, Groq gpt-oss models, Ollama). Settings live in `.env`.

## What `main.py` does

1. **CLI arguments (`argparse`)**:
   - `source`: path to a `.txt` invoice file.
   - `--model`: model name to use (defaults to `LLM_MODEL` from `.env`).
   - `--effort`: reasoning effort level (`low`, `medium`, or `high`; default `medium`).
2. **Loads & validates input**: reads the local `.txt` file (`load_text`) and checks for missing/empty files or encoding errors.
3. **Structured extraction (`extract`)**: sends the document text to `client.chat.completions.parse` with a strict system prompt and `response_format=Invoice` (Pydantic `Invoice` and `LineItem` schemas).
4. **Error handling**: catches missing `.env` variables, authentication errors, rate limits (`429`), API status errors, and connection errors.
5. **Output & cost tracking (`cost_of`)**: prints the extracted supplier, invoice number, currency, total, due date, line-item count, plus token usage and estimated dollar cost based on `PRICES`.

## Usage

```bash
python main.py invoice.txt
python main.py invoice.txt --model gpt-5-nano --effort high
```