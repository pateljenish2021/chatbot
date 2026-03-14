# Product Chatbot with Groq and Python

This project is a small FastAPI app that:

- fetches products from your product API,
- picks the most relevant catalog items for each question,
- sends that grounded context to Groq,
- serves a simple browser chat interface.

## Setup

1. Create a virtual environment if you want one.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file from `.env.example` and set `GROQ_API_KEY`.

## Run

```bash
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

## API Endpoints

- `GET /` browser UI
- `GET /api/products` current catalog and summary
- `POST /api/chat` send a chat request

Example chat request:

```json
{
  "message": "Which necklace is the cheapest?",
  "history": []
}
```

## Notes

- The app does not hardcode the Groq API key.
- Product answers are grounded in the live product API data.
- If Groq or the product API fails, the backend returns an error message through the chat endpoint.

## Deploy On Vercel

This repository is configured for Vercel with `vercel.json`.

1. Push this project to GitHub.
2. Import the repository in Vercel.
3. In Vercel project settings, add environment variables:
  - `GROQ_API_KEY`
  - `PRODUCT_API_URL` (optional, if different from default)
  - `GROQ_MODEL` (optional)
  - `CATALOG_CACHE_TTL_SECONDS` (optional)
  - `MAX_CONTEXT_PRODUCTS` (optional)
4. Deploy.

After deploy, Vercel routes all requests to the FastAPI app, including:

- `GET /`
- `GET /api/products`
- `POST /api/chat`