import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv


# --------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL")

if not API_KEY or not MODEL:
    raise ValueError("GEMINI_API_KEY or GEMINI_MODEL configuration missing")


# --------------------------------------------------
# 2. INITIALIZE GEMINI CLIENT
# --------------------------------------------------

# timeout is in milliseconds
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=30000)
)


# --------------------------------------------------
# 3. INITIALIZE FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Basic LLM Chatbot",
    description="Python chatbot using the Google Gemini API"
)


# --------------------------------------------------
# 4. STORE CONVERSATION HISTORY
# --------------------------------------------------

# In-memory storage for learning purposes.
# Production applications should use a database.

# Gemini takes the system prompt separately from the history,
# so the history only holds "user" and "model" messages.

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Explain concepts in simple language."
)

chat_history = {}


# --------------------------------------------------
# 5. DEFINE REQUEST STRUCTURE
# --------------------------------------------------

class ChatRequest(BaseModel):

    session_id: str

    message: str


# --------------------------------------------------
# 6. CREATE CHAT ENDPOINT
# --------------------------------------------------

@app.get("/")
def home():
    return {"status": "ok", "message": "Chatbot is running. Go to /docs to test."}


@app.post("/chat")

def chat(request: ChatRequest):

    try:

        session_id = request.session_id

        user_message = request.message.strip()

        if not user_message:
            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty"
            )

        # Create history for a new conversation
        if session_id not in chat_history:
            chat_history[session_id] = []

        history = chat_history[session_id]

        # Build the request (history is only saved after the call succeeds)
        user_content = types.Content(
            role="user",
            parts=[types.Part(text=user_message)]
        )

        contents = history + [user_content]

        # Send request to the LLM API
        response = client.models.generate_content(

            model=MODEL,

            contents=contents,

            config=types.GenerateContentConfig(

                system_instruction=SYSTEM_PROMPT,

                temperature=0.5,

                max_output_tokens=500
            )
        )

        # Extract assistant response
        assistant_message = response.text

        if not assistant_message:
            raise RuntimeError("The model returned no text")

        # Save both turns only after a successful response
        history.append(user_content)

        history.append(
            types.Content(
                role="model",
                parts=[types.Part(text=assistant_message)]
            )
        )

        # Return answer to frontend
        usage = response.usage_metadata

        return {
            "session_id": session_id,
            "answer": assistant_message,
            "usage": {
                "input_tokens": usage.prompt_token_count if usage else None,
                "output_tokens": usage.candidates_token_count if usage else None,
                "total_tokens": usage.total_token_count if usage else None
            }
        }

    except HTTPException:
        raise

    except APIError as e:

        print("GEMINI ERROR:", e.code, e.message)

        if e.code in (401, 403):
            raise HTTPException(
                status_code=401,
                detail=f"AI service authentication failed: {e.message}"
            )

        if e.code == 400:
            raise HTTPException(
                status_code=400,
                detail=f"Bad request or invalid API key: {e.message}"
            )

        if e.code == 404:
            raise HTTPException(
                status_code=404,
                detail=f"Model not found. Check GEMINI_MODEL: {e.message}"
            )

        if e.code == 429:
            raise HTTPException(
                status_code=429,
                detail="AI service rate limit or quota issue"
            )

        if e.code in (500, 503):
            raise HTTPException(
                status_code=503,
                detail="AI service is overloaded or unavailable"
            )

        raise HTTPException(
            status_code=502,
            detail=f"AI service returned an error ({e.code}): {e.message}"
        )

    except Exception as e:
        print("UNEXPECTED ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred"
        )