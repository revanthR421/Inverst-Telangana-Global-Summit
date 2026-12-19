"""Check that the configured Gemini API key and model can make a test request."""
from google import genai
from config import get_gemini_model, get_google_api_key

api_key = get_google_api_key()
if not api_key:
    raise SystemExit("GEMINI_API_KEY is missing. Configure it in your .env file.")

client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model=get_gemini_model(),
    contents="Reply only: Gemini connection successful.",
)
print(response.text or "Gemini returned an empty response.")
