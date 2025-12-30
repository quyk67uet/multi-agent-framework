import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.environ.get("GOOGLE_API_KEY")
print(f"API Key loaded: {api_key[:10]}...{api_key[-5:]}" if api_key else "No API key found!")

genai.configure(api_key=api_key)

print("\nTesting gemini-1.5-flash:")
try:
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Say hello")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error with gemini-1.5-flash: {e}")
    print("\nTrying gemini-pro instead:")
    try:
        model = genai.GenerativeModel('gemini-pro')
        response = model.generate_content("Say hello")
        print(f"Response: {response.text}")
    except Exception as e2:
        print(f"Error with gemini-pro: {e2}")
