# Deploy to Streamlit Community Cloud
1. Push this folder's contents to a GitHub repo (repo root = this folder). `.env` and secrets are git-ignored.
2. share.streamlit.io -> New app -> pick repo/branch, main file `app.py`. Python 3.11 under Advanced settings.
3. Advanced settings -> Secrets:
       GOOGLE_API_KEY = "your-key"
       MODULE8_CHAT_MODEL = "gemini-2.5-flash"
4. Deploy. `packages.txt` installs Tesseract (OCR); `requirements.txt` installs Python deps.
Local test: `streamlit run app.py` (put GOOGLE_API_KEY in .env or .streamlit/secrets.toml).
