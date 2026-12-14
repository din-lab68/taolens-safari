# TaoLens API deployment

This folder includes a minimal FastAPI translation API for Render.

## Render settings
- Runtime: Python
- Root Directory: `backend`
- Build Command: `pip install -r requirements.txt`
- Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Health Check Path: `/health`

After deployment, test `https://YOUR-SERVICE.onrender.com/health` and expect `{"ok":true,"storage":"disabled"}`.

Then replace `https://YOUR-TAOLENS-API-DOMAIN` with the actual HTTPS origin in both `shared/config.js` and the API host permission in `manifest.json`.

Privacy note: TaoLens itself has no database or translation history. This prototype forwards text to MyMemory, a third-party provider. Its retention practices are governed by that provider; do not claim zero-retention without an applicable agreement. Review hosting/provider logs and privacy terms before production.
