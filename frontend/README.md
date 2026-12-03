# AquaSentinel React dashboard

This Vite/React client calls the existing FastAPI service. It does not duplicate
agent logic in the browser.

```bash
# Terminal 1, from the repository root
source .venv/bin/activate
python -m aquasentinel --serve --port 8010

# Terminal 2
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>. Vite proxies `/api` to
`http://127.0.0.1:8010` during development. Override that target with the
`AQUASENTINEL_PROXY_TARGET` environment variable if needed.

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.

If `AQUASENTINEL_API_KEY` is configured on the backend, enter the same value in
the frontend's **Staff API key** field. The value is kept only in browser session
storage. For a separately hosted API, create `frontend/.env.local`:

```dotenv
VITE_API_BASE_URL=http://127.0.0.1:8010
```
