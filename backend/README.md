# GeoTrade backend

Run everything from this `backend/` folder. Needs Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python -m geotrade.db.init       # creates geotrade.db
```

| File | Purpose |
|---|---|
| `src/geotrade/config.py` | Typed settings, read from environment or `.env` |
| `src/geotrade/domain.py` | Validated records passed between components |
| `src/geotrade/db/tables.py` | Database tables; only repositories should import these |
| `src/geotrade/db/engine.py` | Database connection |
| `src/geotrade/db/init.py` | Creates missing tables |

While the schema is still changing, delete `geotrade.db` and rerun the init
command after editing `tables.py`: it creates missing tables but does not alter
existing ones.
