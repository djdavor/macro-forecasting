import pandas as pd
import streamlit as st

from mf.data import store

st.title("Data status")
st.caption("All series in config/catalog.yaml, with the result of the last download. "
           "Update the data with `python scripts/fetch_data.py` (all) or `python scripts/fetch_data.py <id> ...`.")
m = store.meta()
rows = []
for sid, d in store.catalog().items():
    s = m.get("series", {}).get(sid, {})
    rows.append({"id": sid, "label": d["label"], "provider": d["provider"], "key": d["key"],
                 "ok": s.get("ok"), "last observation": s.get("last"), "rows": s.get("rows"),
                 "downloaded": (s.get("fetched") or "")[:16], "error": s.get("error", "")})
df = pd.DataFrame(rows)
st.write(f"Snapshot updated: {m.get('updated', 'never')}. {int(df['ok'].fillna(False).sum())} of {len(df)} series available.")
st.dataframe(df, use_container_width=True, hide_index=True,
             column_config={"ok": st.column_config.CheckboxColumn("ok")})
