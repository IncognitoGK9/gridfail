"""Operator screen (Streamlit). Run: streamlit run app/operator.py   Needs: pip install streamlit pandas requests
Connect to a gridfail API (API key + site id), or upload a CSV (timestamp, state[, up]) to create a site and score it."""
import pandas as pd
import streamlit as st

from gridfail.client import Client
from gridfail.operator_rules import instruction, likely_window, reserve_kwh

st.set_page_config(page_title="gridfail operator", layout="centered")
st.title("Grid outlook for your site")
try:
    default_url = st.secrets["GRIDFAIL_URL"]
except Exception:
    default_url = "http://localhost:8000"
base = st.sidebar.text_input("API address", default_url)
mode = st.sidebar.radio("Data", ["Existing site (key + id)", "Upload CSV"])
load_kw = st.sidebar.number_input("Site load (kW)", 0.1, 500.0, 2.0)
cap = st.sidebar.number_input("Battery size (kWh)", 1.0, 2000.0, 20.0)
mean_h = st.sidebar.number_input("Typical outage length (h)", 0.5, 24.0, 3.0)
c = Client(base)
site = None
try:
    if mode == "Existing site (key + id)":
        c.key = st.sidebar.text_input("API key", type="password")
        site = st.sidebar.text_input("Site id")
    else:
        f = st.sidebar.file_uploader("CSV with columns timestamp, state (up/down)", type="csv")
        email, tz = st.sidebar.text_input("Email (for an API key)"), st.sidebar.text_input("Timezone", "Africa/Kampala")
        lat, lon = st.sidebar.number_input("Latitude", -90.0, 90.0, 0.35), st.sidebar.number_input("Longitude", -180.0, 180.0, 32.6)
        if f is not None and email and st.sidebar.button("Create site and score"):
            c.register(email)
            site = c.add_site(f.name, lat, lon, tz)
            n = c.upload(site, pd.read_csv(f))
            st.session_state.update(key=c.key, site=site)
            st.sidebar.success(f"Uploaded {n} records. Site {site}. Key (save it): {c.key}")
        site = st.session_state.get("site", site); c.key = st.session_state.get("key", c.key)
    if site and c.key:
        p = c.predict(site)
        try:
            ev = c.evaluate(site)
        except RuntimeError as e:
            ev = None; st.caption(f"Honesty check not available yet: {e}")
        regime = (ev or {}).get("regime")
        oc = p.get("onset_cdf") or []
        res = reserve_kwh(oc, load_kw, cap, mean_h) if oc else 0.2 * cap
        st.subheader(instruction(p, res, cap, regime))
        pu = pd.DataFrame(p["p_up"][:12]); pu["start"] = pd.to_datetime(pu["start"])
        st.caption("Chance the grid is up, next 6 hours (30-minute steps)")
        st.bar_chart(pu.set_index("start")["p_up"])
        a, b_, c_ = st.columns(3)
        a.metric("Battery reserve to hold", f"{res:.1f} kWh", f"{100 * res / cap:.0f}% of battery")
        w = likely_window(oc)
        b_.metric("Outage 25% likely by", f"+{w / 2:.1f} h" if w else "not within 24 h")
        c_.metric("Records used", f"{p['history_days']} days", p["confidence"])
        if ev:
            st.info(f"Honesty check: {ev}")
        st.caption(f"Model: {p['model']}. Reserve uses a newsvendor rule with a {mean_h:g} h typical outage; v0, not a guarantee.")
    else:
        st.write("Enter your API key and site id, or upload a CSV, in the sidebar.")
except RuntimeError as e:
    st.error(str(e))
