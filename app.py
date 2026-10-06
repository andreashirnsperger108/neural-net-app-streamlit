"""Host the original TRAIN ME Python exhibit as one persistent Streamlit component."""
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from session_backend import SessionBackend, process_request

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="TRAIN ME · Open House", page_icon="🧠", layout="wide")
st.markdown("""<style>
.stApp{background:#f4f0e7}
.block-container{max-width:none;padding:0!important}
header[data-testid="stHeader"],[data-testid="stToolbar"]{display:none}
[data-testid="stVerticalBlock"]{gap:0}
[data-testid="stCustomComponentV1"] iframe{display:block}
.stElementContainer[data-stale="true"],.stElementContainer[data-stale="true"] iframe{opacity:1!important}
</style>""", unsafe_allow_html=True)
exhibit = components.declare_component("train_me_original", path=str(ROOT / "frontend"))
if "python_backend" not in st.session_state:
    st.session_state.python_backend = SessionBackend()
request = exhibit(response=st.session_state.get("api_response"), key="train_me_lab", default=None)
if isinstance(request, dict) and request.get("id") != st.session_state.get("last_request_id"):
    st.session_state.last_request_id = request.get("id")
    st.session_state.api_response = process_request(st.session_state.python_backend, request)
    st.rerun()
