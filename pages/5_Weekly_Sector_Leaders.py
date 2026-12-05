import streamlit as st
from sector_rotation_shared import render_rotation
st.set_page_config(page_title="Weekly Sector Leaders",page_icon="📈",layout="wide")
st.title("Weekly Sector Leaders vs NIFTY 50")
render_rotation()
