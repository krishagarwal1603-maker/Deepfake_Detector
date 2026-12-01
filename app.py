import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from detector import MAX_BYTES, analyze_photo, analyze_video, decode_photo, stub_mode
from history import recent, record

st.set_page_config(page_title="Deepfake Detector", page_icon="🎞", layout="wide")
st.title("Deepfake Detector")
if stub_mode():
    st.warning("Demo mode · Scores reflect face brightness only.")


def clear_result():
    st.session_state.pop("result", None)


analyze, history = st.tabs(["Analyze Media", "Analysis History"])
with analyze:
    left, right = st.columns([1, 1], gap="large")
    with left, st.container(border=True):
        upload = st.file_uploader("Upload a video or photo", type=["mp4", "jpg", "jpeg", "png", "webp"],
                                  on_change=clear_result, help="Choose media with one clearly visible face.")
        is_photo = upload is not None and Path(upload.name).suffix.lower() != ".mp4"
        media = "photo" if is_photo else "video"
        photo = None
        valid = upload is not None and 0 < upload.size <= MAX_BYTES
        if valid and is_photo:
            try:
                photo = decode_photo(upload.getvalue())
                st.image(photo, width="stretch")
            except ValueError as exc:
                st.error(str(exc))
                valid = False
        elif valid:
            st.video(upload)
        elif upload is not None:
            st.error("The file is empty." if upload.size == 0 else f"Choose a {media} of 100 MiB or less.")
        if st.button(f"Analyze {media}", type="primary", disabled=not valid):
            clear_result()
            try:
                with st.spinner(f"Analyzing {media}…"):
                    result = analyze_photo(photo) if is_photo else analyze_video(upload.getvalue())
                    record(upload.name, result)
                    st.session_state.result = result
            except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
                st.error(str(exc))
    result = st.session_state.get("result")
    if result is not None:
        with right, st.container(border=True):
            st.markdown(f"### {result['verdict']}")
            a, b = st.columns(2)
            if result["score"] is not None:
                a.metric("Manipulation score", f"{result['score']:.3f}")
            b.metric("Faces analyzed" if is_photo else "Usable frames", result["frames_analyzed"])
            if is_photo:
                if result["score"] is None:
                    st.info("Try a photo with a clearly visible, front-facing face.")
                elif not stub_mode():
                    st.caption("Experimental photo estimate. The model and cutoff were validated on videos.")
            elif result["score"] is None:
                st.info("A face must be visible in at least 4 sampled frames.")
            else:
                frame_data = pd.DataFrame({"seconds": result["frame_timestamps"], "score": result["frame_scores"]})
                chart = alt.Chart(frame_data).mark_line(point=True, color="#60A5FA").encode(
                    x=alt.X("seconds:Q", title="Video time (seconds)"),
                    y=alt.Y("score:Q", title="Manipulation score", scale=alt.Scale(domain=[0, 1])),
                    tooltip=[alt.Tooltip("seconds:Q", format=".2f"), alt.Tooltip("score:Q", format=".3f")])
                st.altair_chart(chart.properties(height=220), width="stretch")
                st.caption("Overall score = average of usable frame scores.")
                if not stub_mode():
                    st.caption("The estimate depends on the training examples. Unfamiliar edits, "
                               "compression, and poor lighting can affect it.")
with history:
    try:
        rows = recent()
        if rows:
            table = pd.DataFrame(rows, columns=["Analyzed at (UTC)", "Filename", "Verdict",
                                                "Score", "Face crops"])
            table["Score"] = ["" if r[3] is None else f"{r[3]:.3f}" for r in rows]
            st.dataframe(table, hide_index=True, width="stretch")
        else:
            st.caption("No analyses yet.")
    except sqlite3.Error as exc:
        st.error(f"Cannot read analysis history: {exc}")

