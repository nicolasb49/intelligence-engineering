"""Monitoring page with the numbers of all requests so far.

Streamlit adds this file to the sidebar because it is in app/pages. The numbers come from
GET /monitoring, the page does not open the database itself.
"""
import streamlit as st

from api_client import BackendError, call_backend

RECENT_REQUESTS = 50


def show_key_figures(summary):
    """The four most important numbers, the others in one line below."""
    images, inference, confidence, failed = st.columns(4)
    images.metric("Verarbeitete Bilder", summary["processed_images"])
    inference.metric("Ø Inferenzzeit", f"{summary['mean_inference_ms'] or 0:.1f} ms")
    # None as long as nothing was detected.
    has_scores = summary["mean_confidence"] is not None
    confidence.metric("Ø Konfidenz", f"{summary['mean_confidence']:.2f}" if has_scores else "–")
    failed.metric("Fehlgeschlagene Anfragen", summary["requests"]["failed"])
    st.caption(f"Anfragen gesamt: {summary['requests']['total']} · "
               f"Ø API-Zeit: {summary['mean_api_ms'] or 0:.1f} ms · "
               f"Erkannte Objekte: {summary['detected_objects']} · "
               f"Ø Objekte pro Bild: {summary['mean_objects_per_image'] or 0:.1f}")


def show_classes(classes):
    """Distribution of the detected classes as chart and table."""
    st.subheader("Erkannte Klassen")
    if not classes:
        st.info("Bisher wurden keine Objekte erkannt.")
        return
    rows = [{"Klasse": name, "Anzahl": values["count"], "Ø Konfidenz": values["mean_confidence"]}
            for name, values in classes.items()]
    chart, table = st.columns([2, 1])
    chart.bar_chart(rows, x="Klasse", y="Anzahl", horizontal=True, sort="-Anzahl", height=60 + 45 * len(rows))
    table.dataframe(rows, hide_index=True)


def show_recent(recent):
    """Inference time of the last requests and the requests themselves."""
    successful = [request for request in recent if request["status"] == 200]
    st.subheader(f"Inferenzzeit der letzten {len(successful)} Bilder")
    st.line_chart([{"Bild": number, "Inferenzzeit (ms)": request["inference_ms"]}
                   for number, request in enumerate(successful, start=1)], x="Bild", y="Inferenzzeit (ms)", height=250)
    with st.expander(f"Letzte {len(recent)} Anfragen, neueste zuerst"):
        st.dataframe([{"Zeit": request["time"], "Modell": request["model"], "Status": request["status"],
                       "Inferenz (ms)": request["inference_ms"], "API (ms)": request["api_ms"],
                       "Objekte": request["objects"], "Klassen": ", ".join(request["classes"])}
                      for request in reversed(recent)], hide_index=True)


def main():
    st.set_page_config(page_title="MirrorCam Monitoring", layout="wide")
    st.title("Monitoring")
    # Every click reruns the page, so the button needs no code.
    st.button("Aktualisieren")
    try:
        summary = call_backend("GET", "/monitoring", params={"recent": RECENT_REQUESTS})
    except BackendError as error:
        st.error(str(error))
        return
    if not summary["requests"]["total"]:
        st.info("Noch keine Anfragen. Lade auf der Startseite ein Bild hoch.")
        return
    show_key_figures(summary)
    show_classes(summary["classes"])
    if summary["processed_images"]:
        show_recent(summary["recent"])


main()
