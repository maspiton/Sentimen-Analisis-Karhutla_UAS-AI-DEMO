from pathlib import Path
import base64
import mimetypes
import os
import html
import json
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from pipeline_utils import LABELS, load_lexicon, build_model, predict, inset_score

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = Path(os.getenv("MODEL_DIR", RESULTS_DIR / "indobert_best_model"))

# right_fade menjaga gambar utuh di kanan; tema terang nyaman pada opacity 0.15-0.20.
BG_MODE = "cover"  # pilihan: "right_fade" atau "cover"
BG_OPACITY = 0.14
BG_BLUR_PX = 0
BG_POSITION = "center 78%"  # dipakai pada mode cover agar siluet bawah terlihat
BG_CONTRAST = 1.15
BG_CANDIDATES = [BASE_DIR / "karhutla_1.jpg", BASE_DIR / "karhutla_1.jpeg", BASE_DIR / "karhutla_1.png", BASE_DIR / "karhutla_1.webp"]

st.set_page_config(page_title="Analisis Karhutla", page_icon="🔥", layout="wide")

@st.cache_data
def background_data_uri():
    """Return the first available karhutla background as a safe data URI."""
    for path in BG_CANDIDATES:
        if path.is_file():
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            if mime in {"image/jpeg", "image/png", "image/webp"}:
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                return f"data:{mime};base64,{encoded}"
    return ""

BG_URI = background_data_uri()
BG_IMAGE_CSS = f"url('{BG_URI}')" if BG_URI else "none"
if BG_MODE == "right_fade":
    BG_SIZE_CSS = "auto 100%"
    BG_POSITION_CSS = "right center"
    BG_MASK_DECLARATION = "-webkit-mask-image:linear-gradient(to left, rgba(0,0,0,1) 45%, rgba(0,0,0,0) 100%); mask-image:linear-gradient(to left, rgba(0,0,0,1) 45%, rgba(0,0,0,0) 100%);"
else:
    BG_SIZE_CSS = "cover"
    BG_POSITION_CSS = BG_POSITION
    BG_MASK_DECLARATION = ""

st.markdown(f"""
<style>
:root {{ --terracotta:#C2592A; --charcoal:#282522; --paper:#F7F4EF; --line:#DED7CF; }}
.block-container {{ max-width: 1420px; padding-top: 2.2rem; padding-bottom: 2rem; position:relative; z-index:1; }}
.stApp {{ background-color: #F7F4EF; color: var(--charcoal); position:relative; }}
.stApp::before {{ content:""; position:fixed; inset:0; background-image:{BG_IMAGE_CSS}; background-size:{BG_SIZE_CSS}; background-position:{BG_POSITION_CSS}; background-repeat:no-repeat; opacity:{BG_OPACITY}; filter:grayscale(100%) contrast({BG_CONTRAST}) blur({BG_BLUR_PX}px); {BG_MASK_DECLARATION} pointer-events:none; z-index:0; }}
header[data-testid="stHeader"] {{ background:transparent; z-index:2; }}
main, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stTabs"], [role="dialog"], [data-testid="stPopover"] {{ position:relative; z-index:1; }}
h1, h2, h3 {{ color: var(--charcoal); letter-spacing: -0.02em; }}
.hero {{ padding: .5rem 0 1.2rem; border-bottom: 1px solid var(--line); margin-bottom: 1.2rem; }}
.hero h1 {{ margin: 0; font-size: clamp(1.8rem, 3vw, 2.7rem); }}
.hero p {{ margin: .35rem 0 .8rem; color: #6B625B; }}
.chip, .info-chip {{ display:inline-block; border:1px solid var(--line); border-radius:999px; padding:.22rem .65rem; margin:0 .3rem .25rem 0; background:#FCFAF7; color:#5D554E; font-size:.78rem; }}
.info-chip {{ border-color:#D9A78D; color:#8B401F; }}
.card {{ border:1px solid var(--line); border-radius:12px; padding:1rem 1.1rem; background:#FCFAF7; height:100%; }}
.card h3 {{ margin-top:0; font-size:1.05rem; }}
.sentiment-badge {{ display:inline-block; border-radius:999px; padding:.28rem .7rem; font-weight:700; text-transform:uppercase; font-size:.72rem; letter-spacing:.06em; }}
.badge-negative {{ background:#F2D7D3; color:#923D35; }}
.badge-neutral {{ background:#E2E5E7; color:#4D5960; }}
.badge-positive {{ background:#D9E8D9; color:#376B45; }}
.word-chip {{ display:inline-block; border-radius:999px; padding:.2rem .55rem; margin:.18rem .18rem 0 0; background:#EFE9E2; color:#4B433C; font-size:.8rem; }}
.word-chip.pos {{ background:#D9E8D9; color:#376B45; }}
.word-chip.neg {{ background:#F2D7D3; color:#923D35; }}
.section-note {{ color:#756C64; font-size:.84rem; }}
.footer {{ border-top:1px solid var(--line); margin-top:2rem; padding-top:.8rem; color:#81776F; font-size:.78rem; text-align:center; }}
[data-testid="stMetric"] {{ background:#FCFAF7; border:1px solid var(--line); border-radius:10px; padding:.7rem; }}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def csv(name, **kwargs):
    return pd.read_csv(RESULTS_DIR / name, **kwargs)

@st.cache_data
def text_file(name):
    return (RESULTS_DIR / name).read_text(encoding="utf8")

@st.cache_data
def model_metadata():
    return json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf8"))

def prepare_bertopic_html(source):
    """Patch only the embedded document; preserve all original Plotly scripts/data."""
    patch = r"""
<style>
html, body { margin: 0; padding: 8px 0; background: #FFFFFF; display: flex; justify-content: center; overflow-x: auto; }
.plotly-graph-div { flex: 0 0 auto; }
</style>
<script>
(function () {
  function fitPlot() {
    var plots = document.querySelectorAll('.plotly-graph-div');
    if (!window.Plotly || !plots.length) return false;
    plots.forEach(function (gd) {
      var update = { 'margin.l': 180, 'margin.r': 28, 'width': Math.max(1000, window.innerWidth - 24) };
      Object.keys(gd.layout || {}).forEach(function (key) {
        if (/^yaxis\d*$/.test(key)) update[key + '.automargin'] = true;
      });
      window.Plotly.relayout(gd, update);
      window.Plotly.Plots.resize(gd);
    });
    return true;
  }
  function waitForPlot(attempt) {
    if (fitPlot() || attempt > 40) return;
    window.setTimeout(function () { waitForPlot(attempt + 1); }, 100);
  }
  window.addEventListener('DOMContentLoaded', function () { waitForPlot(0); });
  window.addEventListener('resize', fitPlot);
}());
</script>
"""
    marker = "</body>"
    return source.replace(marker, patch + marker, 1) if marker in source else source + patch

@st.cache_resource
def resources(model_url=None, hf_repo_id=None):
    return (build_model(MODEL_DIR, model_url=model_url, hf_repo_id=hf_repo_id), load_lexicon(RESULTS_DIR / "positive.tsv", 1), load_lexicon(RESULTS_DIR / "negative.tsv", -1))

def optional_secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return None

def fmt_p(value):
    if pd.isna(value):
        return "—"
    if float(value) == 0:
        return "< 1e-300"
    return f"{float(value):.2e}"

def display_table(frame, *, height=None):
    kwargs = {"hide_index": True, "width": "stretch"}
    if height:
        kwargs["height"] = height
    st.dataframe(frame, **kwargs)

def sentiment_badge(label):
    safe = html.escape(str(label))
    return f'<span class="sentiment-badge badge-{safe}">{safe}</span>'

def word_chips(items, kind):
    if not items:
        return '<span class="section-note">Tidak ada kata yang cocok.</span>'
    return " ".join(f'<span class="word-chip {kind}">{html.escape(str(word))}</span>' for word in items)

def set_example(label, text):
    if st.session_state.get("active_example") == label:
        st.session_state.active_example = None
        st.session_state.demo_text = ""
        st.session_state.demo_result = None
    else:
        st.session_state.active_example = label
        st.session_state.demo_text = text
        st.session_state.demo_result = None

def clear_demo():
    st.session_state.active_example = None
    st.session_state.demo_text = ""
    st.session_state.demo_result = None

def manual_text_changed():
    current = st.session_state.get("demo_text", "")
    active = st.session_state.get("active_example")
    examples = st.session_state.get("demo_examples", {})
    if active and current != examples.get(active, ""):
        st.session_state.active_example = None
        st.session_state.demo_result = None

perf = csv("ringkasan_performa_model.csv")
audit = csv("ringkasan_audit_manual.csv")
dataset = csv("dataset_hasil_indobert_karhutla.csv", nrows=0)
audit_n = int(audit["n"].max()) if "n" in audit.columns and not audit.empty else "—"
meta = model_metadata()

st.markdown(f"""
<div class="hero">
<h1>Analisis Sentimen &amp; Topik Karhutla</h1>
<p>Dashboard riset akademik berbasis artefak Kaggle — membaca performa, pergeseran sentimen, topik, dan demo IndoBERT–InSet.</p>
<span class="chip">Total baris data: {len(csv('dataset_hasil_indobert_karhutla.csv')):,}</span>
<span class="chip">Audit manusia: {audit_n}</span>
<span class="chip">Model: IndoBERT vs InSet</span>
<span class="chip">Checkpoint: fold {meta.get('best_fold', '—')}</span>
</div>
""", unsafe_allow_html=True)

t1, t2, t3 = st.tabs(["Ringkasan & Dashboard Riset", "Topik BERTopic & Visualisasi", "Demo Prediksi Langsung"])

with t1:
    st.subheader("Kinerja terhadap audit manusia")
    ipw_bert = perf[(perf.model == "IndoBERT OOF vs Audit Manusia") & (perf.weighting == "IPW")].iloc[0]
    ipw_inset = perf[(perf.model == "InSet vs Audit Manusia") & (perf.weighting == "IPW")].iloc[0]
    with st.container(border=True):
        cols = st.columns(4)
        kpi_labels = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1", "cohen_kappa": "Cohen's Kappa"}
        for col, key in zip(cols, ["accuracy", "macro_f1", "weighted_f1", "cohen_kappa"]):
            delta = ipw_bert[key] - ipw_inset[key]
            if key == "accuracy":
                value_text, delta_text = f"{ipw_bert[key] * 100:.2f}%", f"{delta * 100:+.2f} pp vs InSet"
            else:
                value_text, delta_text = f"{ipw_bert[key]:.4f}", f"{delta:+.4f} vs InSet"
            col.metric(kpi_labels[key], value_text, delta_text)
        st.caption("IndoBERT OOF vs Audit Manusia (IPW). Selisih dibandingkan InSet vs Audit Manusia (IPW).")
    shown_perf = perf.drop(columns=["accuracy_fmt", "macro_f1_fmt", "weighted_f1_fmt", "cohen_kappa_fmt"], errors="ignore").rename(columns={"model":"Model", "evaluation":"Evaluasi", "n":"N", "accuracy":"Accuracy", "macro_f1":"Macro-F1", "weighted_f1":"Weighted-F1", "cohen_kappa":"Cohen's Kappa", "weighting":"Pembobotan"})
    for key in ["Accuracy", "Macro-F1", "Weighted-F1", "Cohen's Kappa"]:
        shown_perf[key] = shown_perf[key].map(lambda value: f"{float(value):.4f}")
    display_table(shown_perf)
    st.warning("IndoBERT vs InSet merupakan weak-label agreement, bukan akurasi terhadap ground-truth manusia.")
    st.divider()
    st.subheader("Uji statistik pergeseran sentimen")
    stat = csv("ringkasan_uji_statistik_final.csv")
    controls = st.columns(2)
    scope = controls[0].selectbox("Scope", sorted(stat.scope.unique()))
    source = controls[1].selectbox("Sumber label", sorted(stat.source.unique()))
    sub = stat[(stat.scope == scope) & (stat.source == source)].copy()
    p_cols = ["chi2_p", "negative_z_p", "p_adj_holm_chi2", "p_adj_holm_negative"]
    for col in p_cols:
        sub[col] = sub[col].map(fmt_p)
    for col in [c for c in sub.columns if c.endswith("_fmt")]:
        sub[col] = sub[col].astype(str)
    display_table(sub)
    with st.expander("Baca ringkasan kesimpulan akhir"):
        st.text(text_file("ringkasan_kesimpulan_akhir.txt"))
    with st.expander("Buka ringkasan audit manual"):
        display_table(audit)

with t2:
    topics = csv("bertopic_topics.csv")
    st.subheader("Topik utama")
    display_table(topics[topics.Topic != -1].rename(columns={"Topic":"Topik", "Count":"Jumlah dokumen", "Name":"Nama", "Representation":"Representasi"}))
    with st.expander("Outlier / Lainnya (-1)"):
        display_table(topics[topics.Topic == -1].rename(columns={"Topic":"Topik", "Count":"Jumlah dokumen", "Name":"Nama", "Representation":"Representasi"}))
    period = csv("ringkasan_topik_periode.csv")
    display_table(period.rename(columns={"topic_label":"Topik", "sebelum":"Sebelum", "sesudah":"Sesudah", "total":"Total", "selisih_sesudah_min_sebelum":"Delta sesudah − sebelum", "status":"Status"}))
    with st.expander("Visualisasi BERTopic"):
        chart_path = RESULTS_DIR / "bertopic_barchart.html"
        if chart_path.is_file():
            # Keep the original Plotly scripts and inject only responsive layout adjustments.
            chart_html = prepare_bertopic_html(text_file("bertopic_barchart.html"))
            components.html(chart_html, height=840, scrolling=True)
        else:
            st.info("Visualisasi BERTopic belum tersedia.")
    st.subheader("Visualisasi evaluasi")
    captions = {"audit_manual_confusion_matrix.png":"Confusion matrix audit manual", "indobert_confusion_matrix.png":"Confusion matrix IndoBERT", "indobert_learning_curve.png":"Kurva pembelajaran IndoBERT", "plot_agregat_sentimen.png":"Agregat sentimen per periode", "plot_sentimen_per_topik.png":"Sentimen berdasarkan topik", "sentiment_keep_core_comparison.png":"Perbandingan sentimen inti karhutla (InSet vs IndoBERT OOF)"}
    imgs = [p for p in RESULTS_DIR.glob("*.png") if p.name in captions or p.name.startswith("sentiment_keep_core_")]
    for row in range(0, len(imgs), 2):
        cols = st.columns(2)
        for col, path in zip(cols, imgs[row:row + 2]):
            col.image(str(path), caption=captions.get(path.name, path.stem.replace("_", " ").title()), width="stretch")
    st.subheader("Contoh tweet")
    search_cols = st.columns([3, 1])
    query = search_cols[0].text_input("Cari teks tweet", placeholder="mis. asap, karhutla, BMKG")
    limit = search_cols[1].selectbox("Baris", [10, 20, 30, 50], index=0)
    data = csv("dataset_hasil_indobert_karhutla.csv")
    view = data[data.text.astype(str).str.contains(query, case=False, na=False)] if query else data
    if not query:
        # Dataset tidak memiliki penanda keep_core/is_core; urutkan default secara transparan
        # berdasarkan sinyal domain dan confidence, tanpa menghapus atau mengubah CSV.
        domain_pattern = r"karhutla|asap|kabut|malaysia|singapura|bmkg"
        domain_hits = view["text"].astype(str).str.count(domain_pattern, flags=2)
        confidence = pd.to_numeric(view["confidence_indobert"], errors="coerce").fillna(0)
        view = view.assign(_domain_hits=domain_hits, _confidence=confidence).sort_values(
            ["_domain_hits", "_confidence"], ascending=[False, False], kind="mergesort"
        )
    display_table(view.head(limit)[["text", "periode", "polarity", "prediksi_indobert", "confidence_indobert"]], height=400)

with t3:
    if "demo_text" not in st.session_state:
        st.session_state.demo_text = ""
    if "active_example" not in st.session_state:
        st.session_state.active_example = None
    if "demo_result" not in st.session_state:
        st.session_state.demo_result = None
    examples = {"Negatif": "Karhutla parah, asapnya bikin sesak dan warga sangat menderita.", "Netral (Faktual)": "BMKG melaporkan titik panas terdeteksi di Kalimantan.", "Positif": "Terima kasih petugas, penanganan karhutla sangat baik dan berhasil."}
    st.session_state.demo_examples = examples
    st.subheader("Demo prediksi langsung")
    st.caption("Pilih contoh untuk mengisi teks, atau tulis kalimat bahasa Indonesia sendiri.")
    button_cols = st.columns(3)
    for col, (label, example) in zip(button_cols, examples.items()):
        active = st.session_state.active_example == label
        col.button(label, key=f"example_{label}", type="primary" if active else "secondary", width="stretch", on_click=set_example, args=(label, example))
    st.text_area("Teks bahasa Indonesia", key="demo_text", height=125, placeholder="Tuliskan teks yang ingin dianalisis…", on_change=manual_text_changed)
    action_cols = st.columns([1, 1, 4])
    analyze = action_cols[0].button("Analisis", type="primary", width="stretch")
    action_cols[1].button("Bersihkan", width="stretch", on_click=clear_demo)
    if analyze:
        if not st.session_state.demo_text.strip():
            st.session_state.demo_result = None
            st.info("Silakan masukkan teks terlebih dahulu untuk dianalisis.")
        else:
            model_url = os.getenv("MODEL_URL") or optional_secret("MODEL_URL")
            hf_repo_id = os.getenv("HF_REPO_ID") or optional_secret("HF_REPO_ID")
            try:
                with st.spinner("Memuat checkpoint IndoBERT…"):
                    (model, tokenizer, model_meta), pos, neg = resources(model_url, hf_repo_id)
            except Exception as exc:
                st.warning(f"Checkpoint IndoBERT belum tersedia atau gagal diunduh. InSet tetap dapat digunakan. Detail: {exc}")
                model = tokenizer = model_meta = None
            if model is not None:
                bert_label, probabilities = predict(model, tokenizer, st.session_state.demo_text)
            else:
                bert_label, probabilities = "unavailable", [0.0, 0.0, 0.0]
            pos, neg = load_lexicon(RESULTS_DIR / "positive.tsv", 1), load_lexicon(RESULTS_DIR / "negative.tsv", -1)
            inset_value, inset_label, positive_hits, negative_hits = inset_score(st.session_state.demo_text, pos, neg)
            st.session_state.demo_result = {"bert_label": bert_label, "probabilities": probabilities, "inset_value": inset_value, "inset_label": inset_label, "positive_hits": positive_hits, "negative_hits": negative_hits, "model_meta": model_meta}
    result = st.session_state.get("demo_result")
    if result:
        bert_label = result["bert_label"]
        inset_label = result["inset_label"]
        probabilities = result["probabilities"]
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(f"<div class='card'><h3>IndoBERT</h3>{sentiment_badge(bert_label)} <span class='info-chip'>confidence {max(probabilities) * 100:.1f}%</span><p class='section-note'>Probabilitas tiga kelas</p></div>", unsafe_allow_html=True)
                st.metric("Label", bert_label)
                chart_rows = "".join(f"<div style='display:grid;grid-template-columns:75px 1fr 55px;gap:8px;align-items:center;margin:.42rem 0;font-size:.82rem'><span>{label.title()}</span><div style='background:#E9E3DC;border-radius:5px;height:12px'><div style='width:{prob * 100:.2f}%;background:#C2592A;border-radius:5px;height:12px'></div></div><strong>{prob * 100:.1f}%</strong></div>" for label, prob in zip(LABELS, probabilities))
                st.html(chart_rows)
        with c2:
            with st.container(border=True):
                st.markdown(f"<div class='card'><h3>InSet Lexicon</h3>{sentiment_badge(inset_label)} <span class='info-chip'>skor polaritas {result['inset_value']:.2f}</span><p class='section-note'>Kata positif terdeteksi</p>{word_chips([x[0] for x in result['positive_hits']], 'pos')}<p class='section-note'>Kata negatif terdeteksi</p>{word_chips([x[0] for x in result['negative_hits']], 'neg')}</div>", unsafe_allow_html=True)
                st.metric("Label", inset_label)
        fold = result["model_meta"].get("best_fold")
        val_f1 = result["model_meta"].get("val_macro_f1")
        fold_note = f"Checkpoint fold terbaik: fold {fold}" + (f" · val Macro-F1 {float(val_f1):.4f}" if val_f1 is not None else "")
        st.caption(f"{fold_note}. Prediksi teks bebas bersifat indikatif/eksperimental; model dilatih dari weak label InSet dan divalidasi pada {audit_n} sampel audit manusia.")

st.markdown('<div class="footer">Proyek UAS · Analisis sentimen & topik karhutla</div>', unsafe_allow_html=True)
