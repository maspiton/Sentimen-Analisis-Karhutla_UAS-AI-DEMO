# Dashboard Analisis Karhutla

## Lokal Windows
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Untuk GPU lokal, pasang wheel PyTorch CUDA resmi sesuai versi driver sebelum menjalankan aplikasi.

## Deploy
Commit `app.py`, `pipeline_utils.py`, `requirements.txt`, `README.md`, dan artefak `results/` yang diperlukan (termasuk tokenizer/config/metadata dan bobot model). Untuk Hugging Face Spaces pilih SDK **Streamlit**; untuk Streamlit Community Cloud pilih repository dan `app.py`. Alternatif yang lebih aman adalah menyimpan bobot `.pt` di Hugging Face Hub dan set `MODEL_DIR` setelah mengunduhnya. CSV di atas 5 MB dapat memperlambat upload/deploy; gunakan Git LFS atau artefak eksternal, dan pertahankan hanya CSV yang ditampilkan aplikasi.
