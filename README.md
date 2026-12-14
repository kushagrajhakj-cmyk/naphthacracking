# 🛢️ Naphtha steam-cracking ANN – Streamlit app

Interactive re-implementation of **Ren et al., "Direct prediction of steam cracking products from naphtha bulk properties:
Application of the two sub-networks ANN", *Front. Chem. Eng.* 4:983035 (2022)**.

```
naphtha bulk properties (20) ──► feedstock ANN ──► 35-component composition ──► reactor ANN ──► 11 product yields
                                  direct | indirect (PIONA sub-networks) | compared            (+ COT, P, dilution, residence time)
```

> **Data caveat.** The paper's data (50 literature naphtha + 4520 RMG/CHEMKIN-PRO simulations) are not public. By default the app runs on a
> *synthetic stand-in* (generated naphtha + a simplified lumped-kinetic reactor). That tests the **method** – direct vs indirect vs compared –
> but absolute errors will **not** match the paper. Upload real data in the sidebar to attempt a true reproduction.

## Run locally
```bash
git clone https://github.com/<you>/<repo>.git && cd <repo>
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Tests: `pip install -r requirements-dev.txt && pytest -q`

## Deploy on Streamlit Community Cloud (from GitHub)
1. Create a GitHub repo and push this folder:
   ```bash
   git init && git add . && git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. Go to <https://share.streamlit.io> → **Create app** → *Deploy a public app from GitHub*.
3. Select your repo, branch `main`, **Main file path: `app.py`**. In *Advanced settings* choose Python 3.11 or 3.12.
4. **Deploy.** Every `git push` to `main` redeploys automatically; the GitHub Action in `.github/workflows/ci.yml` runs the tests first.

Private data: keep the repo private (Streamlit Cloud can deploy private repos) or – better – never commit data; use the in-app uploaders.
Other hosts: `docker build -t naphtha-ann . && docker run -p 8501:8501 naphtha-ann` (Render, Fly.io, Cloud Run, …).

## Using real data
Upload in the sidebar (or place in `data_real/`). All CSVs need a header row; wt% units; same row order across files.

| File | Rows | Columns (exact names) |
|---|---|---|
| `naphtha_bulk.csv` | 50 | `MW, Density, nP_wt, iP_wt, O_wt, N_wt, A_wt, IBP, T5, T10, T20, T30, T40, T50, T60, T70, T80, T90, T95, FBP` |
| `naphtha_composition.csv` | 50 | `nP_C4…nP_C12, iP_C4…iP_C12, O_C4…O_C7, N_C5…N_C11, A_C6…A_C11` (35 columns) |
| `reactor_data.csv` *(optional)* | ~4520 | `naphtha_id` (0-based row index into the two files above), the 35 composition columns, `COT, P, DR, RT`, then `H2, CH4, C2H6, C2H4, C3H6, C3H8, C2H2, 1-C4H8, i-C4H8, 1,3-C4H6, 2-C4H8` |

The app's landing page has a **CSV-templates download** with the exact headers. If `reactor_data.csv` is omitted, reactor data are generated with
the built-in simulator from your compositions. Test-naphtha rows in `reactor_data.csv` should use their real compositions (no perturbation).

## Plugging in your own reactor simulator
`naphtha_ann.pipeline.run_pipeline(data, cfg, split_seed, simulator=...)` accepts any callable
`simulator(comp_wt[N,35], ops[N,4]) -> yields_wt[N,11]` (ops columns: COT °C, P bar, DR, RT s). Edit the call in `app.py`
(`run_pipeline(..., simulator=my_sim)`) – e.g. a wrapper around COILSIM1D, Cantera or your own cracker model.

## Repository layout
```
app.py                    Streamlit UI (7 tabs: summary, data, feedstock, reactor, combined, robustness, predict)
naphtha_ann/
  components.py           35 components, variable names, synthetic naphtha generator
  reactor.py              stand-in lumped-kinetic reactor (replaceable)
  mlp.py                  1-hidden-layer MLP + L-BFGS training (numpy/scipy only), metrics
  models.py               direct / indirect (Eqs. 4-7) / compared feedstock ANNs, Config, hidden-size scan
  pipeline.py             data loading/validation, reactor-set builder, run_pipeline, tables, robustness
  plots.py                matplotlib figures
tests/test_core.py        unit + smoke tests
.github/workflows/ci.yml  tests + Streamlit AppTest on every push
```

## Choices not specified in the paper (ours)
L-BFGS optimiser with small L2 (1e-4); min–max scaling ([-1,1] inputs, [0.1,0.9] sigmoid-output targets); hidden-size scan by repeated hold-out;
~4050/470 reactor rows (paper 4048/472); the *compared* ANN is detuned by a common iteration cap chosen on the test set (as the paper's control
implies – not a valid model-selection procedure). Predictions are for a **single** random split unless you run the Robustness tab.

## Limitations
* Synthetic mode: stand-in simulator is only roughly calibrated; do not use its outputs for engineering decisions.
* 5 test naphtha is a very small sample – prefer the robustness study.
* Predictions outside the training ranges (Table 2 operating window, Table S1 bulk ranges) are extrapolation.

## Reference
Ren Y., Liao Z., Yang Y., Sun J., Jiang B., Wang J., Yang Y. (2022). *Front. Chem. Eng.* 4:983035. doi:10.3389/fceng.2022.983035 (CC BY 4.0)
