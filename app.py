"""Streamlit app – Two sub-network ANN for naphtha steam cracking (Ren et al. 2022, re-implementation)."""
from __future__ import annotations
import io, zipfile
import numpy as np
import pandas as pd
import streamlit as st

from naphtha_ann.components import (BULK_NAMES, BULK_LABELS, COMP_NAMES, OP_NAMES, OP_RANGES, OP_LABELS, YIELD_NAMES,
                                    SERIES, SER_IDX, COMP_C)
from naphtha_ann.models import Config
from naphtha_ann.pipeline import (Data, synthetic_data, data_from_frames, template_csvs, run_pipeline, summary_table,
                                  component_table, yield_table, robustness, predict_from_bulk, PAPER_TABLE, STRATEGIES)
from naphtha_ann.reactor import simulate_df
from naphtha_ann import plots

st.set_page_config(page_title='Naphtha cracking ANN', page_icon='🛢️', layout='wide')
S = st.session_state

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title('🛢️ Naphtha cracking ANN')
    st.caption('Re-implementation of Ren et al., *Front. Chem. Eng.* 4:983035 (2022)')
    st.subheader('1 · Data')
    source = st.radio('Data source', ['Synthetic stand-in', 'Upload my CSVs'], help='Synthetic mode tests the *method*; '
                      'absolute numbers will not match the paper.')
    up_bulk = up_comp = up_reac = None
    if source == 'Upload my CSVs':
        up_bulk = st.file_uploader('naphtha_bulk.csv (50×20)', type='csv')
        up_comp = st.file_uploader('naphtha_composition.csv (50×35)', type='csv')
        up_reac = st.file_uploader('reactor_data.csv (optional – otherwise the built-in simulator is used)', type='csv')
    data_seed = st.number_input('Data seed (synthetic)', 0, 10_000, 2022, disabled=source != 'Synthetic stand-in')

    st.subheader('2 · Split & training')
    split_seed = st.number_input('Train/test split seed', 0, 10_000, 2022)
    n_test = st.slider('Test naphtha', 3, 10, 5)
    with st.expander('Advanced settings'):
        n_per_train = st.slider('Reactor rows per training naphtha', 20, 200, 90, 10)
        n_per_test = st.slider('Reactor rows per test naphtha', 20, 200, 94, 10)
        comp_var = st.slider('Composition perturbation (±)', 0.0, 0.4, 0.20, 0.05)
        h_direct = st.slider('Direct ANN hidden neurons', 3, 25, 10)
        h_reactor = st.slider('Reactor ANN hidden neurons', 3, 25, 9)
        st.caption('PIONA sub-network sizes (paper: 7 / 7 / 8 / 5 / 9)')
        h_series = {s: st.slider(s, 2, 20, v, key=f'h_{s}') for s, v in zip(SERIES, (7, 7, 8, 5, 9))}
        feed_restarts = st.slider('Feedstock restarts', 1, 15, 8)
        reactor_restarts = st.slider('Reactor restarts', 1, 8, 3)
        run_scan = st.checkbox('Also run hidden-size scan (slower)', value=False)
    run_btn = st.button('▶ Run pipeline', type='primary', use_container_width=True)
    st.divider()
    st.caption('Single run ≈ 15–30 s on Streamlit Cloud. Results are kept in your session until you re-run.')


def build_cfg() -> Config:
    return Config(n_test=n_test, n_per_train=n_per_train, n_per_test=n_per_test, comp_var=comp_var, h_direct=h_direct,
                  h_series=h_series, h_reactor=h_reactor, feed_restarts=feed_restarts, reactor_restarts=reactor_restarts)


def load_data() -> Data:
    if source == 'Synthetic stand-in':
        return synthetic_data(int(data_seed))
    if up_bulk is None or up_comp is None:
        raise ValueError('Upload at least naphtha_bulk.csv and naphtha_composition.csv.')
    return data_from_frames(pd.read_csv(up_bulk), pd.read_csv(up_comp), pd.read_csv(up_reac) if up_reac else None)


# ----------------------------------------------------------------------------- run
if run_btn:
    try:
        data = load_data()
        if len(data.bulk) - n_test < 10:
            raise ValueError('Too few training naphtha left – reduce the number of test naphtha.')
        bar = st.progress(0.0, text='starting…')
        res = run_pipeline(data, build_cfg(), int(split_seed), scan=run_scan,
                           progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        bar.empty()
        S.update(data=data, res=res, robust=None)
    except Exception as e:  # show a friendly message rather than a stack trace
        st.error(f'Could not run: {e}')

# ----------------------------------------------------------------------------- header
st.title('Direct prediction of steam-cracking products from naphtha bulk properties')
st.markdown('Two chained ANNs: **(1)** bulk properties → 35-component composition (*direct* vs *indirect PIONA* design), '
            '**(2)** composition + operating conditions → 11 product yields.')
if 'res' not in S:
    st.info('👈 Choose a data source and press **Run pipeline** in the sidebar to train the networks.')
    with st.expander('What do the three feedstock strategies mean?', expanded=True):
        st.markdown("""
* **Direct** – one network, 20 bulk properties → 35 component wt%.
* **Indirect** – five sub-networks (one per PIONA series) predict the *normalised* composition inside each series; the output is
  rescaled to the *known* PIONA content, so PIONA is exact by construction (paper Eqs. 4–7).
* **Compared** – the indirect structure deliberately under-trained until its composition error ≈ the direct ANN's. It tests whether the
  indirect design helps only because of lower composition error, or also because PIONA is exact.
""")
    tmpl = template_csvs(synthetic_data(2022))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for n, b in tmpl.items():
            z.writestr(n, b)
    st.download_button('⬇ Download CSV templates (column names + example rows)', buf.getvalue(), 'csv_templates.zip', 'application/zip')
    st.stop()

res, data = S['res'], S['data']
if res['synthetic']:
    st.warning('Running on **synthetic stand-in data** and a simplified reactor model. This tests the method; '
               'absolute errors are not comparable with the paper.')

tabs = st.tabs(['Summary', 'Data', 'Feedstock ANN', 'Reactor ANN', 'Combined model', 'Robustness', 'Predict'])

# ----------------------------------------------------------------------------- Summary
with tabs[0]:
    st.subheader('This run vs the paper')
    tab = summary_table(res)
    c1, c2 = st.columns(2)
    c1.markdown('**This run**'); c1.dataframe(tab.round(3), use_container_width=True)
    c2.markdown('**Paper (Tables 3–6 averages)**'); c2.dataframe(PAPER_TABLE.round(3), use_container_width=True)
    k1, k2, k3 = st.columns(3)
    k1.metric('Feedstock MAE – Indirect vs Direct', f"{tab.loc['Feed MAE (wt%)', 'Indirect']:.2f} wt%",
              f"{tab.loc['Feed MAE (wt%)', 'Indirect'] - tab.loc['Feed MAE (wt%)', 'Direct']:+.2f} vs direct", delta_color='inverse')
    k2.metric('Yield MAE – Indirect vs Direct', f"{tab.loc['Yield MAE (wt%)', 'Indirect']:.2f} wt%",
              f"{tab.loc['Yield MAE (wt%)', 'Indirect'] - tab.loc['Yield MAE (wt%)', 'Direct']:+.2f} vs direct", delta_color='inverse')
    k3.metric('Yield MAE – Indirect vs Compared', f"{tab.loc['Yield MAE (wt%)', 'Indirect']:.2f} wt%",
              f"{tab.loc['Yield MAE (wt%)', 'Indirect'] - tab.loc['Yield MAE (wt%)', 'Compared']:+.2f} vs compared", delta_color='inverse')
    st.caption(f"Train naphtha: {len(res['tr'])} · test naphtha: {len(res['te'])} · reactor rows train/test: "
               f"{len(res['df_tr'])}/{len(res['df_te'])} · compared-ANN iteration cap: {res['fm'].compared_iter} · run time {res['seconds']:.0f}s")
    st.download_button('⬇ Summary (CSV)', tab.to_csv().encode(), 'summary.csv', 'text/csv')
    st.info('With only a handful of test naphtha a single split is noisy – see the **Robustness** tab for repeated random splits.')

# ----------------------------------------------------------------------------- Data
with tabs[1]:
    st.subheader('Naphtha bulk properties (inputs of the feedstock ANN)')
    bdf = pd.DataFrame(data.bulk, columns=BULK_NAMES); bdf['set'] = 'train'; bdf.loc[res['te'], 'set'] = 'test'
    st.dataframe(bdf.round(2), use_container_width=True, height=260)
    st.subheader('Detailed compositions (wt%)')
    cdf = pd.DataFrame(data.comp, columns=COMP_NAMES); cdf['set'] = bdf['set']
    st.dataframe(cdf.round(2), use_container_width=True, height=260)
    st.subheader('Reactor dataset (first rows)')
    st.dataframe(res['df_tr'].head(200).round(3), use_container_width=True, height=240)
    st.caption(f"Operating ranges (paper Table 2): " + ', '.join(f'{k} {v[0]}–{v[1]}' for k, v in OP_RANGES.items()))
    a, b = st.columns(2)
    a.download_button('⬇ Reactor train set (CSV)', res['df_tr'].to_csv(index=False).encode(), 'reactor_train.csv')
    b.download_button('⬇ Reactor test set (CSV)', res['df_te'].to_csv(index=False).encode(), 'reactor_test.csv')

# ----------------------------------------------------------------------------- Feedstock
with tabs[2]:
    st.subheader('Per-component errors on the test naphtha (paper Table 3)')
    ct = component_table(res); st.dataframe(ct.round(2), use_container_width=True, height=330)
    st.download_button('⬇ Table (CSV)', ct.to_csv(index=False).encode(), 'feedstock_errors.csv')
    st.markdown('**Parity plots** (dashed ±10 %, dotted ±20 %)'); st.pyplot(plots.fig_feed_parity(res))
    st.markdown('**PIONA content error per test naphtha** – the indirect and compared ANNs are exact by construction')
    st.pyplot(plots.fig_piona_heat(res))
    if 'scan' in res:
        st.markdown('**Hidden-neuron scan (direct ANN)**'); st.pyplot(plots.fig_scan(res['scan'], res['cfg'].h_direct))

# ----------------------------------------------------------------------------- Reactor
with tabs[3]:
    st.subheader('Reactor ANN alone, with true compositions (paper Table 4)')
    yt = yield_table(res); st.dataframe(yt.round(3), use_container_width=True)
    st.pyplot(plots.fig_reactor_parity(res))

# ----------------------------------------------------------------------------- Combined
with tabs[4]:
    st.subheader('Reactor ANN fed with *predicted* compositions (paper Tables 5 & 6)')
    cols = st.columns(3)
    for c, k in zip(cols, STRATEGIES):
        c.markdown(f'**{k}**'); c.dataframe(yield_table(res, k).round(3), use_container_width=True, height=470)
    prod = st.selectbox('Product to plot', YIELD_NAMES, index=YIELD_NAMES.index('C2H4'))
    st.pyplot(plots.fig_combined_parity(res, prod))

# ----------------------------------------------------------------------------- Robustness
with tabs[5]:
    st.subheader('Repeat over random train/test splits')
    st.markdown('The paper reports one split of 5 test naphtha. Repeating the **whole** pipeline (new reactor data each time) shows how stable '
                'the *indirect < compared < direct* ordering is.')
    n_rep = st.slider('Additional splits', 2, 10, 4)
    if st.button('Run robustness study'):
        bar = st.progress(0.0, text='starting…')
        seeds = [int(split_seed) + 100 + i for i in range(n_rep)]
        try:
            S['robust'] = robustness(data, res['cfg'], seeds, first=res, progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        except Exception as e:
            st.error(f'Robustness study failed: {e}')
        bar.empty()
    if S.get('robust'):
        per_split, agg = S['robust']
        st.dataframe(agg.round(3), use_container_width=True); st.pyplot(plots.fig_robust(per_split))
        n = len(per_split)
        st.markdown(f"* Indirect beats Direct (yield MAE): **{int((per_split.Indirect < per_split.Direct).sum())}/{n}** splits\n"
                    f"* Indirect beats Compared: **{int((per_split.Indirect < per_split.Compared).sum())}/{n}** splits\n"
                    f"* Compared beats Direct: **{int((per_split.Compared < per_split.Direct).sum())}/{n}** splits")
        st.download_button('⬇ Per-split yield MAE (CSV)', per_split.to_csv().encode(), 'robustness.csv')

# ----------------------------------------------------------------------------- Predict
with tabs[6]:
    st.subheader('Predict cracking yields for a naphtha of your own')
    st.caption('Uses the networks trained in this session. Enter the 20 bulk properties and operating conditions. '
               'PIONA contents must sum to 100 wt%.')
    start = st.selectbox('Start from', ['Average training naphtha'] + [f'Test naphtha {i + 1} (row {r})' for i, r in enumerate(res['te'])])
    base = data.bulk[res['tr']].mean(0) if start.startswith('Average') else data.bulk[res['te'][int(start.split()[2]) - 1]]
    edit = st.data_editor(pd.DataFrame({'Property': [BULK_LABELS[n] for n in BULK_NAMES], 'Value': np.round(base, 2)}),
                          hide_index=True, disabled=['Property'], use_container_width=True, height=420, key=f'ed_{start}')
    bulk_row = edit['Value'].astype(float).values
    piona_sum = bulk_row[[BULK_NAMES.index(n) for n in ('nP_wt', 'iP_wt', 'O_wt', 'N_wt', 'A_wt')]].sum()
    if abs(piona_sum - 100) > 0.5:
        st.warning(f'PIONA contents sum to {piona_sum:.1f} wt% (should be ≈100). The indirect ANN scales each series to the value you enter.')
    oc = st.columns(4); ops = {}
    for c, k in zip(oc, OP_NAMES):
        lo, hi = OP_RANGES[k]; ops[k] = c.slider(OP_LABELS[k], float(lo), float(hi), float((lo + hi) / 2), float((hi - lo) / 100))
    strat = st.radio('Feedstock strategy', list(STRATEGIES), index=1, horizontal=True)
    comp, y = predict_from_bulk(res, bulk_row, ops, strat)
    a, b = st.columns([1, 1])
    a.markdown('**Predicted yields (wt%)**'); a.dataframe(pd.DataFrame({'yield wt%': y}, index=YIELD_NAMES).round(2), use_container_width=True)
    b.markdown('**Predicted composition (wt%)**')
    b.dataframe(pd.DataFrame({'wt%': comp}, index=[f'{n}' for n in COMP_NAMES]).round(2), use_container_width=True, height=390)
    st.markdown('**Severity sweep (COT)**')
    cots = np.linspace(*OP_RANGES['COT'], 25)
    sweep = {k: np.array([predict_from_bulk(res, bulk_row, {**ops, 'COT': c}, k)[1] for c in cots]) for k in STRATEGIES}
    sim = None
    if res['synthetic']:
        ci = predict_from_bulk(res, bulk_row, ops, 'Indirect')[0]
        sim = simulate_df(np.repeat(ci[None, :], len(cots), 0), np.column_stack([cots, np.full(len(cots), ops['P']),
                                                                                np.full(len(cots), ops['DR']), np.full(len(cots), ops['RT'])]))
    st.pyplot(plots.fig_cot_sweep(cots, sweep, sim))
    st.caption('Dashed line (synthetic mode only): the stand-in simulator run on the indirect-ANN composition – a sanity check of the reactor ANN.')
