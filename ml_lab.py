"""
ml_lab.py — Deep-learning, regularization and explainability pages
for the Student Social Media Addiction dashboard.

Pages provided (called from streamlit_app.py):
    render_model_lab(df, style_chart)        -> ANN vs classic models, neuron study, live trainer
    render_regularization_lab(df, style_chart) -> baseline vs Dropout / EarlyStopping / L2
    render_explainability(df, style_chart)   -> SHAP + LIME + faithfulness comparison

The ANN is a small PyTorch MLP (Dense -> activation -> [Dropout] -> ... -> sigmoid)
trained with binary cross-entropy + Adam, i.e. the same recipe as the Keras labs.
"""

import copy
import time
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             average_precision_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

FEATURES = ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night",
            "Mental_Health_Score", "Conflicts_Over_Social_Media", "Academic_Num"]
NICE = {"Age": "Age", "Avg_Daily_Usage_Hours": "Daily Usage (h)",
        "Sleep_Hours_Per_Night": "Sleep (h)", "Mental_Health_Score": "Mental Health",
        "Conflicts_Over_Social_Media": "Conflicts", "Academic_Num": "Academic Level"}
ACADEMIC_MAP = {"High School": 0, "Undergraduate": 1, "Graduate": 2}
PALETTE = ["#C06EFF", "#FF5FA2", "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#14B8A6"]
_trapz = getattr(np, 'trapezoid', None) or np.trapz
THRESHOLD = 7  # Addicted_Score >= 7  -> "highly addicted" (same as the ML Prediction page)


# =============================================================================
# DATA
# =============================================================================
@st.cache_data(show_spinner=False)
def get_splits(df: pd.DataFrame, seed: int = 42):
    """60 / 20 / 20 stratified train / validation / test split, scaler fit on train only."""
    d = df.copy()
    d["Academic_Num"] = d["Academic_Level"].map(ACADEMIC_MAP).fillna(1)
    X = d[FEATURES].astype(float).values
    y = (d["Addicted_Score"] >= THRESHOLD).astype(int).values
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=seed, stratify=y_tmp)
    sc = StandardScaler().fit(X_tr)
    return {
        "Xtr": sc.transform(X_tr), "Xva": sc.transform(X_va), "Xte": sc.transform(X_te),
        "ytr": y_tr, "yva": y_va, "yte": y_te,
        "Xte_raw": X_te, "scaler": sc,
    }


# =============================================================================
# ANN (PyTorch MLP with Keras-style regularisation)
# =============================================================================
def build_mlp(n_in, hidden, dropout, activation):
    act = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}[activation]
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), act()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))  # sigmoid is folded into BCEWithLogitsLoss
    return nn.Sequential(*layers)


def predict_proba(model, X) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(np.asarray(X), dtype=torch.float32))).squeeze(1).numpy()


def train_ann(S, hidden=(32,), dropout=0.0, l2=0.0, epochs=50, lr=1e-3, activation="relu",
              early_stop=False, patience=10, batch_size=32, train_frac=1.0, seed=42):
    """Train an MLP. `l2` is a Keras-style penalty  l2 * sum(W^2)  added to the loss."""
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    Xtr, ytr = S["Xtr"], S["ytr"]
    if train_frac < 1.0:
        idx = rng.choice(len(Xtr), max(8, int(len(Xtr) * train_frac)), replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]

    model = build_mlp(Xtr.shape[1], hidden, dropout, activation)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.float32).unsqueeze(1)
    Xv = torch.as_tensor(S["Xva"], dtype=torch.float32)
    yv = torch.as_tensor(S["yva"], dtype=torch.float32).unsqueeze(1)

    hist = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
    best_val, best_state, best_epoch, wait, stopped = np.inf, None, 0, 0, None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            loss = bce(model(Xt[b]), yt[b])
            if l2 > 0:
                loss = loss + l2 * sum((m.weight ** 2).sum() for m in model if isinstance(m, nn.Linear))
            opt.zero_grad(); loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            lt, lv = model(Xt), model(Xv)
            hist["loss"].append(bce(lt, yt).item())
            hist["val_loss"].append(bce(lv, yv).item())
            hist["acc"].append(((lt > 0).float() == yt).float().mean().item())
            hist["val_acc"].append(((lv > 0).float() == yv).float().mean().item())

        if hist["val_loss"][-1] < best_val - 1e-5:
            best_val, best_epoch, wait = hist["val_loss"][-1], ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if early_stop and wait >= patience:
                stopped = ep
                break

    if early_stop and best_state is not None:        # restore_best_weights=True
        model.load_state_dict(best_state)
    return {"model": model, "history": hist, "best_epoch": best_epoch,
            "stopped_epoch": stopped, "n_epochs_run": len(hist["loss"]),
            "n_params": sum(p.numel() for p in model.parameters())}


# =============================================================================
# METRICS
# =============================================================================
def metrics_from_proba(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, yhat),
            "Precision": precision_score(y, yhat, zero_division=0),
            "Recall": recall_score(y, yhat, zero_division=0),
            "F1": f1_score(y, yhat, zero_division=0),
            "ROC-AUC": roc_auc_score(y, p),
            "PR-AUC": average_precision_score(y, p)}


def curves_figure(y, probas: dict, style_chart):
    """ROC (left) and Precision-Recall (right) for several models."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC curve", "Precision–Recall curve"))
    for i, (name, p) in enumerate(probas.items()):
        c = PALETTE[i % len(PALETTE)]
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC {auc(fpr, tpr):.3f})",
                                 line=dict(color=c, width=2.5), legendgroup=name), 1, 1)
        fig.add_trace(go.Scatter(x=rc, y=pr, name=f"{name} (AP {average_precision_score(y, p):.3f})",
                                 line=dict(color=c, width=2.5), legendgroup=name, showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#9CA3AF", dash="dash"),
                             name="Chance", showlegend=False), 1, 1)
    base = float(np.mean(y))
    fig.add_trace(go.Scatter(x=[0, 1], y=[base, base], line=dict(color="#9CA3AF", dash="dash"),
                             name="Chance", showlegend=False), 1, 2)
    fig.update_xaxes(title_text="False positive rate", row=1, col=1)
    fig.update_yaxes(title_text="True positive rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    style_chart(fig, 420)
    fig.update_xaxes(gridcolor="#E5E7EB"); fig.update_yaxes(gridcolor="#E5E7EB")
    return fig


def history_figure(h, best_epoch, title, style_chart, stopped=None):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Loss (BCE)", "Accuracy"))
    ep = list(range(1, len(h["loss"]) + 1))
    for col, (a, b) in enumerate([("loss", "val_loss"), ("acc", "val_acc")], start=1):
        fig.add_trace(go.Scatter(x=ep, y=h[a], name="Train", line=dict(color="#C06EFF", width=2.5),
                                 showlegend=(col == 1)), 1, col)
        fig.add_trace(go.Scatter(x=ep, y=h[b], name="Validation", line=dict(color="#FF5FA2", width=2.5, dash="dash"),
                                 showlegend=(col == 1)), 1, col)
        if best_epoch:
            fig.add_vline(x=best_epoch, line=dict(color="#10B981", dash="dot"), row=1, col=col)
        fig.update_xaxes(title_text="Epoch", row=1, col=col)
    style_chart(fig, 380)
    fig.update_layout(title=dict(text=title, x=0.0, y=0.98), margin=dict(t=90, b=50, l=50, r=20))
    return fig


def confusion_figure(y, p, style_chart):
    cm = confusion_matrix(y, (p >= 0.5).astype(int))
    fig = go.Figure(go.Heatmap(z=cm, x=["Pred: Not High", "Pred: High"], y=["Actual: Not High", "Actual: High"],
                               text=cm, texttemplate="%{text}", textfont=dict(size=20),
                               colorscale=[[0, "#FDF2F8"], [1, "#C06EFF"]], showscale=False))
    fig.update_yaxes(autorange='reversed')
    return style_chart(fig, 300)


# =============================================================================
# CACHED EXPERIMENTS
# =============================================================================
@st.cache_resource(show_spinner=False)
def classic_models(_S, key):
    S = _S
    out = {}
    t = time.time()
    lr = LogisticRegression(max_iter=1000, random_state=42).fit(S["Xtr"], S["ytr"])
    out["Logistic Regression"] = (lr, time.time() - t)
    t = time.time()
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42).fit(S["Xtr"], S["ytr"])
    out["Random Forest"] = (rf, time.time() - t)
    return out


@st.cache_resource(show_spinner=False)
def default_ann(_S, key):
    """The 'production' ANN reused by the leaderboard and the explainability page."""
    t = time.time()
    r = train_ann(_S, hidden=(32, 16), dropout=0.2, l2=1e-3, epochs=150, lr=2e-3,
                  early_stop=True, patience=15)
    r["time"] = time.time() - t
    return r


@st.cache_data(show_spinner=False)
def neuron_study(_S, key, sizes, epochs, lr):
    rows, hist = [], {}
    for n in sizes:
        t = time.time()
        r = train_ann(_S, hidden=(n,), epochs=epochs, lr=lr)
        m = metrics_from_proba(_S["yte"], predict_proba(r["model"], _S["Xte"]))
        rows.append({"Neurons": n, "Parameters": r["n_params"],
                     "Train Acc": r["history"]["acc"][-1], "Val Acc": r["history"]["val_acc"][-1],
                     "Test Acc": m["Accuracy"], "Test F1": m["F1"], "Test ROC-AUC": m["ROC-AUC"],
                     "Time (s)": time.time() - t})
        hist[n] = r["history"]
    return pd.DataFrame(rows), hist


@st.cache_data(show_spinner=False)
def regularization_experiment(_S, key, hidden, epochs, lr, train_frac, dropout, l2, patience):
    configs = {
        "Baseline":            dict(dropout=0.0,     l2=0.0, early_stop=False),
        "Dropout":             dict(dropout=dropout, l2=0.0, early_stop=False),
        "Early Stopping":      dict(dropout=0.0,     l2=0.0, early_stop=True),
        "L2 Regularization":   dict(dropout=0.0,     l2=l2,  early_stop=False),
        "Dropout + L2 + ES":   dict(dropout=dropout, l2=l2,  early_stop=True),
    }
    out = {}
    for name, c in configs.items():
        r = train_ann(_S, hidden=hidden, epochs=epochs, lr=lr, train_frac=train_frac,
                      patience=patience, **c)
        p_te = predict_proba(r["model"], _S["Xte"])
        p_tr = predict_proba(r["model"], _S["Xtr"])
        m = metrics_from_proba(_S["yte"], p_te)
        out[name] = {"history": r["history"], "best_epoch": r["best_epoch"],
                     "stopped_epoch": r["stopped_epoch"], "epochs_run": r["n_epochs_run"],
                     "train_acc_final": accuracy_score(_S["ytr"], (p_tr >= .5).astype(int)),
                     "test": m, "cfg": c}
    return out


# =============================================================================
# PAGE 1 — MODEL LAB
# =============================================================================
def render_model_lab(df, style_chart):
    S = get_splits(df)
    key = len(df)
    st.markdown('<div class="section-header">🧪 Model Lab — ANN vs Classic Models</div>', unsafe_allow_html=True)
    st.markdown(
        "An **Artificial Neural Network** (Dense layers → ReLU → Dropout → sigmoid, trained with "
        "**binary cross-entropy + Adam**) is compared with Logistic Regression and Random Forest on the same "
        f"60 / 20 / 20 train / validation / test split. Target: **Addicted_Score ≥ {THRESHOLD}**."
    )
    majority = max(S["yte"].mean(), 1 - S["yte"].mean())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train / Val / Test", f"{len(S['ytr'])} / {len(S['yva'])} / {len(S['yte'])}")
    c2.metric("Inputs", f"{len(FEATURES)} features")
    c3.metric("Positive class (test)", f"{S['yte'].mean()*100:.1f}%")
    c4.metric("Majority-class accuracy", f"{majority*100:.1f}%",
              help="Accuracy of a model that always predicts the larger class — the bar a real model must clear.")

    tab1, tab2, tab3 = st.tabs(["🏆 Leaderboard", "🔢 Neuron-Count Study", "🛠️ Train Your Own ANN"])

    # ---- Leaderboard --------------------------------------------------------
    with tab1:
        with st.spinner("Training models…"):
            cm = classic_models(S, key)
            ann = default_ann(S, key)
        probas = {name: mdl.predict_proba(S["Xte"])[:, 1] for name, (mdl, _) in cm.items()}
        probas["ANN (32-16, Dropout+L2+ES)"] = predict_proba(ann["model"], S["Xte"])
        times = {n: t for n, (_, t) in cm.items()}
        times["ANN (32-16, Dropout+L2+ES)"] = ann["time"]

        rows = []
        for name, p in probas.items():
            m = metrics_from_proba(S["yte"], p)
            rows.append({"Model": name, **m, "Train time (s)": times[name]})
        board = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
        st.dataframe(board.style.format({c: "{:.3f}" for c in board.columns if c != "Model"})
                     .background_gradient(subset=["ROC-AUC", "F1"], cmap="PuRd", low=0, high=0.45),
                     use_container_width=True, hide_index=True)
        st.info("💡 Accuracy alone can mislead (see the majority-class baseline above). **ROC-AUC, PR-AUC and F1** "
                "show how well each model *ranks* and balances precision vs recall.")

        st.plotly_chart(curves_figure(S["yte"], probas, style_chart), use_container_width=True)

        left, right = st.columns(2)
        with left:
            pick = st.selectbox("Confusion matrix for:", list(probas), index=len(probas) - 1)
            st.plotly_chart(confusion_figure(S["yte"], probas[pick], style_chart), use_container_width=True)
        with right:
            st.plotly_chart(history_figure(ann["history"], ann["best_epoch"],
                                           f"ANN training curves (best epoch {ann['best_epoch']}, "
                                           f"stopped {ann['stopped_epoch'] or ann['n_epochs_run']})",
                                           style_chart), use_container_width=True)

    # ---- Neuron study ------------------------------------------------------
    with tab2:
        st.markdown("**Does more neurons = better?** One hidden layer, same data, same epochs.")
        c1, c2 = st.columns(2)
        ep = c1.slider("Epochs", 5, 100, 30, key="ns_ep")
        lr = c2.select_slider("Learning rate", [1e-3, 3e-3, 1e-2], value=3e-3, key="ns_lr")
        sizes = (2, 4, 8, 16, 32, 64, 128)
        with st.spinner("Training 7 networks…"):
            tbl, hist = neuron_study(S, key, sizes, ep, lr)
        fig = go.Figure()
        for col, c in [("Train Acc", "#C06EFF"), ("Val Acc", "#FF5FA2"), ("Test Acc", "#3B82F6")]:
            fig.add_trace(go.Scatter(x=tbl["Neurons"], y=tbl[col], mode="lines+markers", name=col,
                                     line=dict(color=c, width=3)))
        fig.add_trace(go.Scatter(x=tbl["Neurons"], y=tbl["Test ROC-AUC"], mode="lines+markers", name="Test ROC-AUC",
                                 line=dict(color="#10B981", width=3, dash="dot")))
        fig.update_xaxes(type="log", title_text="Hidden neurons (log scale)", tickvals=list(sizes))
        fig.update_yaxes(title_text="Score")
        st.plotly_chart(style_chart(fig, 420), use_container_width=True)
        st.dataframe(tbl.style.format({"Train Acc": "{:.3f}", "Val Acc": "{:.3f}", "Test Acc": "{:.3f}",
                                       "Test F1": "{:.3f}", "Test ROC-AUC": "{:.3f}", "Time (s)": "{:.2f}"}),
                     use_container_width=True, hide_index=True)
        best = tbl.loc[tbl["Test ROC-AUC"].idxmax()]
        smallest = tbl.loc[tbl["Test ROC-AUC"] >= best["Test ROC-AUC"] - 0.005].iloc[0]
        st.success(f"Best test ROC-AUC: **{int(best['Neurons'])} neurons** ({best['Test ROC-AUC']:.3f}). "
                   f"The smallest network within 0.005 of that is **{int(smallest['Neurons'])} neurons** "
                   f"({int(smallest['Parameters'])} parameters) — extra capacity beyond this adds cost, not accuracy.")

    # ---- Custom trainer ----------------------------------------------------
    with tab3:
        st.markdown("Design your own network and watch it learn.")
        c1, c2, c3, c4 = st.columns(4)
        n_layers = c1.selectbox("Hidden layers", [1, 2, 3], index=1)
        neurons = c2.select_slider("Neurons / layer", [4, 8, 16, 32, 64, 128], value=32)
        act = c3.selectbox("Activation", ["relu", "tanh", "sigmoid"])
        lr = c4.select_slider("Learning rate", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], value=1e-3, key="cu_lr")
        c1, c2, c3 = st.columns(3)
        epochs = c1.slider("Epochs", 5, 200, 40, key="cu_ep")
        drop = c2.slider("Dropout", 0.0, 0.7, 0.0, 0.05, key="cu_dr")
        bs = c3.select_slider("Batch size", [8, 16, 32, 64, 128], value=32)
        if st.button("🚀 Train network", type="primary"):
            with st.spinner("Training…"):
                r = train_ann(S, hidden=tuple([neurons] * n_layers), dropout=drop, epochs=epochs, lr=lr,
                              activation=act, batch_size=bs)
            p = predict_proba(r["model"], S["Xte"])
            m = metrics_from_proba(S["yte"], p)
            cols = st.columns(6)
            for c, (k, v) in zip(cols, m.items()):
                c.metric(k, f"{v:.3f}")
            st.caption(f"Architecture: {len(FEATURES)} → " + " → ".join(str(neurons) for _ in range(n_layers))
                       + f" → 1 • {r['n_params']:,} trainable parameters")
            st.plotly_chart(history_figure(r["history"], r["best_epoch"], "Training curves", style_chart),
                            use_container_width=True)
            st.plotly_chart(curves_figure(S["yte"], {"Your ANN": p}, style_chart), use_container_width=True)
        else:
            st.info("Choose a configuration and press **Train network**.")


# =============================================================================
# PAGE 2 — REGULARIZATION LAB
# =============================================================================
def render_regularization_lab(df, style_chart):
    S = get_splits(df)
    key = len(df)
    st.markdown('<div class="section-header">🛡️ Regularization Lab — Fighting Overfitting</div>', unsafe_allow_html=True)
    st.markdown(
        "A deliberately **over-sized network** is trained five ways. Overfitting shows up as training loss "
        "falling while **validation loss rises** (the train–validation gap)."
    )
    with st.expander("📘 Theory: overfitting & the three fixes"):
        st.markdown(
            """
- **Overfitting** – the model memorises noise in the training set; train accuracy ↑, validation accuracy ↓.
  **Underfitting** – too simple to learn the pattern; both are poor.
- **Dropout (rate p)** – randomly zeroes a fraction p of neurons each step, so no neuron can rely on specific others
  → an implicit ensemble of thinned networks.
- **Early Stopping (patience, restore best weights)** – stop when validation loss has not improved for *patience* epochs
  and roll back to the best epoch.
- **L2 regularization (weight decay)** – adds λ·ΣW² to the loss, shrinking weights towards zero for smoother functions.
  (L1 adds λ·Σ|W| and drives weights to exactly zero → sparsity.)
            """)

    c1, c2, c3 = st.columns(3)
    h1 = c1.select_slider("Hidden layer 1", [16, 32, 64, 128, 256], value=128)
    h2 = c2.select_slider("Hidden layer 2", [0, 16, 32, 64, 128, 256], value=64,
                          help="0 = single hidden layer")
    epochs = c3.slider("Max epochs", 30, 300, 120)
    c1, c2, c3, c4 = st.columns(4)
    frac = c1.slider("Training data used", 0.1, 1.0, 0.3, 0.05,
                     help="Less data → easier to overfit. Lower this to exaggerate the effect.")
    drop = c2.slider("Dropout rate", 0.1, 0.7, 0.4, 0.05)
    l2 = c3.select_slider("L2 strength λ", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], value=3e-3)
    pat = c4.slider("ES patience", 3, 30, 10)
    lr = 3e-3
    hidden = (h1,) if h2 == 0 else (h1, h2)

    with st.spinner("Training 5 networks…"):
        R = regularization_experiment(S, key, hidden, epochs, lr, frac, drop, l2, pat)

    # --- summary table
    rows = []
    for name, r in R.items():
        h = r["history"]
        rows.append({
            "Model": name,
            "Epochs run": r["epochs_run"],
            "Best epoch": r["best_epoch"],
            "Train Acc": r["train_acc_final"],
            "Val Acc (last)": h["val_acc"][-1],
            "Val loss (min)": min(h["val_loss"]),
            "Val loss (last)": h["val_loss"][-1],
            "Loss drift": h["val_loss"][-1] - min(h["val_loss"]),
            "Test Acc": r["test"]["Accuracy"], "Test F1": r["test"]["F1"], "Test ROC-AUC": r["test"]["ROC-AUC"],
        })
    T = pd.DataFrame(rows)
    st.dataframe(T.style.format({c: "{:.3f}" for c in T.columns if c not in ("Model", "Epochs run", "Best epoch")})
                 .background_gradient(subset=["Test ROC-AUC", "Test F1"], cmap="PuRd", low=0, high=0.45)
                 .background_gradient(subset=["Loss drift"], cmap="Reds", low=0, high=0.45),
                 use_container_width=True, hide_index=True)

    # --- verdict computed from the results
    base = T.iloc[0]
    best = T.iloc[1:].sort_values("Val loss (last)").iloc[0]
    drift = base["Val loss (last)"] - base["Val loss (min)"]
    if drift > 0.02:
        st.warning(f"**Baseline overfits**: validation loss bottomed at {base['Val loss (min)']:.3f} "
                   f"(epoch {int(base['Best epoch'])}) then rose to {base['Val loss (last)']:.3f} while training "
                   f"accuracy reached {base['Train Acc']:.3f}. Training kept improving; generalization did not.")
    else:
        st.info("The baseline shows little overfitting with these settings — this dataset is easy. "
                "Try **less training data**, a **bigger network**, or **more epochs** to expose the effect.")
    d_auc = best["Test ROC-AUC"] - base["Test ROC-AUC"]
    st.success(f"Lowest final validation loss: **{best['Model']}** ({best['Val loss (last)']:.3f} vs "
               f"{base['Val loss (last)']:.3f} baseline). Test ROC-AUC {best['Test ROC-AUC']:.3f} "
               f"({'+' if d_auc >= 0 else ''}{d_auc:.3f} vs baseline). On a dataset this separable, "
               f"accuracy barely moves — the benefit of regularization is mainly **better-calibrated, "
               f"less over-confident predictions** (validation loss), not a higher accuracy.")

    # --- curves
    st.markdown("### 📉 Learning curves")
    view = st.radio("View", ["Validation loss — all models", "Per-model train vs validation"], horizontal=True)
    if view.startswith("Validation"):
        fig = go.Figure()
        for i, (name, r) in enumerate(R.items()):
            ep = list(range(1, len(r["history"]["val_loss"]) + 1))
            fig.add_trace(go.Scatter(x=ep, y=r["history"]["val_loss"], name=name,
                                     line=dict(color=PALETTE[i], width=3)))
            if r["cfg"]["early_stop"] and r["best_epoch"]:
                fig.add_trace(go.Scatter(x=[r["best_epoch"]], y=[r["history"]["val_loss"][r["best_epoch"] - 1]],
                                         mode="markers", marker=dict(size=12, symbol="star", color=PALETTE[i],
                                                                     line=dict(color="white", width=1)),
                                         showlegend=False, hovertext=f"{name}: best epoch"))
        fig.update_xaxes(title_text="Epoch"); fig.update_yaxes(title_text="Validation BCE loss")
        st.plotly_chart(style_chart(fig, 430), use_container_width=True)
        st.caption("★ = epoch restored by Early Stopping.")
    else:
        names = list(R)
        for a in range(0, len(names), 2):
            cols = st.columns(2)
            for col, name in zip(cols, names[a:a + 2]):
                r = R[name]
                col.plotly_chart(history_figure(r["history"], r["best_epoch"] if r["cfg"]["early_stop"] else None,
                                                name, style_chart), use_container_width=True)

    # --- bar comparison
    st.markdown("### 📊 Overfitting drift vs test performance")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Overfitting drift: last − best val loss (lower is better)",
                                                        "Test ROC-AUC (higher is better)"))
    fig.add_trace(go.Bar(x=T["Model"], y=T["Loss drift"], marker_color=PALETTE[:5], showlegend=False), 1, 1)
    fig.add_trace(go.Bar(x=T["Model"], y=T["Test ROC-AUC"], marker_color=PALETTE[:5], showlegend=False), 1, 2)
    lo = max(0.0, T["Test ROC-AUC"].min() - 0.05)
    fig.update_yaxes(range=[lo, min(1.0, T["Test ROC-AUC"].max() + 0.02)], row=1, col=2)
    st.plotly_chart(style_chart(fig, 380), use_container_width=True)


# =============================================================================
# PAGE 3 — EXPLAINABILITY (SHAP + LIME)
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_explainers(_S, key, which):
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    S = _S
    if which == "ANN":
        ann = default_ann(S, key)
        f = lambda X: predict_proba(ann["model"], X)
    else:
        lr = classic_models(S, key)["Logistic Regression"][0]
        f = lambda X: lr.predict_proba(np.asarray(X))[:, 1]

    bg = shap.kmeans(S["Xtr"], 15)
    shap_exp = shap.KernelExplainer(f, bg)
    lime_exp = LimeTabularExplainer(S["Xtr"], feature_names=[NICE[c] for c in FEATURES],
                                    class_names=["Not High", "High"], mode="classification",
                                    discretize_continuous=False, random_state=42)
    return f, shap_exp, lime_exp


def _shap_values(shap_exp, X):
    sv = np.array(shap_exp.shap_values(X, nsamples="auto", silent=True))
    if sv.ndim == 3:
        sv = sv[..., -1]
    return sv


def _lime_vector(lime_exp, f, x, n=1500):
    exp = lime_exp.explain_instance(x, lambda Z: np.column_stack([1 - f(Z), f(Z)]),
                                    num_features=len(FEATURES), num_samples=n)
    w = np.zeros(len(FEATURES))
    for i, wt in exp.as_map()[1]:
        w[i] = wt
    return w


@st.cache_data(show_spinner=False)
def explanation_bundle(_S, key, which, n_eval):
    """SHAP + LIME attributions for the first n_eval test students, with timings."""
    S = _S
    f, shap_exp, lime_exp = get_explainers(S, key, which)
    X = S["Xte"][:n_eval]
    t = time.time(); SH = _shap_values(shap_exp, X); t_shap = (time.time() - t) / len(X)
    t = time.time()
    # LIME returns local slopes; slope x (standardised value) is the contribution, comparable to a SHAP value
    LI = np.array([_lime_vector(lime_exp, f, x) for x in X]) * X
    t_lime = (time.time() - t) / len(X)
    return {"shap": SH, "lime": LI, "t_shap": t_shap, "t_lime": t_lime,
            "base": float(shap_exp.expected_value), "p": f(X)}


def deletion_scores(f, X, attr, rng):
    """Mean |Δ prediction| as features are removed (set to training mean = 0 in scaled space)
    in order of attribution magnitude. Faster/larger drop = more faithful. Returns curve (n_feat+1,)."""
    nf = X.shape[1]
    curves = []
    for x, a in zip(X, attr):
        order = np.argsort(-np.abs(a)) if a is not None else rng.permutation(nf)
        p0 = f(x[None])[0]
        xs, row = x.copy(), [0.0]
        for j in order:
            xs[j] = 0.0
            row.append(abs(f(xs[None])[0] - p0))
        curves.append(row)
    return np.mean(curves, axis=0)


def render_explainability(df, style_chart):
    from scipy.stats import spearmanr

    S = get_splits(df)
    key = len(df)
    st.markdown('<div class="section-header">🔎 Explainability — SHAP vs LIME</div>', unsafe_allow_html=True)
    st.markdown(
        "A neural network is a black box. **SHAP** (Shapley values: a fair split of the prediction among "
        "features, additive and exact) and **LIME** (a local linear surrogate fitted on perturbed samples) "
        "explain *why* a student is flagged — and we test whether the two agree."
    )
    c1, c2 = st.columns([1, 1])
    which = c1.radio("Model to explain", ["ANN", "Logistic Regression"], horizontal=True)
    n_eval = c2.slider("Students used for global analysis", 20, min(120, len(S["yte"])), 60, 10)

    with st.spinner("Computing SHAP and LIME attributions…"):
        B = explanation_bundle(S, key, which, n_eval)
    f, shap_exp, lime_exp = get_explainers(S, key, which)
    names = [NICE[c] for c in FEATURES]
    SH, LI = B["shap"], B["lime"]

    tab1, tab2, tab3 = st.tabs(["🌍 Global importance", "👤 Explain one student", "⚖️ SHAP vs LIME"])

    # ---- Global ------------------------------------------------------------
    with tab1:
        imp = np.abs(SH).mean(0)
        order = np.argsort(imp)
        fig = go.Figure(go.Bar(x=imp[order], y=[names[i] for i in order], orientation="h",
                               marker_color="#C06EFF"))
        fig.update_layout(title="Mean |SHAP value| — average impact on P(highly addicted)")
        st.plotly_chart(style_chart(fig, 360), use_container_width=True)

        st.markdown("**Beeswarm: direction of each feature's effect** (colour = feature value, red high / blue low)")
        fig = go.Figure()
        rng = np.random.RandomState(0)
        for rank, j in enumerate(np.argsort(imp)):
            xv = S["Xte"][:n_eval, j]
            col = (xv - xv.min()) / (np.ptp(xv) + 1e-9)
            fig.add_trace(go.Scatter(
                x=SH[:, j], y=rank + rng.uniform(-0.28, 0.28, len(xv)), mode="markers",
                marker=dict(size=7, color=col, colorscale="RdBu_r", opacity=0.8,
                            showscale=(rank == len(names) - 1),
                            colorbar=dict(title="Feature<br>value", tickvals=[0, 1], ticktext=["low", "high"])),
                text=[f"{names[j]} = {v:.2f}" for v in S["Xte_raw"][:n_eval, j]],
                hovertemplate="%{text}<br>SHAP %{x:.3f}<extra></extra>", showlegend=False))
        fig.update_yaxes(tickvals=list(range(len(names))), ticktext=[names[i] for i in np.argsort(imp)])
        fig.add_vline(x=0, line=dict(color="#9CA3AF", dash="dash"))
        fig.update_xaxes(title_text="SHAP value (impact on probability)")
        st.plotly_chart(style_chart(fig, 430), use_container_width=True)

        top = names[int(np.argmax(imp))]
        st.info(f"💡 **{top}** is the strongest driver of the {which}'s predictions. "
                "Dots to the right push a student towards *highly addicted*.")

    # ---- Local -------------------------------------------------------------
    with tab2:
        idx = st.slider("Student (test-set index)", 0, n_eval - 1, 0)
        x = S["Xte"][idx]; raw = S["Xte_raw"][idx]
        p = float(B["p"][idx]); actual = "High" if S["yte"][idx] == 1 else "Not High"
        c1, c2, c3 = st.columns(3)
        c1.metric("P(highly addicted)", f"{p*100:.1f}%")
        c2.metric("Predicted", "High" if p >= .5 else "Not High")
        c3.metric("Actual", actual)
        st.dataframe(pd.DataFrame([raw], columns=names).style.format("{:.1f}"), hide_index=True,
                     use_container_width=True)

        lime_w = LI[idx]
        sh = SH[idx]
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("SHAP", "LIME (slope × value)"))
        o = np.argsort(np.abs(sh))
        for col, (vals, nm) in enumerate([(sh, "SHAP"), (lime_w, "LIME")], start=1):
            fig.add_trace(go.Bar(x=vals[o], y=[names[i] for i in o], orientation="h",
                                 marker_color=["#EF4444" if v > 0 else "#3B82F6" for v in vals[o]],
                                 showlegend=False), 1, col)
            fig.add_vline(x=0, line=dict(color="#9CA3AF"), row=1, col=col)
        st.plotly_chart(style_chart(fig, 380), use_container_width=True)
        st.caption("🔴 pushes towards *highly addicted* • 🔵 pushes away. "
                   f"SHAP additivity: base {B['base']:.3f} + Σ SHAP {sh.sum():+.3f} = {B['base']+sh.sum():.3f} "
                   f"(model output {p:.3f}).")

        # what-if
        st.markdown("#### 🔧 What-if: change one habit")
        feat = st.selectbox("Feature to change", names[:-1], index=1)
        j = names.index(feat)
        lo, hi = float(S["Xte_raw"][:, j].min()), float(S["Xte_raw"][:, j].max())
        new = st.slider(f"{feat}", lo, hi, float(raw[j]))
        raw2 = raw.copy(); raw2[j] = new
        p2 = float(f(S["scaler"].transform(raw2[None]))[0])
        st.metric("New P(highly addicted)", f"{p2*100:.1f}%", f"{(p2-p)*100:+.1f} pts")

    # ---- Compare ------------------------------------------------------------
    with tab3:
        rng = np.random.RandomState(0)
        X = S["Xte"][:n_eval]
        d_shap = deletion_scores(f, X, SH, rng)
        d_lime = deletion_scores(f, X, LI, rng)
        d_rand = np.mean([deletion_scores(f, X, [None] * len(X), np.random.RandomState(s)) for s in range(3)], axis=0)
        k = list(range(len(names) + 1))

        fig = go.Figure()
        for nm, d, c in [("SHAP", d_shap, "#C06EFF"), ("LIME", d_lime, "#FF5FA2"), ("Random order", d_rand, "#9CA3AF")]:
            fig.add_trace(go.Scatter(x=k, y=d, name=nm, mode="lines+markers", line=dict(color=c, width=3)))
        fig.update_xaxes(title_text="Number of top features removed", dtick=1)
        fig.update_yaxes(title_text="Mean |Δ prediction|")
        fig.update_layout(title="Deletion test — a faithful explainer finds the features that matter first")
        st.plotly_chart(style_chart(fig, 400), use_container_width=True)

        rho = np.array([spearmanr(np.abs(SH[i]), np.abs(LI[i]))[0] for i in range(n_eval)])
        rho = rho[~np.isnan(rho)]
        top1 = np.mean(np.argmax(np.abs(SH), 1) == np.argmax(np.abs(LI), 1))
        sign = np.mean(np.sign(SH) == np.sign(LI))
        add_err = np.abs(B["base"] + SH.sum(1) - B["p"]).max()

        T = pd.DataFrame([
            {"Method": "SHAP", "Deletion score (area)": float(_trapz(d_shap)),
             "Time / student (ms)": B["t_shap"] * 1000, "Additive to prediction": f"Yes (max err {add_err:.1e})"},
            {"Method": "LIME", "Deletion score (area)": float(_trapz(d_lime)),
             "Time / student (ms)": B["t_lime"] * 1000, "Additive to prediction": "No (local surrogate)"},
            {"Method": "Random", "Deletion score (area)": float(_trapz(d_rand)),
             "Time / student (ms)": 0.0, "Additive to prediction": "—"},
        ])
        st.dataframe(T.style.format({"Deletion score (area)": "{:.3f}", "Time / student (ms)": "{:.1f}"}),
                     hide_index=True, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Rank correlation (Spearman)", f"{rho.mean():.2f}", help="Agreement of |SHAP| and |LIME| feature rankings")
        c2.metric("Same #1 feature", f"{top1*100:.0f}%")
        c3.metric("Same direction (sign)", f"{sign*100:.0f}%")

        st.markdown("**SHAP vs LIME on every feature** (each dot = one student; perfect agreement = diagonal)")
        fig = go.Figure()
        for j, nm in enumerate(names):
            fig.add_trace(go.Scatter(x=SH[:, j], y=LI[:, j], mode="markers", name=nm,
                                     marker=dict(size=7, color=PALETTE[j % len(PALETTE)], opacity=.7)))
        lim = float(max(np.abs(SH).max(), np.abs(LI).max()))
        fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", showlegend=False,
                                 line=dict(color="#9CA3AF", dash="dash")))
        fig.update_xaxes(title_text="SHAP value"); fig.update_yaxes(title_text="LIME weight")
        st.plotly_chart(style_chart(fig, 420), use_container_width=True)
        st.info("**Takeaway:** SHAP is additive and consistent; LIME is quick and intuitive but its scale differs "
                "and it is stochastic. Agreement is high for the dominant features and weaker for minor ones, "
                "so use more than one method before trusting an explanation.")
