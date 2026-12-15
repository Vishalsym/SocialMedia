"""
rl_advisor.py — Q-Learning "Intervention Advisor" page for the Student Social Media
Addiction dashboard.

Reinforcement-learning view of the problem
    Agent        : a counsellor choosing one habit change at a time
    Environment  : a student whose risk of high addiction is scored by the trained model
    State        : discretised (usage, sleep, mental health, conflicts)  -> 108 states
    Actions      : Stop | cut screen time 1h | +1h sleep | +1 mental-health support | -1 conflict
    Reward       : 10 x (drop in P(high addiction)) - effort cost of the action
    Learning     : tabular Q-learning, Bellman update, epsilon-greedy exploration

IMPORTANT: the environment is a *statistical simulator* (a model fitted on survey data).
It shows what the model associates with lower risk, not proven causal effects.
"""

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ml_lab
from ml_lab import FEATURES, NICE, PALETTE

# feature indices inside the FEATURES vector
I_AGE, I_USE, I_SLEEP, I_MH, I_CONF, I_ACAD = range(6)

ACTIONS = ["Stop (no more changes)", "Cut screen time by 1 h", "Sleep 1 h more",
           "Mental-health support (+1)", "Reduce social-media conflicts (−1)"]
SHORT = ["Stop", "Cut usage", "More sleep", "Support", "Fewer conflicts"]
COST = np.array([0.0, 0.4, 0.2, 0.3, 0.2])        # effort cost, in "risk points"
REWARD_SCALE = 10.0
MAX_STEPS = 5
N_STATES, N_ACTIONS = 4 * 3 * 3 * 3, len(ACTIONS)


# =============================================================================
# ENVIRONMENT
# =============================================================================
def state_id(x) -> int:
    u = int(np.digitize(x[I_USE], [3, 4.5, 6]))
    s = int(np.digitize(x[I_SLEEP], [6, 7.5]))
    m = int(np.digitize(x[I_MH], [5, 7]))
    c = int(np.digitize(x[I_CONF], [1.5, 3.5]))
    return ((u * 3 + s) * 3 + m) * 3 + c


def state_label(sid: int) -> str:
    c = sid % 3; m = (sid // 3) % 3; s = (sid // 9) % 3; u = sid // 27
    return (f"Usage {['≤3h', '3–4.5h', '4.5–6h', '>6h'][u]} · Sleep {['<6h', '6–7.5h', '≥7.5h'][s]} · "
            f"MH {['≤5', '6–7', '≥8'][m]} · Conflicts {['0–1', '2–3', '4+'][c]}")


def apply_action(x, a):
    """Return (new_x, changed?)  — physical bounds keep habits realistic."""
    y = x.copy()
    if a == 1:   y[I_USE] = max(1.0, y[I_USE] - 1.0)
    elif a == 2: y[I_SLEEP] = min(9.0, y[I_SLEEP] + 1.0)
    elif a == 3: y[I_MH] = min(10.0, y[I_MH] + 1.0)
    elif a == 4: y[I_CONF] = max(0.0, y[I_CONF] - 1.0)
    return y, bool((y != x).any())


class StudentEnv:
    """Risk simulator with memoisation (habit values live on a coarse grid)."""

    def __init__(self, S, which):
        self.S = S
        n = len(S["ytr"]) + len(S["yva"]) + len(S["yte"])   # == len(df), shares ml_lab's cache
        if which == "ANN":
            ann = ml_lab.default_ann(S, n)
            self.f = lambda X: ml_lab.predict_proba(ann["model"], X)
        else:
            lr = ml_lab.classic_models(S, n)["Logistic Regression"][0]
            self.f = lambda X: lr.predict_proba(np.asarray(X))[:, 1]
        self._memo = {}

    def risk(self, x) -> float:
        k = tuple(np.round(x, 2))
        if k not in self._memo:
            self._memo[k] = float(self.f(self.S["scaler"].transform(np.asarray(x)[None]))[0])
        return self._memo[k]

    def step(self, x, a):
        """Returns (new_x, reward, done)."""
        if a == 0:
            return x, 0.0, True
        y, changed = apply_action(x, a)
        if not changed:
            return x, -0.5, False                      # wasted move
        return y, REWARD_SCALE * (self.risk(x) - self.risk(y)) - COST[a], False


# =============================================================================
# POLICIES / ROLLOUT
# =============================================================================
def rollout(env, x0, policy, max_steps=MAX_STEPS):
    """Run a policy; returns list of dict(step, action, x, risk, reward)."""
    x = np.array(x0, float)
    log = [dict(step=0, action="Start", x=x.copy(), risk=env.risk(x), reward=0.0)]
    for t in range(1, max_steps + 1):
        a = policy(x)
        x2, r, done = env.step(x, a)
        if done:
            break
        x = x2
        log.append(dict(step=t, action=SHORT[a], x=x.copy(), risk=env.risk(x), reward=r))
    return log


def total_return(log):
    return sum(l["reward"] for l in log)


def q_policy(Q):
    return lambda x: int(np.argmax(Q[state_id(x)]))


def best_possible(env, x0, max_steps=MAX_STEPS):
    """Exhaustive search over every action sequence (upper bound for the Q-agent)."""
    best = [0.0, []]

    def dfs(x, ret, path, depth):
        if ret > best[0]:
            best[0], best[1] = ret, path[:]
        if depth == max_steps:
            return
        for a in (1, 2, 3, 4):
            y, r, _ = env.step(x, a)
            if r == -0.5:
                continue
            dfs(y, ret + r, path + [a], depth + 1)

    dfs(np.array(x0, float), 0.0, [], 0)
    return best


# =============================================================================
# TRAINING
# =============================================================================
@st.cache_data(show_spinner=False)
def train_agent(_S, key, which, episodes, alpha, gamma, eps_start, eps_end, focus, seed):
    env = StudentEnv(_S, which)
    rng = np.random.RandomState(seed)
    pool = _S["scaler"].inverse_transform(_S["Xtr"])
    risks = np.array([env.risk(x) for x in pool])
    if focus:
        pool = pool[risks >= 0.5]
    Q = np.zeros((N_STATES, N_ACTIONS))
    visits = np.zeros(N_STATES)
    ep_ret, ep_red, eps_log = [], [], []
    t0 = time.time()
    decay = (eps_end / eps_start) ** (1.0 / max(1, episodes))
    eps = eps_start
    for ep in range(episodes):
        x = pool[rng.randint(len(pool))].copy()
        p0, ret = env.risk(x), 0.0
        for _ in range(MAX_STEPS):
            s = state_id(x); visits[s] += 1
            a = rng.randint(N_ACTIONS) if rng.rand() < eps else int(np.argmax(Q[s]))
            x2, r, done = env.step(x, a)
            target = r if done else r + gamma * Q[state_id(x2)].max()   # Bellman target
            Q[s, a] += alpha * (target - Q[s, a])
            ret += r
            if done:
                break
            x = x2
        ep_ret.append(ret); ep_red.append(p0 - env.risk(x)); eps_log.append(eps)
        eps *= decay
    return {"Q": Q, "visits": visits, "returns": np.array(ep_ret), "reduction": np.array(ep_red),
            "eps": np.array(eps_log), "time": time.time() - t0, "pool": len(pool)}


@st.cache_data(show_spinner=False)
def evaluate_policies(_S, key, which, Q_bytes, n_students, seed):
    Q = np.frombuffer(Q_bytes).reshape(N_STATES, N_ACTIONS)
    env = StudentEnv(_S, which)
    X = _S["Xte_raw"]
    risky = [x for x in X if env.risk(x) >= 0.5][:n_students]
    rng = np.random.RandomState(seed)
    pols = {
        "Do nothing": lambda x: 0,
        "Random actions": lambda x: rng.randint(1, N_ACTIONS),
        "Always cut screen time": lambda x: 1,
        "Q-learning agent": q_policy(Q),
    }
    rows = {k: [] for k in list(pols) + ["Best possible (brute force)"]}
    for x in risky:
        for name, pol in pols.items():
            log = rollout(env, x, pol)
            rows[name].append((total_return(log), log[0]["risk"] - log[-1]["risk"], len(log) - 1))
        ret, path = best_possible(env, x)
        y = np.array(x, float)
        for a in path:
            y, _ = apply_action(y, a)
        rows["Best possible (brute force)"].append((ret, env.risk(x) - env.risk(y), len(path)))
    out = []
    for name, v in rows.items():
        v = np.array(v)
        out.append({"Policy": name, "Avg return": v[:, 0].mean(), "Avg risk reduction": v[:, 1].mean(),
                    "Avg steps": v[:, 2].mean()})
    return pd.DataFrame(out), len(risky)


# =============================================================================
# PAGE
# =============================================================================
def render_rl_advisor(df, style_chart):
    S = ml_lab.get_splits(df)
    key = len(df)

    st.markdown('<div class="section-header">🧑‍⚕️ Q-Learning Intervention Advisor</div>', unsafe_allow_html=True)
    st.markdown(
        "A **reinforcement-learning agent** learns, by trial and error, which sequence of habit changes "
        "lowers a student's addiction risk the most for the least effort."
    )
    st.warning("⚠️ The environment is a **statistical simulator** (the trained model fitted on survey data). "
               "Results show what the model associates with lower risk — they are **not proven causal advice**.")

    # ---------------- hyper-parameters ----------------
    with st.expander("⚙️ Agent & training settings", expanded=False):
        c1, c2, c3 = st.columns(3)
        which = c1.radio("Simulator model", ["ANN", "Logistic Regression"], horizontal=True)
        episodes = c2.slider("Episodes", 500, 8000, 3000, 500)
        focus = c3.checkbox("Train on at-risk students only", True)
        c1, c2, c3, c4 = st.columns(4)
        alpha = c1.slider("Learning rate α", 0.01, 1.0, 0.2, 0.01)
        gamma = c2.slider("Discount γ", 0.0, 1.0, 0.9, 0.05)
        eps0 = c3.slider("ε start", 0.1, 1.0, 1.0, 0.05)
        eps1 = c4.slider("ε end", 0.0, 0.3, 0.05, 0.01)
        seed = st.number_input("Random seed", 0, 9999, 42)

    with st.spinner("Training the Q-learning agent…"):
        A = train_agent(S, key, which, episodes, alpha, gamma, eps0, max(eps1, 1e-3), focus, int(seed))
    Q = A["Q"]
    env = StudentEnv(S, which)

    t1, t2, t3, t4 = st.tabs(["📘 How it works", "📈 Learning", "🧑‍⚕️ Advise a student", "🏁 Policy comparison"])

    # ---------------- tab 1 ----------------
    with t1:
        st.markdown("### The problem as a Markov Decision Process")
        st.dataframe(pd.DataFrame({
            "RL concept": ["Agent", "Environment", "State", "Actions", "Reward", "Episode"],
            "In this project": [
                "Counsellor who picks one habit change per step",
                f"A student, scored by the {which} (P(highly addicted))",
                "Usage (4 bins) × sleep (3) × mental health (3) × conflicts (3) = 108 states",
                " | ".join(SHORT),
                "10 × (risk before − risk after) − effort cost; a wasted move costs −0.5",
                f"Up to {MAX_STEPS} changes, or earlier if the agent chooses Stop"]}),
            hide_index=True, use_container_width=True)
        st.markdown("### Bellman / Q-learning update")
        st.latex(r"Q(s,a)\leftarrow Q(s,a)+\alpha\Big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\Big]")
        st.markdown(
            f"- **α = {alpha}** learning rate  •  **γ = {gamma}** discount  •  "
            f"**ε** decays {eps0} → {max(eps1, 0.001):.2f} (exploration → exploitation)\n"
            f"- Action effort costs: " + ", ".join(f"{s} {c}" for s, c in zip(SHORT[1:], COST[1:])))

    # ---------------- tab 2 ----------------
    with t2:
        c1, c2, c3, c4 = st.columns(4)
        w = max(1, episodes // 20)
        first, last = A["returns"][:w].mean(), A["returns"][-w:].mean()
        c1.metric("Avg return — first 5%", f"{first:.2f}")
        c2.metric("Avg return — last 5%", f"{last:.2f}", f"{last-first:+.2f}")
        c3.metric("States visited", f"{int((A['visits'] > 0).sum())} / {N_STATES}")
        c4.metric("Training time", f"{A['time']:.1f}s")

        win = max(10, episodes // 40)
        sm = lambda v: pd.Series(v).rolling(win, min_periods=1).mean().values
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(y=sm(A["returns"]), name=f"Return ({win}-ep. average)",
                                 line=dict(color="#C06EFF", width=3)))
        fig.add_trace(go.Scatter(y=A["eps"], name="ε (exploration)", line=dict(color="#F59E0B", dash="dot")),
                      secondary_y=True)
        fig.update_xaxes(title_text="Episode"); fig.update_yaxes(title_text="Return", secondary_y=False)
        fig.update_yaxes(title_text="ε", range=[0, 1.05], secondary_y=True)
        st.plotly_chart(style_chart(fig, 400), use_container_width=True)

        fig = go.Figure(go.Scatter(y=sm(A["reduction"]) * 100, line=dict(color="#10B981", width=3)))
        fig.update_xaxes(title_text="Episode"); fig.update_yaxes(title_text="Risk reduction (percentage points)")
        fig.update_layout(title="Average risk reduction per episode — the agent gets better as ε falls")
        st.plotly_chart(style_chart(fig, 330), use_container_width=True)

        st.markdown("### 🗺️ Learned Q-table (most-visited states)")
        top = np.argsort(-A["visits"])[:15]
        top = [s for s in top if A["visits"][s] > 0]
        z = Q[top]
        fig = go.Figure(go.Heatmap(z=z, x=SHORT, y=[f"S{s}: {state_label(s)}" for s in top],
                                   colorscale="RdBu", zmid=0, text=np.round(z, 2), texttemplate="%{text}",
                                   colorbar=dict(title="Q")))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_chart(fig, 480).update_layout(margin=dict(l=380, t=30)), use_container_width=True)
        best = pd.DataFrame({"State": [state_label(s) for s in top],
                             "Visits": [int(A["visits"][s]) for s in top],
                             "Best action": [SHORT[int(np.argmax(Q[s]))] for s in top],
                             "Q-value": [float(Q[s].max()) for s in top]})
        st.dataframe(best.style.format({"Q-value": "{:.2f}"}), hide_index=True, use_container_width=True)
        st.caption("Positive Q (blue) = this action is expected to pay off from that state; "
                   "the 'Stop' column stays 0 by definition.")

    # ---------------- tab 3 ----------------
    with t3:
        mode = st.radio("Student", ["Pick from the test set", "Enter manually"], horizontal=True)
        raw_X = S["Xte_raw"]
        if mode == "Pick from the test set":
            order = np.argsort([-env.risk(x) for x in raw_X])
            n_risky = int(sum(env.risk(x) >= 0.5 for x in raw_X))
            k = st.slider("Student (sorted by risk, highest first)", 0, len(raw_X) - 1, n_risky * 2 // 3,
                          help="The very top students are ~100% risk: the model is saturated there, so small "
                               "habit changes barely move the probability and the agent has little to learn from.")
            x0 = raw_X[order[k]].copy()
        else:
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Age", 15, 35, 20); acad = c1.selectbox("Academic level", list(ml_lab.ACADEMIC_MAP))
            use = c2.number_input("Daily usage (h)", 1.0, 12.0, 6.5, 0.5)
            slp = c2.number_input("Sleep (h)", 3.0, 10.0, 5.5, 0.5)
            mh = c3.number_input("Mental health (1–10)", 1, 10, 4)
            conf = c3.number_input("Conflicts", 0, 8, 4)
            x0 = np.array([age, use, slp, mh, conf, ml_lab.ACADEMIC_MAP[acad]], float)

        log = rollout(env, x0, q_policy(Q))
        p0, p1 = log[0]["risk"], log[-1]["risk"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Current risk", f"{p0*100:.1f}%")
        c2.metric("Risk after plan", f"{p1*100:.1f}%", f"{(p1-p0)*100:+.1f} pts", delta_color="inverse")
        c3.metric("Steps recommended", len(log) - 1)

        if len(log) == 1:
            st.success("The agent recommends **no changes** — either risk is already low or it found nothing worth the effort.")
        else:
            rows = [{"Step": l["step"], "Recommendation": l["action"] if l["step"] else "—",
                     "Usage (h)": l["x"][I_USE], "Sleep (h)": l["x"][I_SLEEP], "Mental health": l["x"][I_MH],
                     "Conflicts": l["x"][I_CONF], "Risk": f"{l['risk']*100:.1f}%"} for l in log]
            st.dataframe(pd.DataFrame(rows).style.format({"Usage (h)": "{:.1f}", "Sleep (h)": "{:.1f}",
                                                          "Mental health": "{:.0f}", "Conflicts": "{:.0f}"}),
                         hide_index=True, use_container_width=True)
            fig = go.Figure(go.Scatter(x=[l["step"] for l in log], y=[l["risk"] * 100 for l in log],
                                       mode="lines+markers+text", text=[l["action"] for l in log],
                                       textposition="top right", line=dict(color="#C06EFF", width=3),
                                       marker=dict(size=10)))
            fig.add_hline(y=50, line=dict(color="#EF4444", dash="dash"), annotation_text="High-risk threshold")
            fig.update_xaxes(title_text="Step", dtick=1); fig.update_yaxes(title_text="P(highly addicted) %", range=[0, 118])
            st.plotly_chart(style_chart(fig, 360), use_container_width=True)

        ret, path = best_possible(env, x0)
        if path:
            st.caption("Brute-force best plan (checks every sequence): "
                       + " → ".join(SHORT[a] for a in path) + f"  •  agent return {total_return(log):.2f} "
                       f"vs best possible {ret:.2f}")

    # ---------------- tab 4 ----------------
    with t4:
        n_st = st.slider("Test students to evaluate (at-risk only)", 10, 80, 40, 10)
        with st.spinner("Evaluating policies…"):
            T, n = evaluate_policies(S, key, which, Q.tobytes(), n_st, 0)
        st.markdown(f"Each policy is run on **{n} unseen at-risk students** (risk ≥ 50%) from the test split.")
        st.dataframe(T.style.format({"Avg return": "{:.2f}", "Avg risk reduction": "{:.1%}", "Avg steps": "{:.1f}"})
                     .background_gradient(subset=["Avg return"], cmap="PuRd", low=0, high=0.45),
                     hide_index=True, use_container_width=True)
        fig = go.Figure(go.Bar(x=T["Policy"], y=T["Avg return"], marker_color=PALETTE[:len(T)]))
        fig.update_yaxes(title_text="Average return (higher is better)")
        st.plotly_chart(style_chart(fig, 360), use_container_width=True)
        q = T[T["Policy"] == "Q-learning agent"].iloc[0]
        b = T[T["Policy"].str.startswith("Best")].iloc[0]
        r = T[T["Policy"] == "Random actions"].iloc[0]
        ratio = q["Avg return"] / b["Avg return"] if b["Avg return"] > 0 else 0
        st.success(f"The Q-learning agent earns **{ratio*100:.0f}%** of the best-possible return and "
                   f"beats random actions by **{q['Avg return']-r['Avg return']:+.2f}** points, "
                   f"using {q['Avg steps']:.1f} steps on average.")
