# -*- coding: utf-8 -*-
"""
마이코스(MyCos) — 나만을 위한 화장품 찾기
AI Business Challenge 2027 | 부산대학교 경영학과 202361105 김예담

구성
  1) 파데: 지금 쓰는 파데의 호수 색(Lab 색공간)과 '아쉬운 점'으로 가장 잘 맞는 실제 제품·호수 추천
  2) 기초: 한국 소비자 리뷰(AI Hub)로 피부타입별 불만족이 낮은 제품 추천 (공개 데이터 특성상 익명 코드)
  3) 분석: 데이터 탐색 결과와 불만족 예측 모델 성능
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ─────────────────────────────────────────────
# 기본 설정
# ─────────────────────────────────────────────
st.set_page_config(page_title="마이코스 · 나만을 위한 화장품 찾기", page_icon="🪞", layout="centered")

DATA = Path(__file__).parent / "data"
PASSWORD = "kmis"           # 과제 공지: Streamlit 비밀번호는 kmis
ACCENT = "#C9566B"          # 뷰티 톤 포인트 컬러(로즈) — 리디 디자인의 '포인트 컬러 한 점' 방식
ACCENT_SOFT = "#F8E9EC"

# 리디(RIDI) 디자인 시스템 참고: 흰 바탕, Pretendard, 4px 모서리, 포인트 컬러 한 점
st.markdown(
    f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif !important;
  word-break: keep-all;
}}
.stApp {{ background: #FFFFFF; }}
h1, h2, h3 {{ letter-spacing: -0.02em; color: #141414; }}
.block-container {{ padding-top: 2.2rem; max-width: 760px; }}
.stButton > button {{
  border-radius: 4px; border: 1px solid #E5E5E5; background: #FFFFFF; color: #141414;
  font-weight: 600; padding: 0.55rem 1.1rem;
}}
.stButton > button[kind="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF; }}
.stButton > button:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
.stButton > button[kind="primary"]:hover {{ color: #FFFFFF; filter: brightness(0.95); }}
.card {{
  border: 1px solid #ECECEC; border-radius: 4px; padding: 18px 20px; margin: 10px 0;
  background: #FFFFFF; text-align: center;
}}
.card .label {{ font-size: 0.8rem; color: #8A8A8A; font-weight: 600; }}
.card .big {{ font-size: 1.15rem; font-weight: 700; color: #141414; margin-top: 4px; }}
.card .sub {{ font-size: 0.86rem; color: #555; margin-top: 4px; }}
.hero {{
  border-radius: 4px; padding: 26px 22px; background: {ACCENT_SOFT}; text-align: center; margin: 8px 0 14px;
}}
.hero .t {{ font-size: 0.9rem; color: {ACCENT}; font-weight: 700; }}
.hero .m {{ font-size: 1.35rem; font-weight: 800; color: #141414; margin-top: 6px; line-height: 1.45; }}
.hero .p {{ font-size: 1.15rem; font-weight: 800; color: #141414; margin-top: 8px; line-height: 1.4; word-break: keep-all; }}
.swatch {{ display:inline-block; width:44px; height:44px; border-radius:4px; border:1px solid #E5E5E5; vertical-align:middle; }}
.pill {{ display:inline-block; padding:3px 10px; border-radius:4px; background:#F4F4F4; font-size:0.8rem; margin:2px; color:#333; }}
.note {{ font-size: 0.78rem; color: #8A8A8A; line-height: 1.5; }}
.gauge-wrap {{ margin: 4px 0 18px; }}
.gauge-top {{ display:flex; justify-content:space-between; font-size:0.82rem; color:#555; font-weight:600; }}
.gauge-bar {{ height: 8px; background:#F1F1F1; border-radius:4px; overflow:hidden; margin-top:6px; }}
.gauge-fill {{ height: 100%; background: {ACCENT}; border-radius:4px; transition: width .4s; }}
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# 데이터 불러오기 (전처리·집계는 분석 노트북에서 미리 수행)
# ─────────────────────────────────────────────
@st.cache_data
def load():
    shades = pd.read_csv(DATA / "shades.csv")
    kr_prod = pd.read_csv(DATA / "kr_products.csv")
    kr_asp = pd.read_csv(DATA / "kr_product_aspects.csv")
    by_type = pd.read_csv(DATA / "kr_aspect_by_type.csv")
    by_skin = pd.read_csv(DATA / "kr_aspect_by_skin.csv")
    perf = pd.read_csv(DATA / "model_perf.csv")
    coef = pd.read_csv(DATA / "model_coef.csv", index_col=0)["coef"]          # 분석용(불균형 보정 학습)
    risk_coef = pd.read_csv(DATA / "risk_coef.csv", index_col=0)["coef"]     # 확률 표시용(보정 없음)
    meta = json.load(open(DATA / "model_meta.json"))
    summ = json.load(open(DATA / "kr_summary.json"))
    return shades, kr_prod, kr_asp, by_type, by_skin, perf, coef, risk_coef, meta, summ


shades, kr_prod, kr_asp, by_type, by_skin, perf, coef, risk_coef, meta, summ = load()

# 사용자 선택지 ↔ 데이터 속성 연결표
SKIN_TYPES = ["건성", "지성", "복합성", "민감성"]
SKIN_TO_SEPHORA = {"건성": "Dry", "지성": "Oily", "복합성": "Combo", "민감성": None}

CONCERNS = {
    # 사용자 표현: (AI Hub 속성, Lab 색 보정(dL, da, db))
    "색이 떠요 (밝아요)": ("색상", (-3.0, 0.0, 0.0)),
    "어두워져요 (다크닝)": ("색상", (3.0, 0.0, 0.0)),
    "노랗게 떠요": ("색상", (0.0, 0.0, -3.0)),
    "붉게·핑크로 떠요": ("색상", (0.0, -2.5, 1.0)),
    "회색빛·칙칙해요": ("윤기/피부(톤)", (1.0, 0.0, 2.0)),
    "건조하고 들떠요": ("보습력/수분감/쿨링감", (0, 0, 0)),
    "금방 무너져요": ("지속력/유지력", (0, 0, 0)),
    "커버가 부족해요": ("커버력", (0, 0, 0)),
    "두껍고 답답해요": ("발림성", (0, 0, 0)),
    "마스크·옷에 묻어나요": ("밀착력/접착력", (0, 0, 0)),
    "자극·트러블이 나요": ("자극성", (0, 0, 0)),
}

BASE_TYPES = ["쿠션", "파운데이션", "팩트·파우더", "컨실러"]


# ─────────────────────────────────────────────
# 계산 함수
# ─────────────────────────────────────────────
def hex_to_lab(h):
    h = h.lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = m @ rgb / np.array([0.95047, 1, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def recommend_foundation(cur_lab, cur_key, skin, concerns, finish_pref, cover_pref, asia_first, want="파운데이션"):
    """색 거리(ΔE) + 아쉬운 점 개선 태그 + 평점으로 제품별 최적 호수를 고른다."""
    target = np.array(cur_lab, dtype=float)
    for c in concerns:
        target += np.array(CONCERNS[c][1])

    df = shades.copy()
    is_cushion = df["product"].str.contains("Cushion", case=False, na=False)
    is_powder = df["제형"].fillna("").str.contains("Powder") | df["product"].str.contains("Powder", case=False, na=False)
    df["formula_ok"] = is_cushion if want == "쿠션" else (~is_cushion & ~is_powder)
    if cur_key:
        df = df[(df["brand"] + "|" + df["product"]) != cur_key]
    df["dE"] = np.sqrt((df["L"] - target[0]) ** 2 + (df["a"] - target[1]) ** 2 + (df["b"] - target[2]) ** 2)
    df["color"] = (1 - df["dE"] / 15).clip(lower=0)

    has_tag = df["rating"].notna()
    tag = pd.Series(0.5, index=df.index)
    reasons = pd.Series([[] for _ in range(len(df))], index=df.index)

    def bump(mask, val, why):
        nonlocal tag
        m = mask & has_tag
        tag[m] = tag[m] + val
        for i in df.index[m & (val > 0)]:
            reasons[i] = reasons[i] + [why]

    fin = df["피니시"].fillna("")
    cov = df["커버력"].fillna("")
    best = df["추천피부"].fillna("")
    if "건조하고 들떠요" in concerns:
        bump((df["보습"] == True) | fin.isin(["Radiant", "Natural", "Dewy"]), 0.2, "촉촉한 피니시·보습")
        bump(fin.eq("Matte"), -0.15, "")
    if "금방 무너져요" in concerns:
        bump(df["롱웨어"] == True, 0.25, "롱웨어(지속력)")
    if "커버가 부족해요" in concerns:
        bump(cov.isin(["Full", "Medium"]), 0.2, "풀·미디엄 커버")
    if "두껍고 답답해요" in concerns:
        bump(cov.eq("Light"), 0.2, "가벼운 커버")
        bump(cov.eq("Full"), -0.1, "")
    if "마스크·옷에 묻어나요" in concerns:
        bump((df["롱웨어"] == True) | fin.eq("Matte"), 0.15, "밀착·롱웨어")
    sk = SKIN_TO_SEPHORA.get(skin)
    if sk:
        bump(best.str.contains(sk), 0.15, f"{skin} 피부 추천 제품")
        if sk == "Oily":
            bump(df["오일프리"] == True, 0.1, "오일프리")
    if finish_pref != "상관없어요":
        want = {"보송한 매트": ["Matte"], "자연스러운": ["Natural", "Satin"], "촉촉한 광": ["Radiant", "Dewy"]}[finish_pref]
        bump(fin.isin(want), 0.15, f"원하는 피니시({finish_pref})")
    if cover_pref != "상관없어요":
        want = {"가볍게": ["Light"], "적당히": ["Medium"], "확실하게": ["Full"]}[cover_pref]
        bump(cov.isin(want), 0.15, f"원하는 커버({cover_pref})")

    rating = df["rating"].fillna(df["rating"].mean())
    df["tag"] = tag.clip(0, 1.2)
    df["reasons"] = reasons
    df["score"] = 0.55 * df["color"] + 0.30 * df["tag"] + 0.15 * (rating - 3) / 2
    if asia_first:
        df["score"] += np.where(df["asian_brand"], 0.06, 0) + np.where(df["asian_range"], 0.03, -0.1)
    df.loc[~has_tag, "score"] -= 0.05  # 태그 정보가 없는 제품은 근거가 약하므로 소폭 감점

    df.loc[~df["formula_ok"], "score"] -= 1.0  # 원하는 제품 유형(쿠션/파운데이션)이 아니면 뒤로 보냄
    best_per_product = df.sort_values("score", ascending=False).drop_duplicates(["brand", "product"])
    return best_per_product.head(3), target


def dissatisfaction_risk(skin, aspects):
    """로지스틱 회귀로 '이 고민을 가진 메이크업 리뷰'의 불만족(평점 3점 이하) 확률을 계산 (한국 리뷰 기반)."""
    def prob(z):
        return 1 / (1 + np.exp(-z))
    z0 = meta["risk_intercept"] + risk_coef.get("cat_메이크업/뷰티소품", 0)
    z = z0 + (risk_coef.get(f"skin_{skin}", 0) if skin else 0)
    for a in set(aspects):
        z += risk_coef.get(f"neg_{a}", 0)
    return prob(z), prob(z0)


def recommend_skincare(skin, prefer_types):
    df = kr_prod[kr_prod["cat"] == "기초"].copy()
    if prefer_types:
        df = df[df["ptype"].isin(prefer_types)]
    # 리뷰 수가 적은 제품의 불만족률이 0%로 튀지 않도록 전체 평균 쪽으로 당겨줌(베이지안 평활, k=30)
    prior, k = df["dissat"].mean(), 30
    n_col, d_col = f"n_{skin}", f"dissat_{skin}"
    ns = df[n_col].fillna(0) if n_col in df else pd.Series(0, index=df.index)
    ds = df[d_col].fillna(0) if d_col in df else pd.Series(0, index=df.index)
    use_skin = ns >= 10
    raw_n = np.where(use_skin, ns, df["n"])
    raw_d = np.where(use_skin, ds, df["dissat"])
    df["d"] = (raw_d * raw_n + prior * k) / (raw_n + k)
    df["basis"] = np.where(use_skin, f"{skin} 리뷰 " + ns.astype(int).astype(str) + "건", "전체 리뷰 " + df["n"].astype(str) + "건")
    key_aspect = {"건성": "보습력/수분감", "지성": "흡수력", "복합성": "흡수력", "민감성": "자극성"}[skin]
    a = kr_asp[kr_asp["Aspect"] == key_aspect].set_index("code")
    df["key_pos"] = df["code"].map(a["pos"]) if key_aspect != "자극성" else 1 - df["code"].map(a["neg"])
    df["key_pos"] = df["key_pos"].fillna(df["key_pos"].median() if df["key_pos"].notna().any() else 0.5)
    df["s"] = (1 - df["d"]) * 0.6 + df["key_pos"] * 0.4 - df["risk"] * 0.2
    return df.sort_values("s", ascending=False).head(3), key_aspect


def ranked_bars(df, x, y, x_title, x_format=None, height=260):
    """순위가 낮을수록(아래로 갈수록) 포인트 컬러가 점점 옅어지는 가로 막대그래프."""
    df = df.sort_values(x, ascending=False).reset_index(drop=True)
    df["순위"] = df.index + 1
    n = max(len(df), 2)
    c0, c1 = np.array([0xC9, 0x56, 0x6B]), np.array([0xF4, 0xD9, 0xDF])
    palette = ["#%02X%02X%02X" % tuple((c0 + (c1 - c0) * i / (n - 1)).astype(int)) for i in range(n)]
    axis = alt.Axis(format=x_format) if x_format else alt.Axis()
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            x=alt.X(f"{x}:Q", title=x_title, axis=axis),
            y=alt.Y(f"{y}:N", sort="-x", title=None),
            color=alt.Color("순위:O", scale=alt.Scale(range=palette), legend=None),
            tooltip=[alt.Tooltip(y), alt.Tooltip(x, format=x_format or ".2f")],
        )
        .properties(height=height)
    )


def pname(brand, product):
    p = str(product)
    return p[len(brand):].strip() if p.lower().startswith(str(brand).lower()) else p


def stars(sat):
    """만족 확률(0~1)을 별점으로: 별 5개 = 100%, 4개 반 = 90% (0.5개 단위로 반올림)."""
    n = round(float(sat) * 10) / 2
    pct = n / 5 * 100
    return (
        f"<span style='position:relative;display:inline-block;font-size:1.35rem;letter-spacing:2px;line-height:1'>"
        f"<span style='color:#E2E2E2'>★★★★★</span>"
        f"<span style='position:absolute;left:0;top:0;width:{pct:.0f}%;overflow:hidden;white-space:nowrap;color:{ACCENT}'>★★★★★</span>"
        f"</span> <span style='font-size:0.9rem;color:#555;font-weight:600'>{n:.1f}</span>"
    )


def gauge(pct, label="확신도"):
    st.markdown(
        f"""<div class="gauge-wrap"><div class="gauge-top"><span>{label}</span><span>{int(pct)}%</span></div>
        <div class="gauge-bar"><div class="gauge-fill" style="width:{int(pct)}%"></div></div></div>""",
        unsafe_allow_html=True,
    )


def confidence():
    s = st.session_state
    c = 10
    c += 15 if s.get("skin") else 0
    c += 25 if s.get("cur_lab") is not None else 0
    c += 15 if s.get("concerns") else 0
    c += 10 if s.get("finish_pref") not in (None, "상관없어요") else 5 if s.get("finish_pref") else 0
    c += 10 if s.get("cover_pref") not in (None, "상관없어요") else 5 if s.get("cover_pref") else 0
    return min(c, 85)


def go(step):
    st.session_state.step = step
    st.rerun()


DATA_NOTE = (
    "한국 소비자 리뷰는 AI Hub 「속성기반 감정분석 데이터」(화장품)를 사용했어요. "
    "공개 데이터의 브랜드명이 비공개(마스킹)라서 기초 제품은 '크림 A'처럼 임의 코드로 표시해요. "
    "파데 호수 색은 The Pudding·TidyTuesday 「Makeup Shades」, 제품 정보는 Kaggle 「Sephora Products and Skincare Reviews」 기준이에요."
)

# ─────────────────────────────────────────────
# 비밀번호
# ─────────────────────────────────────────────
if "auth" not in st.session_state:
    st.session_state.auth = False
if not st.session_state.auth:
    st.markdown("### 마이코스")
    st.caption("나만을 위한 화장품 찾기 · AI Business Challenge 2027")
    pw = st.text_input("비밀번호", type="password")
    if st.button("입장하기", type="primary"):
        if pw == PASSWORD:
            st.session_state.auth = True
            st.rerun()
        else:
            st.error("비밀번호가 맞지 않아요.")
    st.stop()

# ─────────────────────────────────────────────
# 화면
# ─────────────────────────────────────────────
if "step" not in st.session_state:
    st.session_state.step = 0

tab_find, tab_analysis = st.tabs(["화장품 찾기", "분석 리포트"])

with tab_find:
    s = st.session_state
    step = s.step

    # 0. 시작
    if step == 0:
        st.markdown(
            f"""<div class="hero"><div class="t">MyCos · my cosmetic</div>
            <div class="m">나만을 위한 화장품 찾기</div></div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='text-align:center;color:#555;line-height:1.7'>"
            "지금 쓰는 파데와 아쉬웠던 점을 알려주시면<br>"
            "색은 비슷하게, 아쉬운 점은 덜한 <b>환승템</b>을 찾아드려요."
            "</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        s.name = st.text_input("이름(닉네임)", value=s.get("name", ""), placeholder="예: 예담")
        s.want = st.segmented_control("어떤 베이스를 찾고 있나요?", ["쿠션", "파운데이션"], default=s.get("want", "쿠션"))
        if st.button("시작하기", type="primary", width="stretch", disabled=not s.want):
            s.base_type = s.want
            go(1)

    # 1. 피부타입
    elif step == 1:
        gauge(confidence())
        st.markdown("#### 피부타입을 알려주세요")
        s.skin = st.segmented_control("피부타입", SKIN_TYPES, default=s.get("skin"), label_visibility="collapsed")
        c1, c2 = st.columns(2)
        if c1.button("이전", width="stretch"):
            go(0)
        if c2.button("다음", type="primary", width="stretch", disabled=not s.skin):
            go(2)

    # 2. 지금 쓰는 파데
    elif step == 2:
        gauge(confidence())
        st.markdown(f"#### 지금 쓰는 베이스를 알려주세요")
        st.caption(f"찾는 제품 유형: {s.get('want', '쿠션')} · 지금 쓰는 제품은 쿠션·파운데이션 상관없이 골라도 돼요")
        mode = st.radio("찾는 방법", ["제품 목록에서 고르기", "색상으로 직접 고르기"], horizontal=True)
        if mode == "제품 목록에서 고르기":
            sh = shades.dropna(subset=["product"])
            brands = sh.groupby("brand")["asian_brand"].max().sort_values(ascending=False)
            brand_list = list(brands.index[brands]) + sorted(brands.index[~brands])
            b = st.selectbox("브랜드 (아시아 브랜드 먼저)", brand_list)
            p = st.selectbox("제품", sorted(sh[sh.brand == b]["product"].unique()))
            opts = sh[(sh.brand == b) & (sh["product"] == p)].copy()
            opts["label"] = opts["shade"].fillna("").astype(str).str.strip().replace("", np.nan).fillna(opts["hex"])
            lab = st.selectbox("호수", opts["label"].tolist())
            row = opts[opts["label"] == lab].iloc[0]
            st.markdown(
                f"<span class='swatch' style='background:{row.hex}'></span> &nbsp;<b>{b}</b> {p} · {lab}",
                unsafe_allow_html=True,
            )
            s.cur_lab = [row.L, row.a, row.b]
            s.cur_key = f"{b}|{p}"
            s.cur_desc = f"{b} {p} · {lab}"
            s.cur_hex = row.hex
        else:
            hx = st.color_picker("내 파데 색과 가장 비슷한 색을 골라주세요", s.get("cur_hex", "#E3B79C"))
            s.cur_lab = list(hex_to_lab(hx))
            s.cur_key = None
            s.cur_desc = "직접 고른 색"
            s.cur_hex = hx
        c1, c2 = st.columns(2)
        if c1.button("이전", width="stretch"):
            go(1)
        if c2.button("다음", type="primary", width="stretch"):
            go(3)

    # 3. 아쉬운 점
    elif step == 3:
        gauge(confidence())
        st.markdown("#### 지금 제품에서 아쉬운 점은요? (여러 개 선택)")
        s.concerns = st.pills("아쉬운 점", list(CONCERNS), selection_mode="multi", default=s.get("concerns", []), label_visibility="collapsed") or []
        if s.concerns:
            asp = [CONCERNS[c][0] for c in s.concerns]
            t = by_type[(by_type.ptype == s.get("base_type", "쿠션")) & (by_type.Aspect.isin(asp))]
            if len(t):
                top = t.sort_values("neg", ascending=False).iloc[0]
                st.markdown(
                    f"<div class='note'>한국 소비자 {s.get('base_type','쿠션')} 리뷰에서 '{top.Aspect}' 불만은 "
                    f"{top.neg:.0%}였어요 (속성 언급 {int(top.n)}건 기준).</div>",
                    unsafe_allow_html=True,
                )
        c1, c2 = st.columns(2)
        if c1.button("이전", width="stretch"):
            go(2)
        if c2.button("다음", type="primary", width="stretch"):
            go(4)

    # 4. 범위 좁히기
    elif step == 4:
        gauge(confidence())
        st.markdown("#### 조금만 더 좁혀볼게요")
        s.finish_pref = st.segmented_control("원하는 마무리감", ["보송한 매트", "자연스러운", "촉촉한 광", "상관없어요"], default=s.get("finish_pref", "상관없어요"))
        s.cover_pref = st.segmented_control("원하는 커버", ["가볍게", "적당히", "확실하게", "상관없어요"], default=s.get("cover_pref", "상관없어요"))
        s.asia_first = st.toggle("동아시아 피부톤·브랜드 우선으로 추천", value=s.get("asia_first", True))
        c1, c2 = st.columns(2)
        if c1.button("이전", width="stretch"):
            go(3)
        if c2.button("결과 보기", type="primary", width="stretch"):
            go(5)

    # 5. 결과
    elif step == 5:
        name = s.get("name") or "고객"
        top3, target = recommend_foundation(
            s.cur_lab, s.cur_key, s.skin, s.get("concerns", []),
            s.get("finish_pref") or "상관없어요", s.get("cover_pref") or "상관없어요", s.get("asia_first", True),
            s.get("want", "쿠션"),
        )
        gap = float(top3["score"].iloc[0] - top3["score"].iloc[1]) if len(top3) > 1 else 0.1
        conf = min(98, confidence() + 8 + int(min(gap, 0.1) * 100))
        gauge(conf)

        best = top3.iloc[0]
        st.markdown(
            f"""<div class="hero"><div class="t">{s.get('want', '쿠션')} 추천</div>
            <div class="m">지금 {name}님에게<br>제일 잘 맞는 제품은</div><div class="p">{best.brand} {pname(best.brand, best['product'])}<br>{best.shade if isinstance(best.shade, str) and best.shade.strip() else ''}예요</div></div>""",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.markdown(
            f"<div class='card'><div class='label'>지금 쓰는 색</div><div class='big'><span class='swatch' style='background:{s.cur_hex}'></span></div>"
            f"<div class='sub'>{s.cur_desc}</div></div>",
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"<div class='card'><div class='label'>추천 색</div><div class='big'><span class='swatch' style='background:{best.hex}'></span></div>"
            f"<div class='sub'>색 차이 ΔE {best.dE:.1f} · 평점 {best.rating:.1f}</div></div>" if pd.notna(best.rating) else
            f"<div class='card'><div class='label'>추천 색</div><div class='big'><span class='swatch' style='background:{best.hex}'></span></div>"
            f"<div class='sub'>색 차이 ΔE {best.dE:.1f}</div></div>",
            unsafe_allow_html=True,
        )
        if best.reasons:
            st.markdown("**추천 이유** " + " ".join(f"<span class='pill'>{r}</span>" for r in dict.fromkeys(best.reasons)), unsafe_allow_html=True)
        if s.get("concerns"):
            shift = [c for c in s.concerns if CONCERNS[c][1] != (0, 0, 0)]
            if shift:
                st.markdown(f"<div class='note'>'{', '.join(shift)}'를 반영해 지금 색에서 살짝 보정한 색을 기준으로 찾았어요.</div>", unsafe_allow_html=True)

        if not best.formula_ok:
            st.markdown(f"<div class='note'>공개 데이터에 {s.get('want')} 제품 호수가 적어서, 색이 더 가까운 다른 유형도 함께 보여드려요.</div>", unsafe_allow_html=True)
        st.markdown("##### 이 제품이 아쉽다면")
        for i, r in enumerate(top3.iloc[1:].itertuples(), start=2):
            st.markdown(
                f"<div class='card' style='text-align:left'><span class='swatch' style='background:{r.hex};width:28px;height:28px'></span>"
                f"&nbsp; <b>{i}순위</b> · {r.brand} {pname(r.brand, r.product)} {r.shade if isinstance(r.shade, str) else ''} "
                f"<span class='note'>(ΔE {r.dE:.1f})</span></div>",
                unsafe_allow_html=True,
            )

        # 한국 소비자 인사이트 + 불만족 위험도
        st.markdown("##### 한국 소비자 리뷰로 본 내 고민")
        asp = [CONCERNS[c][0] for c in s.get("concerns", [])]
        p, p0 = dissatisfaction_risk(s.skin, asp)
        c1, c2 = st.columns(2)
        c1.markdown(
            f"<div class='card'><div class='label'>내 고민이 그대로일 때 예상 만족도</div><div class='big'>{stars(1 - p)}</div>"
            f"<div class='sub'>평균 리뷰는 {stars(1 - p0)}</div></div>",
            unsafe_allow_html=True,
        )
        t = by_skin[(by_skin.skin == s.skin) & (by_skin.MainCategory == "메이크업/뷰티소품")].sort_values("neg", ascending=False)
        if len(t):
            r = t.iloc[0]
            c2.markdown(f"<div class='card'><div class='label'>{s.skin} 리뷰어가 가장 많이 불만인 점</div><div class='big'>{r.Aspect}</div><div class='sub'>부정 {r.neg:.0%} ({int(r.n)}건 중)</div></div>", unsafe_allow_html=True)

        # 기초 서브 추천
        st.markdown("##### 함께 보면 좋은 기초 (한국 리뷰 기반)")
        sk_top, key_aspect = recommend_skincare(s.skin, ["크림", "세럼·앰플", "로션", "토너", "밤"])
        cols = st.columns(len(sk_top))
        for rank, (col, r) in enumerate(zip(cols, sk_top.itertuples()), start=1):
            col.markdown(
                f"<div class='card'><div class='label'>{s.skin} 만족 순위</div><div class='big' style='color:{ACCENT}'>{rank}위</div>"
                f"<div class='big'>{r.code}</div><div class='sub'>{r.basis}</div></div>",
                unsafe_allow_html=True,
            )
        st.markdown(f"<div class='note'>같은 피부타입 리뷰의 불만족률과 '{key_aspect}' 평가로 순위를 매겼어요. 별점은 예상 만족도예요(별 5개 = 100%, 4개 반 = 90%).<br>{DATA_NOTE}</div>", unsafe_allow_html=True)

        st.write("")
        if st.button("처음부터 다시", width="stretch"):
            keep = {"auth": True}
            st.session_state.clear()
            st.session_state.update(keep)
            st.rerun()

# ─────────────────────────────────────────────
# 분석 리포트 탭
# ─────────────────────────────────────────────
with tab_analysis:
    st.markdown("#### 데이터")
    src = pd.DataFrame(
        [
            ["파데 호수 색", "The Pudding · TidyTuesday Makeup Shades", f"{len(shades):,}개 호수", "호수 색(hex→Lab), 색 거리 계산"],
            ["파데 제품 정보", "Kaggle Sephora Products and Skincare Reviews", f"{int(shades['rating'].notna().sum()):,}개 호수 연결", "커버력·피니시·추천 피부타입·평점"],
            ["한국 소비자 리뷰", "AI Hub 속성기반 감정분석 데이터(화장품)", f"{summ['n_reviews']:,}건 / 속성 {summ['n_aspects']:,}개", "속성별 긍정·부정, 불만족 예측"],
        ],
        columns=["용도", "데이터", "규모", "활용"],
    )
    st.dataframe(src, hide_index=True, width="stretch")
    st.markdown(f"<div class='note'>{DATA_NOTE}</div>", unsafe_allow_html=True)

    st.markdown("#### 베이스 메이크업, 한국 소비자는 어디서 실패할까")
    bt = by_type[(by_type.MainCategory == "메이크업/뷰티소품") & by_type.ptype.isin(["쿠션", "파운데이션", "팩트·파우더", "컨실러"]) & (by_type.n >= 30)]
    sel = st.segmented_control("제품 유형", ["쿠션", "파운데이션", "팩트·파우더", "컨실러"], default="쿠션", key="an_type")
    d = bt[bt.ptype == sel].sort_values("neg", ascending=False).head(8)
    chart = ranked_bars(d, "neg", "Aspect", "부정 비율", x_format="%")
    st.altair_chart(chart, width="stretch")

    st.markdown("#### 불만족 예측 모델")
    st.caption(f"평점 3점 이하 = 불만족 (전체의 {meta['base_rate']:.1%}). 학습 {meta['n_train']:,}건 / 검증 {meta['n_test']:,}건.")
    st.dataframe(perf, hide_index=True, width="stretch")
    cdf = coef[coef.index.str.startswith("neg_")].sort_values(ascending=False).head(8).rename(lambda x: x.replace("neg_", "")).reset_index()
    cdf.columns = ["속성", "영향력"]
    st.markdown("불만족 확률을 가장 크게 높이는 부정 속성 (로지스틱 회귀 계수)")
    st.altair_chart(ranked_bars(cdf, "영향력", "속성", "영향력(계수)", height=240), width="stretch")

    st.markdown("#### 파데 호수 색 분포")
    sample = shades.sample(min(1500, len(shades)), random_state=1)
    st.altair_chart(
        alt.Chart(sample)
        .mark_circle(size=28, opacity=0.85)
        .encode(
            x=alt.X("b:Q", title="노란기 (b*)"),
            y=alt.Y("L:Q", title="밝기 (L*)"),
            color=alt.Color("hex:N", scale=None),
            tooltip=["brand", "product", "shade"],
        )
        .properties(height=320),
        width="stretch",
    )
    lo, hi = shades.loc[shades.asian_range, "L"].min(), shades.loc[shades.asian_range, "L"].max()
    st.markdown(f"<div class='note'>동아시아 피부톤 구간은 일본 베스트셀러 파데 호수 밝기의 5~95% 범위(L* {lo:.0f}~{hi:.0f})로 정했어요.</div>", unsafe_allow_html=True)
