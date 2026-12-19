"""
마이코스(MyCos) — 나만을 위한 화장품 찾기
데이터 전처리 · 분석 · 모델링 전체 코드 (Streamlit 앱 data/ 폴더를 이 파일로 생성)

부산대학교 경영학과 202361105 김예담 | AI비즈니스 「AI Business Challenge 2027」

[실행]
    python analysis/mycos_analysis.py

[입력 데이터 — 모두 공개 데이터, 저장소에는 포함하지 않음]
    raw/aihub/          AI Hub 「속성기반 감정분석 데이터」 화장품 라벨링 데이터(TL_*.zip.part0 3개)
    raw/allShades.csv   TidyTuesday 2021-03-30 Makeup Shades (Sephora·Ulta 파운데이션 호수 hex)
    raw/pudding_shades.csv  The Pudding 「Beauty Brawl」 shades.csv (국가별 베스트셀러 호수)
    raw/product_info.csv    Kaggle Sephora Products and Skincare Reviews — product_info.csv

[출력]
    data/               앱이 읽는 집계 결과(원본 리뷰 문장은 포함하지 않음)
    private/            익명 코드 ↔ 마스킹 상품명 대응표(배포하지 않음)

[전체 흐름]
    1. AI Hub 리뷰 불러오기 → 리뷰 표 + 속성(Aspect) 표
    2. 전처리: 평점 정규화, 피부타입 언급 추출, 제품 유형 분류
    3. 기초 분석: 제품 유형별·피부타입별 속성 부정 비율
    4. 불만족(평점 3점 이하) 예측 모델: 로지스틱 회귀 · 의사결정나무 · 랜덤포레스트 비교
    5. 기초 제품 집계: 같은 제품끼리 묶어 임의 코드 부여, 제품별 불만족률·예상 위험도
    6. 호수 색 데이터: hex → CIE Lab 변환, 언더톤, 동아시아 구간, 세포라 제품 태그 결합
    7. 요약 수치 저장
"""

import ast
import difflib
import glob
import json
import re
import string
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
OUT = ROOT / "data"
PRIVATE = ROOT / "private"
SEED = 42

SKINS = ["건성", "지성", "복합성", "민감성", "트러블"]
BASE_TYPES = ["선쿠션", "쿠션", "파운데이션", "팩트·파우더", "컨실러", "프라이머·베이스", "비비·CC"]


# ──────────────────────────────────────────────────────────────
# 1. AI Hub 리뷰 불러오기
# ──────────────────────────────────────────────────────────────
def load_aihub():
    """라벨링 zip 안의 JSON(리뷰 1건 = 원문 + 속성별 감성 목록)을 리뷰 표와 속성 표로 펼친다."""
    reviews, aspects = [], []
    files = sorted(glob.glob(str(RAW / "aihub" / "**" / "TL_*.zip*"), recursive=True))
    if not files:
        raise FileNotFoundError("raw/aihub 아래에 AI Hub 라벨링 데이터(TL_*.zip.part0)를 넣어주세요.")
    for f in files:
        with zipfile.ZipFile(f) as z:
            for name in z.namelist():
                if not name.endswith(".json"):
                    continue
                for doc in json.loads(z.read(name).decode("utf-8-sig")):
                    idx = int(doc["Index"])
                    reviews.append({
                        "Index": idx,
                        "Source": doc.get("Source"),              # 쇼핑몰 / SNS
                        "MainCategory": doc.get("MainCategory"),  # 스킨케어 / 메이크업·뷰티소품 / 헤어·바디케어
                        "ProductName": doc.get("ProductName"),    # 브랜드 일부가 OO·** 로 마스킹된 상품명
                        "ReviewScore": pd.to_numeric(doc.get("ReviewScore"), errors="coerce"),
                        "RawText": doc.get("RawText"),
                    })
                    for a in doc.get("Aspects", []):
                        aspects.append({
                            "Index": idx,
                            "Aspect": a["Aspect"],                          # 예: 색상, 보습력/수분감, 밀착력/접착력
                            "Polarity": int(a["SentimentPolarity"]),        # 1 긍정 / 0 중립 / -1 부정
                        })
    return pd.DataFrame(reviews), pd.DataFrame(aspects)


# ──────────────────────────────────────────────────────────────
# 2. 전처리
# ──────────────────────────────────────────────────────────────
SKIN_PATTERNS = {   # 리뷰 본문에서 작성자의 피부타입 언급을 찾는 규칙
    "건성": r"건성|건조한 피부",
    "지성": r"지성|기름진 피부|개기름",
    "복합성": r"복합성|수부지",
    "민감성": r"민감성|민감한 피부|예민한 피부",
    "트러블": r"트러블|여드름|뾰루지",
}

# 상품명 키워드로 제품 유형을 나눈다(위에서부터 먼저 걸리는 규칙 적용)
TYPE_RULES = [
    ("선쿠션", r"선쿠션|썬쿠션"), ("쿠션", r"쿠션"), ("파운데이션", r"파운데이션"), ("팩트·파우더", r"팩트|파우더"),
    ("컨실러", r"컨실러"), ("프라이머·베이스", r"프라이머|베이스"), ("비비·CC", r"비비|BB|CC"),
    ("밤", r"밤"), ("마스크팩", r"마스크"), ("선케어", r"선스틱|선크림|자외선"), ("클렌저", r"클렌징|폼|클렌저"),
    ("토너", r"토너|스킨"), ("로션", r"로션|에멀전"), ("크림", r"크림"), ("세럼·앰플", r"세럼|앰플"),
    ("기초 세트", r"세트|기초|\d종"),
]


def product_type(name, category):
    name = str(name).split("+")[0]     # '+' 뒤는 사은품·추가 구성이므로 본품 이름만 본다
    for t, pat in TYPE_RULES:
        if re.search(pat, name):
            # 메이크업 카테고리가 아닌데 '베이스·파우더' 등이 걸리는 경우(예: 베이비파우더향 샴푸)는 제외
            if t in BASE_TYPES and category != "메이크업/뷰티소품":
                continue
            if t not in BASE_TYPES and category != "스킨케어":
                continue
            return t
    return "기타"


def preprocess(rv):
    rv = rv.copy()
    # 평점: 일부 쇼핑몰은 100점 만점 → 5점 만점으로 환산. SNS 리뷰는 평점 없음(NaN)
    rv["score"] = np.where(rv["ReviewScore"] > 5, rv["ReviewScore"] / 20, rv["ReviewScore"])
    text = rv["RawText"].fillna("")
    for s, pat in SKIN_PATTERNS.items():
        rv[f"skin_{s}"] = text.str.contains(pat)
    rv["ptype"] = [product_type(n, c) for n, c in zip(rv["ProductName"], rv["MainCategory"])]
    return rv


# ──────────────────────────────────────────────────────────────
# 3. 기초 분석: 속성별 부정 비율
# ──────────────────────────────────────────────────────────────
def aspect_tables(rv, asp):
    scored = rv[rv["score"].notna()]
    x = asp.merge(scored[["Index", "MainCategory", "ptype"] + [f"skin_{s}" for s in SKINS]], on="Index")
    x["neg"] = (x["Polarity"] < 0).astype(int)

    # 제품 유형별: 예) 쿠션 리뷰에서 '색상'이 언급될 때 부정인 비율 (언급 20건 이상만)
    by_type = (x.groupby(["MainCategory", "ptype", "Aspect"])
                 .agg(n=("neg", "size"), neg=("neg", "mean")).reset_index())
    by_type = by_type[by_type["n"] >= 20]

    # 피부타입별: 예) 건성 언급 리뷰에서 속성별 부정 비율 (언급 15건 이상만)
    #   메이크업은 향수·립 등을 빼고 베이스 제품 리뷰만 사용
    x = x[(x["MainCategory"] == "스킨케어") | x["ptype"].isin(BASE_TYPES)]
    rows = []
    for s in SKINS:
        g = (x[x[f"skin_{s}"]].groupby(["MainCategory", "Aspect"])
               .agg(n=("neg", "size"), neg=("neg", "mean")).reset_index())
        g["skin"] = s
        rows.append(g[g["n"] >= 15])
    by_skin = pd.concat(rows, ignore_index=True)
    return by_type, by_skin


# ──────────────────────────────────────────────────────────────
# 4. 불만족 예측 모델
# ──────────────────────────────────────────────────────────────
def build_features(rv, asp):
    """리뷰 1건 = 1행. 피부타입 언급, 카테고리, 속성별 부정/긍정 언급 여부(0/1)."""
    d = rv[rv["score"].notna()].copy()
    y = (d["score"] <= 3).astype(int).values            # 평점 3점 이하 = 불만족
    a = asp[asp["Polarity"] != 0].copy()
    a["k"] = np.where(a["Polarity"] < 0, "neg_", "pos_") + a["Aspect"]
    dummies = (pd.crosstab(a["Index"], a["k"]) > 0).astype(int)
    X = d[["Index"] + [f"skin_{s}" for s in SKINS]].copy()
    X = X.join(pd.get_dummies(d["MainCategory"], prefix="cat").astype(int))
    X = X.merge(dummies, left_on="Index", right_index=True, how="left").fillna(0)
    X = X.drop(columns="Index").astype(float)
    return d, X, y


def train_models(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
    models = {
        # 불만족이 5.4%뿐인 불균형 데이터 → class_weight="balanced"로 소수 클래스에 가중치
        "로지스틱 회귀": LogisticRegression(class_weight="balanced", max_iter=2000),
        "의사결정나무": DecisionTreeClassifier(class_weight="balanced", max_depth=6, random_state=SEED),
        "랜덤포레스트": RandomForestClassifier(class_weight="balanced", n_estimators=300, min_samples_leaf=5,
                                          n_jobs=-1, random_state=SEED),
    }
    perf = []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        pred = m.predict(Xte)
        perf.append({"모델": name, "AUC": round(roc_auc_score(yte, p), 3),
                     "재현율": round(recall_score(yte, pred), 3), "정밀도": round(precision_score(yte, pred), 3)})
    lr = models["로지스틱 회귀"]
    coef = pd.Series(lr.coef_[0], index=X.columns, name="coef")

    # 앱에 보여줄 '예상 만족도'는 실제 확률이어야 하므로, 같은 학습 데이터로 가중치 보정 없이 한 번 더 학습
    risk = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    risk_coef = pd.Series(risk.coef_[0], index=X.columns, name="coef")

    meta = {"intercept": float(lr.intercept_[0]), "n_train": int(len(ytr)), "n_test": int(len(yte)),
            "base_rate": float(y.mean()), "risk_intercept": float(risk.intercept_[0])}
    return pd.DataFrame(perf), coef, risk_coef, meta, lr


# ──────────────────────────────────────────────────────────────
# 5. 기초·베이스 제품 집계 (브랜드 마스킹 → 임의 코드)
# ──────────────────────────────────────────────────────────────
DROP_WORDS = {"세트", "기본구성", "더블구성", "구성", "본품", "리필", "기본", "더블", "대박세트", "패키지",
              "스페셜", "초특가", "특가", "단품", "증정", "1세트", "기획", "특별구성", "전구성", "매니아구성"}


def core_name(name):
    """용량·개수·구성 표현을 지워 같은 제품끼리 묶는다. 예) 'OO D** 페이셜 크림 150ml 1개' → 'OO D** 페이셜 크림'"""
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", str(name))          # 괄호 안 구성 설명
    s = s.split("+")[0]                                       # '+' 뒤 사은품·추가 구성
    toks = []
    for t in s.split():
        if re.fullmatch(r"[\d.,]+\s*(ml|mL|ML|g|G|매|개|입|종|회|ea|EA|개입|세트)?", t):
            continue                                          # 150ml, 1개, 2종 …
        if t in DROP_WORDS or re.fullmatch(r"\d+종", t):
            continue
        toks.append(t)
    return " ".join(toks).strip()


def product_tables(rv, asp, X_all, model, min_reviews=30):
    d = rv[rv["score"].notna()].copy()
    d["risk"] = model.predict_proba(X_all)[:, 1]   # 리뷰별 불만족 위험 점수(불균형 보정 모델, 제품 간 상대 비교용)
    d = d[d["ptype"] != "기타"]
    d["core"] = d["ProductName"].map(core_name)
    d["dissat"] = (d["score"] <= 3).astype(float)

    g = d.groupby(["ptype", "core"])
    prod = g.agg(n=("score", "size"), score=("score", "mean"), dissat=("dissat", "mean"), risk=("risk", "mean")).reset_index()
    for s in SKINS:   # 피부타입을 언급한 리뷰만의 리뷰 수·불만족률
        sub = d[d[f"skin_{s}"]].groupby(["ptype", "core"]).agg(**{f"n_{s}": ("score", "size"),
                                                                    f"dissat_{s}": ("dissat", "mean")})
        prod = prod.merge(sub, on=["ptype", "core"], how="left")
    prod = prod[prod["n"] >= min_reviews].copy()
    prod["cat"] = np.where(prod["ptype"].isin(BASE_TYPES), "베이스", "기초")

    # 유형 안에서 리뷰 수 순으로 A, B, C … 임의 코드 부여 (공개 데이터의 브랜드 마스킹 때문)
    prod = prod.sort_values(["ptype", "n"], ascending=[True, False])
    prod["code"] = prod["ptype"] + " " + prod.groupby("ptype").cumcount().map(lambda i: string.ascii_uppercase[i])
    mapping = prod[["code", "core"]]

    # 제품별 속성 언급 수·부정 비율·긍정 비율
    x = asp.merge(d[["Index", "ptype", "core"]], on="Index").merge(prod[["ptype", "core", "code"]], on=["ptype", "core"])
    pa = (x.groupby(["code", "Aspect"])
            .agg(cnt=("Polarity", "size"), neg=("Polarity", lambda s: (s < 0).mean()), pos=("Polarity", lambda s: (s > 0).mean()))
            .reset_index())
    pa = pa[pa["cnt"] >= 5][["Aspect", "cnt", "neg", "pos", "code"]]

    cols = ["n", "ptype", "score", "dissat", "risk"] + [c for s in SKINS for c in (f"n_{s}", f"dissat_{s}")] + ["cat", "code"]
    return prod[cols].reset_index(drop=True), pa.reset_index(drop=True), mapping


# ──────────────────────────────────────────────────────────────
# 6. 호수 색 데이터
# ──────────────────────────────────────────────────────────────
def hex_to_lab(h):
    """sRGB hex → CIE Lab (D65). 색 차이(ΔE)를 사람 눈에 가깝게 계산하기 위해 Lab을 사용."""
    h = str(h).lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255
    rgb = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ rgb / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def norm_key(brand, product):
    k = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    return f"{k(brand)}|{k(product)}"


PUDDING_GROUP = {0: "Fenty", 1: "MUFE", 2: "US 베스트셀러", 3: "BIPOC 창업 브랜드", 4: "US 하이엔드",
                 5: "나이지리아 베스트셀러", 6: "일본 베스트셀러", 7: "인도 베스트셀러"}
ASIAN_BRANDS = {"AMOREPACIFIC", "Dr. Jart+", "Shiseido", "RMK", "Addiction", "Shu Uemera", "Kate", "IPSA"}


def sephora_tags(path):
    """세포라 제품 하이라이트에서 커버력·피니시·추천 피부·롱웨어·보습·오일프리·제형 태그를 뽑는다."""
    p = pd.read_csv(path)
    p = p[p["tertiary_category"].isin(["Foundation", "Tinted Moisturizer", "BB & CC Cream", "BB & CC Creams"])].copy()
    rows = []
    for _, r in p.iterrows():
        hl = ast.literal_eval(r["highlights"]) if isinstance(r["highlights"], str) else []
        pick = lambda pat: next((re.sub(pat, r"\1", h) for h in hl if re.fullmatch(pat, h)), None)
        rows.append({
            "sk": norm_key(r["brand_name"], r["product_name"]), "product_id": r["product_id"],
            "커버력": pick(r"(Light|Medium|Full) Coverage"), "피니시": pick(r"(Natural|Matte|Radiant|Satin) Finish"),
            "추천피부": pick(r"Best for (.*) Skin"), "롱웨어": "Long-wearing" in hl, "보습": "Hydrating" in hl,
            "오일프리": "Oil Free" in hl, "제형": pick(r"(.*) Formula"),
            "rating": r["rating"], "reviews": r["reviews"], "price_usd": r["price_usd"],
        })
    return pd.DataFrame(rows).drop_duplicates("sk")


def build_shades():
    a = pd.read_csv(RAW / "allShades.csv")
    a = pd.DataFrame({
        "brand": a["brand"], "product": a["product"],
        "shade": (a["specific"].fillna("") + " " + a["name"].fillna("")).str.strip().replace("", np.nan),
        "hex": a["hex"].str.upper(),
        "retailer": np.where(a["url"].str.contains("sephora", case=False, na=False), "Sephora", "Ulta"),
        "source": "TidyTuesday allShades", "group": np.nan,
    })
    pu = pd.read_csv(RAW / "pudding_shades.csv")
    pu = pd.DataFrame({
        "brand": pu["brand"], "product": pu["product"], "shade": np.nan, "hex": "#" + pu["hex"].str.upper(),
        "retailer": np.nan, "source": "Pudding shades(2018)", "group": pu["group"].map(PUDDING_GROUP),
    })
    s = pd.concat([a, pu], ignore_index=True).dropna(subset=["hex"])
    s[["L", "a", "b"]] = pd.DataFrame([hex_to_lab(h) for h in s["hex"]], index=s.index)

    hue = np.degrees(np.arctan2(s["b"], s["a"]))             # 색상각: 작을수록 붉은기, 클수록 노란기
    s["undertone"] = np.select([hue < 50, hue < 60], ["핑크(쿨)", "뉴트럴"], "옐로(웜)")
    # 아시아 브랜드: 한국·일본 브랜드 + 일본 베스트셀러 목록에 오른 제품
    s["asian_brand"] = s["brand"].isin(ASIAN_BRANDS) | (s["group"] == "일본 베스트셀러")
    jp = s.loc[s["group"] == "일본 베스트셀러", "L"]
    lo, hi = (float(v) for v in np.percentile(jp, [5, 95]))                        # 일본 베스트셀러 호수 밝기의 5~95% = 동아시아 구간
    s["asian_range"] = s["L"].between(lo, hi)

    # 세포라 제품과 연결: 같은 브랜드 안에서 제품명 유사도(difflib) 0.8 이상인 가장 비슷한 제품
    #   (데이터마다 'SPF 15', 'Stay Matte' ↔ 'Stay-Matte'처럼 표기가 조금씩 달라 완전일치로는 놓치는 제품이 많음)
    tags = sephora_tags(RAW / "product_info.csv")
    tags["bk"], tags["pk"] = tags["sk"].str.split("|").str[0], tags["sk"].str.split("|").str[1]
    link = {}
    for b, p in s[["brand", "product"]].drop_duplicates().itertuples(index=False):
        bk, pk = norm_key(b, p).split("|")
        cand = tags[tags["bk"] == bk]
        if cand.empty:
            continue
        sim = cand["pk"].map(lambda x: difflib.SequenceMatcher(None, pk, x).ratio())
        if sim.max() >= 0.8:
            link[(b, p)] = cand.loc[sim.idxmax(), "sk"]
    s["sk"] = [link.get((b, p)) for b, p in zip(s["brand"], s["product"])]
    s = s.merge(tags.drop(columns=["bk", "pk"]), on="sk", how="left")
    cols = ["brand", "product", "shade", "hex", "L", "a", "b", "undertone", "asian_brand", "asian_range", "retailer", "source",
            "group", "커버력", "피니시", "추천피부", "롱웨어", "보습", "오일프리", "제형", "rating", "reviews", "price_usd"]
    return s[cols], {"asian_L_range": [round(lo, 2), round(hi, 2)], "n_linked": int(s["product_id"].notna().sum())}


# ──────────────────────────────────────────────────────────────
# 실행
# ──────────────────────────────────────────────────────────────
def main():
    OUT.mkdir(exist_ok=True)
    PRIVATE.mkdir(exist_ok=True)

    print("1) AI Hub 리뷰 불러오기")
    rv, asp = load_aihub()
    print(f"   리뷰 {len(rv):,}건 · 속성 {len(asp):,}개")

    print("2) 전처리")
    rv = preprocess(rv)

    print("3) 속성별 부정 비율")
    by_type, by_skin = aspect_tables(rv, asp)
    by_type.to_csv(OUT / "kr_aspect_by_type.csv", index=False)
    by_skin.to_csv(OUT / "kr_aspect_by_skin.csv", index=False)
    cu = by_type[(by_type.ptype == "쿠션")].sort_values("neg", ascending=False)
    print("   쿠션 리뷰 부정 비율 상위:", ", ".join(f"{a} {v:.1%}" for a, v in zip(cu.Aspect.head(3), cu.neg.head(3))))

    print("4) 불만족 예측 모델")
    d, X, y = build_features(rv, asp)
    perf, coef, risk_coef, meta, lr_model = train_models(X, y)
    print(perf.to_string(index=False))
    perf.to_csv(OUT / "model_perf.csv", index=False)
    coef.to_csv(OUT / "model_coef.csv")
    risk_coef.to_csv(OUT / "risk_coef.csv")
    json.dump(meta, open(OUT / "model_meta.json", "w"), ensure_ascii=False, indent=1)

    print("5) 제품 집계")
    prod, prod_asp, mapping = product_tables(rv, asp, X, lr_model)
    prod.to_csv(OUT / "kr_products.csv", index=False)
    prod_asp.to_csv(OUT / "kr_product_aspects.csv", index=False)
    mapping.to_csv(PRIVATE / "code_mapping_private.csv", index=False)   # 배포하지 않음
    print(f"   제품 {len(prod)}개 (기초 {(prod.cat == '기초').sum()} · 베이스 {(prod.cat == '베이스').sum()})")

    print("6) 호수 색 데이터")
    shades, info = build_shades()
    shades.to_csv(OUT / "shades.csv", index=False)
    print(f"   호수 {len(shades):,}개 · 브랜드 {shades.brand.nunique()}개 · 세포라 태그 연결 {info['n_linked']:,}개 · 동아시아 L* 구간 {info['asian_L_range']}")

    print("7) 요약")
    summary = {"n_reviews": int(len(d)), "n_aspects": int(len(asp)),
               "n_base": int(d["ptype"].isin(BASE_TYPES).sum()), "n_skincare": int((d["MainCategory"] == "스킨케어").sum())}
    json.dump(summary, open(OUT / "kr_summary.json", "w"), ensure_ascii=False, indent=1)
    print("  ", summary)


if __name__ == "__main__":
    main()
