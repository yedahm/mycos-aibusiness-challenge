# 마이코스 (MyCos) — 나만을 위한 화장품 찾기
AI Business Challenge 2027 · 부산대학교 경영학과 202361105 김예담

## 실행
```
pip install -r requirements.txt
streamlit run app.py
```
비밀번호: kmis

## 데이터
- 파데 호수 색: The Pudding · TidyTuesday 「Makeup Shades」
- 파데 제품 정보: Kaggle 「Sephora Products and Skincare Reviews」
- 한국 소비자 리뷰: AI Hub 「속성기반 감정분석 데이터」(화장품) — 원본은 포함하지 않고 집계 결과만 data/에 포함
- 공개 데이터의 브랜드명이 비공개(마스킹)라서 한국 리뷰 기반 제품은 '크림 A'처럼 임의 코드로 표시

## 분석 코드
`analysis/mycos_analysis.py` 하나로 전처리부터 모델링까지 실행하고, 앱이 읽는 `data/` 폴더를 다시 만듭니다.
```
python analysis/mycos_analysis.py
```
원본 데이터는 `raw/` 폴더에 직접 넣어야 합니다(저장소에는 포함하지 않음).
- `raw/aihub/` AI Hub 라벨링 데이터 `TL_*.zip.part0` 3개
- `raw/allShades.csv`, `raw/pudding_shades.csv`, `raw/product_info.csv`

| 단계 | 내용 |
| --- | --- |
| 1 | AI Hub 리뷰 → 리뷰 표 + 속성 표 |
| 2 | 평점 정규화, 피부타입 언급 추출, 제품 유형 분류 |
| 3 | 제품 유형별·피부타입별 속성 부정 비율 |
| 4 | 불만족(평점 3점 이하) 예측: 로지스틱 회귀 · 의사결정나무 · 랜덤포레스트 |
| 5 | 제품 집계 · 임의 코드 부여 |
| 6 | 호수 hex → Lab, 언더톤, 동아시아 구간, 세포라 태그 결합 |
