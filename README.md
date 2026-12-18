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
