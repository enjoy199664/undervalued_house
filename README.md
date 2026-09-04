# House Prices — Undervalued Property Detection

학습에 사용되지 않은 test 데이터(총 276행)로부터 **저평가 집 매물을 탐지**한다.

> 세부 EDA 과정, VIF/Permutation Importance 변수 제거 근거, 모델별 튜닝 파라미터, 저평가 매물 군집 분석 상세 결과는 [docs/DETAILED_ANALYSIS.md](docs/DETAILED_ANALYSIS.md) 참고

---

## 핵심 결과

| Estimator | Best RMSLE | 순위 |
|---|---|---|
| SVR | 0.1458 | 1등 |
| LGBM | 0.1607 | 2등 |
| Random Forest | 0.1662 | 3등 |
| XGBoost | 0.1693 | 4등 |
| Ridge | 0.1759 | 5등 |
| **Voting (LGBM+SVR)** | **0.1457** | 최종 채택 |

- Voting(LGBM+SVR) 모델이 test 데이터 기준 **RMSLE 0.1457**(약 14.57% 상대오차) 기록. 다만 estimator 간 예측값 상관관계가 0.9 이상으로 매우 높아, 앙상블의 실질적 이득은 크지 않았고 사실상 SVR 단독 성능에 수렴
- 예측가 대비 10% 이상 저렴하게 팔린 매물을 저평가로 정의 → **276개 중 35개 추출**
- 효과크기 검정 결과 저평가 매물은 poolarea, fullbath, totalbsmtsf, exterqual에서 정상 매물보다 다소 우세, 반대로 garagearea, garagefinish, garagequal, kitchenabvgr, lotfrontage/lotarea는 정상 매물이 더 큼 → **차고·부지 스펙은 아쉽지만 실내 요소는 준수한 매물**에서 저평가가 상대적으로 자주 발생
- K-Prototypes 군집 분석 결과 저평가 매물은 단일 유형이 아니라 **최소 3가지 뚜렷한 패턴**(중산층 표준 단독주택, 좁은 부지 타운하우스형, 절대 스펙 최상급인데도 저평가된 고급 매물)으로 구분됨

## 데이터

**Kaggle House Prices** (Ames Housing 기반) — [Kaggle 링크](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

- `saleprice` — 타깃, 매매가 ($)
- 부지 면적, 건축연도, 자재/마감 품질 등급, 지하실·차고·벽난로·수영장 등 부속시설, 동네(neighborhood) 등 총 79개 원본 변수

## 분석 흐름

1. **데이터 분리**: 2003년 이후 지어진 매물(276개, 전체의 약 19%)을 test로 분리하고, 나머지를 train(1,184개)으로 사용
2. **데이터 품질/결측치 확인**: BigQuery SQL로 변수 간 논리적 모순 여부를 점검하고, Python으로 결측치의 발생 원인(시설 없음 vs 진짜 결측)을 구분
3. **이상치 탐지**: Isolation Forest로 이상치를 탐지하되, 제거 대신 별도 라벨(`is_outliers`)로 만들어 모델이 그 패턴 자체를 학습하도록 함
4. **노이즈 변수 제거**: VIF로 다중공선성이 높은 변수를 정리하고, Permutation Importance로 기여도가 0 이하인 변수를 추가로 제거
5. **결측치 처리 및 파생변수 생성**: 시설 유무 플래그, 면적 비율, 리모델링 경과년수 등 도메인 기반 파생변수 생성
6. **모델 튜닝**: XGBoost, LightGBM, Random Forest, Ridge, SVR을 Optuna로 각각 튜닝(과적합 방지 위주로 탐색 범위 설정)하고, 상관관계가 높은 예측값들을 고려해 최종적으로 LGBM+SVR 조합의 Voting 앙상블 구성
7. **저평가 라벨링**: Voting 모델의 예측가(expected price) 대비 실제 판매가(saleprice)가 10% 이상 낮은 매물을 저평가 매물로 정의 (276개 중 35개 추출)
8. **저평가 매물 분석**: 효과크기 검정으로 저평가/정상 매물 간 변수 차이를 확인하고, K-Prototypes로 저평가 매물을 4개 군집으로 세분화하여 유형별 특성 도출

## 사용 모델 요약

- **Random Forest**: 부트스트랩 샘플링 + 랜덤 피처 서브셋으로 트리 다양성 확보, 개별 트리 예측을 평균
- **XGBoost**: 이전 트리의 잔차를 다음 트리가 순차 학습하는 부스팅 방식
- **LightGBM**: 층 단위가 아닌 리프 단위로 분할(leaf-wise), 손실 감소가 가장 큰 리프를 계속 분할 — 속도는 빠르나 과적합 위험이 있어 `num_leaves`로 제어
- **Ridge**: L2 정규화로 다중공선성에 의한 계수 폭발을 억제
- **SVR**: epsilon-tube 안의 오차는 손실로 계산하지 않는 방식으로 과적합 완화
- **Voting 앙상블**: 서로 다른 모델의 예측 오차가 상쇄되도록 가중 평균 (최종적으로 LGBM+SVR 조합 채택, SVR 가중치 0.85로 사실상 SVR 주도)
- **Isolation Forest**: 분기 후 빠르게 고립되는 데이터를 이상치로 판단
- **K-Prototypes**: K-means에 범주형 변수를 위한 최빈값 갱신 방식을 추가한 군집 모델
- **Permutation Importance**: 변수를 무작위로 섞은 뒤 성능 하락폭으로 중요도 측정 — 이번 프로젝트에서는 노이즈 변수 제거 용도로 활용

## 결론 및 한계

Voting(LGBM+SVR) 모델은 test 데이터 기준 RMSLE 0.1457로, 부동산 가격처럼 변동성이 큰 타깃을 다루는 것치고는 준수한 예측력을 보였습니다. 다만 estimator 간 예측값 상관관계가 매우 높아 앙상블 자체의 이득은 제한적이었습니다. 저평가 매물은 개별 변수 하나로 뚜렷이 구분되지 않았고, K-Prototypes 분석 결과 최소 3가지 이상의 서로 다른 패턴으로 나뉘어 — "저평가"라는 라벨 하나로 묶기보다 유형별 접근이 필요함을 시사합니다. 한계로는 (1) test 276건 중 35건이라는 비교적 작은 표본이라 전체 매물 대비 일반화에 제약이 있고, (2) 실제 저평가 여부는 모델이 포착하지 못한 변수(매도자 사정, 협상력, 시점별 시장 상황 등)에 영향받을 수 있어 이번 결과는 "스펙 기반 적정가 대비 괴리"라는 제한된 정의 안에서의 저평가임을 감안해야 합니다.

## 프로젝트 구조

```
house-pricing/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── DETAILED_ANALYSIS.md      # 상세 EDA, VIF/PI 변수 제거, 모델 튜닝, 군집 분석
├── sql/
├── notebooks/
```
