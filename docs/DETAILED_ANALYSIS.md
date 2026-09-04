# Detailed Analysis

> [README.md](../README.md)의 상세 버전. EDA 세부 결과, VIF/Permutation Importance 변수 제거 근거, 모델별 튜닝 파라미터, 저평가 매물 군집 분석 결과를 담고 있음.

---

# 사용 모델 원리 상세

## Random Forest 원리

* 부트스트랩을 통해서 각 트리가 사용하는 샘플이 랜덤하게 정해짐. 여기에 추가로, 각 트리가 노드를 분할할 때마다 전체 피처가 아니라 무작위로 뽑은 일부 피처만 후보로 검토함 (max_features). 이 두 가지 무작위성(샘플+피처)으로 트리들을 서로 다르게 만든 뒤, 전 트리의 잔차를 순차적으로 학습하는 부스팅과 다르게 개별적으로 학습된 트리들의 결과를 합산(평균) 후 최종 예측값을 출력.

## XGBoost 모델 원리

* 개별적으로 학습된 트리들을 합산하여 최종 예측값을 출력하는 RF와 다르게, 약하게 학습한 트리가 내놓은 잔차(의 근사값)를 다음 트리가 학습하고, 이 과정을 순차적으로 반복해서 최종 예측값을 뱉는 형태.
* 최종 예측값의 형태는 실제 값들의 평균에 학습률 × 각 트리의 잔차(근사값)가 합해진 형태

## LGBM 모델 원리

* XGB는 한 층(level)에 있는 노드들을 (조건을 만족하는 한) 전부 분할하는 방식으로 트리를 키우는 반면, LGB는 층 개념 없이 현재 존재하는 모든 리프 중 "분할 손실 감소량이 가장 큰 리프" 하나만 골라서 그 리프만 계속 분할하고, 나머지 리프는 이득이 작으면 그대로 방치함.
* 따라서 XGB와 다르게 이득이 큰 한쪽 가지만 계속 깊게 파고들게 되고, 그 가지가 지나치게 세분화되어(리프에 속한 샘플 수가 극소수가 되어) 노이즈까지 학습할 확률이 늘어나며, 최종적으로는 과적합이 발생하기 쉬움 (num_leaves로 리프 개수를 제한해 이를 방지).

## Ridge 선형 회귀 모델 원리

* 일반 선형 모델은 다중공선성의 영향이 클수록 계수가 폭발하고, 계수 분산이 커지기 마련. 계수가 크다는 것은 입력값(피처)의 미세한 변화, 즉 훈련 데이터의 노이즈에도 예측값이 크게 흔들린다는 뜻이고, 이게 곧 과적합 상태. 릿지 회귀는 손실함수에 정규화(L2)를 걸어 계수가 지나치게 커지는 것 자체를 억제함으로써, 노이즈에 예측값이 과민하게 반응하는 과적합을 방지.

## SVR 선형 모델 원리

* 실제 값과 예측 값의 오차를 최소화하는 최적의 선을 긋는 일반 선형회귀와 다르게, 선을 감싸는 폭(epsilon)의 튜브를 그리고, 이 튜브 내부에 들어오는 점(오차)은 손실로 계산하지 않고 일부 허용하는 형태. 따라서 일반 선형회귀에 비해서 (파라미터 선택에 따라) 오차에 관대해지기 때문에 과적합이 상대적으로 적어질 수 있으나, 적당한 파라미터 튜닝(C, epsilon, gamma)이 필요.

## Voting 앙상블 모델 원리

* 서로 다른 모델(Ridge, SVR, RF, XGB, LGB 등)은 서로 다른 이유로, 서로 다른 데이터포인트에서 틀리는 경향이 있음. 한 모델이 특정 지점에서 크게 틀려도 다른 모델은 그 지점에서 비교적 맞을 수 있고, 여러 모델의 예측값을 (가중) 평균 내면 그 오차들이 서로 상쇄됨. estimator 모델들의 예측값에 서로 다른 가중치를 두어 최종 예측값을 만드는 앙상블 방식.

## Kprototype (K-means 변형 군집 모델)

* K-means는 임의로 초기 중심점(centroid)을 몇 개 정한 뒤, 각 점을 가장 가까운 중심점에 배정해 군집을 형성하고, 그 군집의 평균으로 중심점을 다시 계산하는 과정을 반복함 (임의로 고르는 단계는 최초 초기화뿐). 이 방식은 투입 변수가 연속형이어야 한다는 한계가 있는데, K-prototype은 여기에 범주형 변수를 위한 최빈값(mode) 개념을 추가하여, 연속형은 평균으로 범주형은 최빈값으로 중심을 갱신하는 방식으로 범주형 변수도 투입 가능하도록 설계.

## Isolation Forest (이상치 탐지 모델)

* 트리는 특정 변수 값에 따라 분기를 시도하는데, 이상치 탐지 모델은 분기 후 데이터가 얼마나 빨리 고립되는지를 판단하여, 빠르게 고립되는 데이터를 이상치로 판단. 정상치일수록 주위 데이터와 비슷하기 때문에 고립까지 분기가 여러 번 필요해짐(고립이 느려짐)을 근거로 함.

## permutation_importance (변수 중요도 확인 알고리즘)의 원리

* 특정 변수의 값을 행끼리 무작위로 섞은(permute) 뒤, 모델 성능이 얼마나 나빠지는지를 측정해서 그 변수의 중요도를 매기는 방식. 섞은 뒤 성능 하락 폭이 클수록 그 변수가 예측에 중요했다는 의미.
* SHAP은 모델 내부(트리 분기 구조)를 그대로 신뢰하고 각 예측에 대한 변수의 기여도를 계산하는 반면, permutation_importance는 모델을 블랙박스로 두고 실제 검증 데이터에서의 성능 변화를 직접 측정한다는 점에서 차이가 존재. 따라서 모델이 특정 변수에 과적합되어 있어도 SHAP은 이를 그대로 "중요하다"고 보여줄 수 있지만, permutation_importance는 실제 예측 능력에 기반하므로 상대적으로 더 엄밀한 검증 수단으로 여겨짐.
* 다만 변수 개수 × 반복 횟수만큼 검증 데이터에 대한 재예측을 반복해야 하므로 SHAP(트리 구조를 한 번 순회하는 방식)보다 계산 비용이 있는 편.
* **이번 학습에서는 노이즈가 되는 변수 제거용으로 활용**

# 세부적인 흐름

📌 train, test 데이터 분리

* 2003년 이후 지어진 집 매물들이 전체 1460개 중 276개 (전체 대비 약 19%). train 학습 데이터는 1,184개, test 평가 데이터는 2003년 이후 지어진 매물 위주(276개)

📌 데이터 품질 확인 (BigQuery)

* 지하실이 없는데 지하실 퀄리티 등급이 새겨져 있는가? → 없음
* 지하실 미완성 공간이 지하실 전체 면적보다 큰 경우가 있는가? → 지하실 공간은 있지만 전체 미완성인 매물 데이터가 349개
* 지하실이 없는데 지하실 욕실이 있는 데이터가 있는가? → 없음
* 차고가 없는데 주차 가능한 차 개수가 적혀있는 데이터가 있는가? → 없음
* 차고가 없는데 차고 관련 등급이 새겨져 있는가? → 없음
* 벽난로가 없는데 벽난로 관련 등급이 새겨져 있는가? → 없음
* 수영장이 없는데 수영장 퀄리티 등급이 새겨져 있는가? → 없음
* 1층 면적 + 2층 면적 + 미완성 면적보다 땅 면적이 작거나 같은 데이터가 있는가? → 없음
* 집이 지어진 날짜보다 리모델링 날짜가 더 빠른 경우가 있는가? → 없음

📌 결측치 확인 (Python)

* bsmtqual 37개, 지하실 품질 등급 → 지하실이 존재하지 않아 생긴 결측치
* bsmtfintype1 37개, 지하실 완성 공간의 등급(1번 구역) → 지하실이 존재하지 않아 생긴 결측치
* bsmtfintype2 38개, 지하실 완성 공간의 등급(2번 구역) → 지하실이 존재하지 않아 생긴 결측치
* fireplacequ 594개, 벽난로 품질 등급 → 벽난로가 존재하지 않아 생긴 결측치
* poolqc 1178개, 수영장 품질 등급 → 수영장이 존재하지 않아 생긴 결측치
* garagefinish 78개, 차고 내부 마감 상태(마감/부분마감/미마감) → 차고가 없어서 생긴 결측치
* garagequal 78개, 차고 품질 등급 → 차고가 없어서 생긴 결측치
* garagetype 78개, 차고 타입 → 차고가 없어서 생긴 결측치
* lotfrontage 251개 (부지가 도로에 접한 길이) → 의미 불명
* masvnrarea 4개 → 의미 불명
* alley 1110개 (골목길 접근 유형) → 골목길이 없음을 의미한다고 가정
* masvnrtype 772개 (벽돌/석재 장식(veneer)의 종류) → 장식이 없음을 의미한다고 가정
* miscfeature 1130개 (기타 특수 시설) → 기타 시설이 없음을 의미한다고 가정
* fence 904개 (울타리 품질 등급) → 울타리가 없음을 의미한다고 가정

📌 이상치 확인

* 순서형 범주(ordinal) 변수를 제외한 단순 수치형 변수 시각화 결과, 대다수 오른쪽으로 꼬리가 긴 분포. 즉, 극단치로 인해 평균이 당겨진 형태. **해당 변수들은 노이즈 변수 제거 이후 로그 변환으로 이상치를 완화 고려**
* Isolation Forest(트리 개수: 200, contamination: 0.05) 결과: 이상치를 개별적으로 추출해서 봤을 때, 변수들 간의 정상적인 상관관계는 유지되는 편이다. 예를 들어, overallqual(전체 품질)이 증가할수록 totalbsmtsf(전체 지하실 크기), bsmtqual(지하실 품질)이 증가하는 것처럼 **이상치가 논리적으로 모순되는 경우는 없었다.** 다만 그 크기(scale)가 극단적이거나(초대형 매물, 초고가 매물) 혹은 **가격 분포의 양 끝(초저가/초고가)**에 위치해서 Isolation Forest 입장에서 이상치로 판단한 것.
* Isolation Forest 이상치 vs 정상 데이터 비교 요약:
1. 전반적으로 이상치 데이터의 평균이 큰 경우는 이상치 데이터의 극단치가 평균을 끌어올렸을 수도 있음
2. grlivarea(지상 거실 면적) → 이상치 쪽이 전반적으로 더 넓음 (이상치 평균 2133 sqft vs 정상 평균 1622 sqft)
3. totrmsabvgrd(방 개수) → 이상치 쪽이 더 많음 (이상치 평균 8.15개 vs 정상 평균 6.6개)
4. lotarea(부지 면적) → 오히려 정상 쪽이 더 큼(예상과 반대 방향) (이상치 평균 17,131 sqft vs 정상 평균 48,970 sqft) → 이상치가 "작은 부지에 방/거실면적만 많이 몰린 구조"일 가능성
5. overallqual 대비 saleprice 불일치 사례 존재 → 같은 overallqual=7 등급인데 이상치(236,000)가 정상(188,775)보다 saleprice가 높음 → 단일 변수가 아니라 변수 간 "비율/조합"이 어긋난 게 이상치로 잡힌 것으로 보임
6. wooddecksf(목재 데크) → 정상 쪽이 더 큼(131 vs 205) → 이상치가 일관되게 "크다/작다" 방향이 아니라 조합 문제
7. 결론: **이상치 라벨을 그대로 모델 학습에 사용 (이상치 패턴을 학습)**

📌 노이즈 변수 제거 과정

**다중공선성 확인 결과**

* VIF 10점 이상: 1stflrsf(inf), 2ndflrsf(inf), lowqualfinsf(inf), grlivarea(inf), totrmsabvgrd(86.61), overallqual(40.99), garagecars(32.02), bedroomabvgr(28.90), garagearea(28.28), totalbsmtsf(27.52), kitchenabvgr(21.20), overallcond(19.18), fullbath(18.12)
* VIF 10점 미만: bsmtunfsf(5.61), bsmtfullbath(3.32), halfbath(2.84), fireplaces(2.77), lotarea(2.33), wooddecksf(1.77), openporchsf(1.59), enclosedporch(1.28), bsmthalfbath(1.23), screenporch(1.18), poolarea(1.05), 3ssnporch(1.04), miscval(1.03)
* 삭제 변수 목록:
  * garagecars (차고 수용 차량 수) — garagearea(차고 면적)로 대체
  * bedroomabvgr (지상 침실 수) — totrmsabvgrd (지상 전체 방 수)로 대체
  * 1stflrsf + 2ndflrsf + lowqualfinsf — grlivarea (지상 거실 면적 합계)로 대체
  * bsmtunfsf + bsmthalfbath + bsmtfullbath — totalbsmtsf (지하실 전체 면적)로 대체
* 결과: 일부 변수 삭제 이후 모든 변수의 공선성 계수가 5 이하

**permutation importance 결과**

* 제거 변수(permutation importance 평균 기준 0 이하): heating, poolqc, roofmatl, condition2, utilities, miscfeature, alley, 3ssnporch, fence, halfbath, mszoning, heatingqc, electrical, screenporch, exterior2nd, masvnrarea, exterior1st

📌 결측치 처리

* lotfrontage, masvnrtype, garagetype, garagefinish, garagequal 결측치 처리 과정: **masvnrtype, garagetype, garagefinish, garagequal은 실제로 대상이 존재하지 않아 발생한 결측치이므로 모델이 알아서 결측치를 학습하도록 방치**. 다만, **lotfrontage는 동네별로 다를 수 있으므로, 동네별 중간값으로 대체**

📌 파생변수 생성

```python
# openporch 존재여부
train['has_openporch'] = (train['openporchsf'] > 0).astype(int)
test['has_openporch'] = (test['openporchsf'] > 0).astype(int)

# enclosedporch 존재여부
train['has_enclosedporch'] = (train['enclosedporch'] > 0).astype(int)
test['has_enclosedporch'] = (test['enclosedporch'] > 0).astype(int)

# wooddeck 존재여부
train['has_wooddeck'] = (train['wooddecksf'] > 0).astype(int)
test['has_wooddeck'] = (test['wooddecksf'] > 0).astype(int)

# garage(차고) 존재여부
train['has_garage'] = (train['garagearea'] > 0).astype(int)
test['has_garage'] = (test['garagearea'] > 0).astype(int)

# pool(수영장) 존재여부
train['has_pool'] = (train['poolarea'] > 0).astype(int)
test['has_pool'] = (test['poolarea'] > 0).astype(int)

# kitchen(주방) 존재여부
train['has_kitchen'] = (train['kitchenabvgr'] > 0).astype(int)
test['has_kitchen'] = (test['kitchenabvgr'] > 0).astype(int)

# fireplaces(벽난로) 존재여부
train['has_fireplaces'] = (train['fireplaces'] > 0).astype(int)
test['has_fireplaces'] = (test['fireplaces'] > 0).astype(int)

# 이상치 여부 (주의: outlier 라벨링에 saleprice가 투입되었으므로 데이터 누수.
# 저평가 매물 탐지가 아닌 saleprice 예측이 목적이라면 이 파생변수는 사용 불가)
train['is_outliers'] = labels
test['is_outliers'] = labels_test

# 몇 년 만의 리모델링이 되었는가 (변수명과 실제 의미가 다름, 생성 과정에서 생긴 네이밍 오류)
train['year_since_remodeled'] = (train['yearremodadd'] - train['yearbuilt'])
test['year_since_remodeled'] = (test['yearremodadd'] - test['yearbuilt'])

# 전체 지상 거주면적 대비 차고 크기 비율
train['garagearea_ratio_on_grlivarea'] = train['garagearea'] / train['grlivarea']
test['garagearea_ratio_on_grlivarea'] = test['garagearea'] / test['grlivarea']

# 전체 지상 거주면적 대비 지하실 크기 비율
train['totalbsmtsf_ratio_on_grlivarea'] = train['totalbsmtsf'] / train['grlivarea']
test['totalbsmtsf_ratio_on_grlivarea'] = test['totalbsmtsf'] / test['grlivarea']

# 지상 거주면적과 지하실 크기가 같은가
train['bsmt_grlivarea_same_size'] = (train['totalbsmtsf_ratio_on_grlivarea'] == 1).astype(int)
test['bsmt_grlivarea_same_size'] = (test['totalbsmtsf_ratio_on_grlivarea'] == 1).astype(int)
```

📌 estimator 튜닝 및 저평가 라벨링을 위한 최종 voting 모델 형성

**XGB**

* 탐색 트리 개수 300~2000개 (early_stopping 적용으로 과적합 완화), 트리 최대 깊이 3~6, 학습률 최대 0.1, 행/변수 샘플링 최대 90%, L1/L2 정규화 1e-8~1.0, 자식노드 최소 샘플 1~10개, 분할 최소 손실 감소량 0.1~4

```python
params = {
    "n_estimators"      : trial.suggest_int("n_estimators", 300, 2000, step=100),
    "max_depth"         : trial.suggest_int("max_depth", 3, 6),
    "learning_rate"     : trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
    "subsample"         : trial.suggest_float("subsample", 0.6, 0.9),
    "colsample_bytree"  : trial.suggest_float("colsample_bytree", 0.6, 0.9),
    "colsample_bylevel" : trial.suggest_float("colsample_bylevel", 0.6, 0.9),
    "reg_alpha"         : trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
    "reg_lambda"        : trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
    "min_child_weight"  : trial.suggest_int("min_child_weight", 1, 10),
    "gamma"             : trial.suggest_float("gamma", 0.1, 4),
}
```

**LGBM**

* 학습 트리 하나당 최대 리프 노드 개수 15~63개 (과적합 방지 목적으로 2^max_depth개 이하를 최대로), 나머지는 XGB와 거의 동일

```python
params = {
    "n_estimators"      : trial.suggest_int("n_estimators", 300, 2000, step=100),
    "max_depth"         : trial.suggest_int("max_depth", 3, 6),
    "learning_rate"     : trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
    "num_leaves"        : trial.suggest_int("num_leaves", 15, 63),
    "subsample"         : trial.suggest_float("subsample", 0.6, 0.9),
    "colsample_bytree"  : trial.suggest_float("colsample_bytree", 0.6, 0.9),
    "reg_alpha"         : trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
    "reg_lambda"        : trial.suggest_float("reg_lambda", 1e-3, 1.0, log=True),
    "min_child_samples" : trial.suggest_int("min_child_samples", 20, 100),
}
```

**Random Forest**

* 랜덤 포레스트는 그 원리상 과적합 가능성이 높지 않은 모델이므로 각 트리 학습마다 적용되는 변수 비율을 하향 조정에 신경씀. 탐색 트리 수 300~1000개, 트리 깊이 5~15, 분할 최소 노드 샘플 5~30, 리프 노드 최소 샘플 3~15, 분할 시 피처 후보 비율 0.3~0.7

```python
params = {
    "n_estimators"      : trial.suggest_int("n_estimators", 300, 1000),
    "max_depth"         : trial.suggest_int("max_depth", 5, 15),
    "min_samples_split" : trial.suggest_int("min_samples_split", 5, 30),
    "min_samples_leaf"  : trial.suggest_int("min_samples_leaf", 3, 15),
    "max_features"      : trial.suggest_float("max_features", 0.3, 0.7),
}
```

**Ridge 선형 모델**

* 정규화 강도(alpha) 1~100 사이에서 탐색

```python
params = {
    "alpha"  : trial.suggest_float("alpha", 1.0, 100, log=True),
    "solver" : trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr"]),
}
```

**SVR**

* C 0.01~10 (패널티 최대를 10으로 하향, 클수록 과적합 위험), 튜브 크기(epsilon) 0.01~1, gamma 0.0001~0.1 (RBF 커널일 때만 유효)

```python
params = {
    "C"       : trial.suggest_float("C", 1e-2, 10, log=True),
    "epsilon" : trial.suggest_float("epsilon", 1e-2, 1.0, log=True),
    "kernel"  : trial.suggest_categorical("kernel", ["rbf", "linear"]),
    "gamma"   : trial.suggest_float("gamma", 1e-4, 0.1, log=True),
}
```

**RMSLE 결과 비교**

* xgb: Best RMSLE 0.1693 → 4등
* lgb: Best RMSLE 0.1607 → 2등
* rf: Best RMSLE 0.1662 → 3등
* ridge: Best RMSLE 0.1759 → 5등
* svr: Best RMSLE 0.1458 → 1등
* 다만 결과에서 확인 가능하듯 각 estimator별 성능 차이가 크지 않으며, 실제로 각 모델이 예측한 값들의 상관관계, 즉 선형관계가 크다. 문제는 estimator 조합별 상관관계가 모두 0.9 이상임에 따라, **모든 모델을 보팅 estimator로 넣어봤자 성능 개선이 크지 않거나, 오히려 RMSLE 기준 1등인 SVR 모델보다 성능이 낮은 다른 모델들에 의해 성능이 깎일 수 있다.**
* 실제 확인 결과, LGB, SVR만 estimator로 사용할 경우 RMSLE = 0.1457로 SVR보다 미세하게 낮아진다. 반면 RF를 estimator로 추가할 경우 RMSLE = 0.1458로 SVR과 동일해지며, 결국 우려한 대로 매우 미세하지만 **SVR보다 성능이 낮은 estimator를 2개 이상 추가할 경우 앙상블 모델 성능이 더 떨어지는 경향이 있었다 (무엇보다도 voting weights가 SVR에 쏠려 있음).**

**최종 voting 모델 성능**

* estimators: LGB, SVR
* voting_weight: {'w_lgb': 0.03650210976607552, 'w_svr': 0.8545969695175273} (보팅 모델의 최종 예측값은 SVR 예측값에 영향을 매우 크게 받는다. 따라서 사실상 SVR 모델 단독 활용과 결과가 차이가 없다.)
* 최종 RMSLE: 0.1457 (**평균적으로 예측이 실제값 대비 약 14.57% 정도 벗어남**)

📌 저평가 라벨링

* Voting 모델로 test 데이터의 예측 집 가격(expected price)을 산출한 이후, 예측가 대비 10% 저렴하게 팔린 매물을 별도 추출 (276개 매물 중 35개 추출):

```python
residual_pct = (test['saleprice'] - test['expected_price']) / test['expected_price']
test['undervalued_house'] = (residual_pct < -0.1).astype(int)
```

📌 저평가 매물 EDA

* undervalued_house == 0(정상 매물)와 undervalued_house == 1(저평가)를 시각화로 비교했을 때 연속형 변수 간 큰 차이가 보이지 않아 별도 통계 검정을 진행했다.

**평균 차이 효과크기 검정 결과**

* lotfrontage(도로에 접한 부지의 폭)는 정상 매물이 전반적으로 좀 더 큰 편 (0.3375)
* lotarea(부지 전체 면적)는 정상 매물이 전반적으로 약간 더 큰 편 (0.1805)
* **totalbsmtsf(지하실 총 면적)는 저평가 매물이 약간 더 큰 편 (-0.1463)**
* grlivarea(지상 총 거주 면적)는 차이가 없다고 봐도 무방 (0.0177)
* wooddecksf(목재 데크 면적)는 차이가 없다고 봐도 무방 (-0.0062)
* openporchsf(개방형 현관 면적)는 정상 매물이 약간 더 큰 편 (0.1069)
* enclosedporch(밀폐형 현관 면적)는 정상 매물이 약간 더 큰 편 (0.0686)
* **poolarea(수영장 면적)는 저평가 매물이 더 큰 편 (-0.4785)**
* garagearea(차고 면적)는 정상 매물이 더 큰 편 (0.3943)
* **fullbath(전체 화장실 개수)는 저평가 매물이 약간 더 많은 편 (-0.1721)**
* kitchenabvgr(부엌 개수)는 정상 매물이 확연히 더 많은 편 (2.7903)
* totrmsabvgrd(지상층 전체 방 개수)는 차이가 없다고 봐도 무방 (-0.0161)
* fireplaces(벽난로 개수)는 차이가 없다고 봐도 무방 (0.0352)
* overallqual(전체 자재/마감 품질 등급)은 차이가 없다고 봐도 무방 (0.0397)
* exterqual(외장재 품질 등급)은 저평가 매물이 약간 더 높은 편 (-0.0804)
* bsmtqual(지하실 높이/품질 등급)은 차이가 없다고 봐도 무방 (0.0655)
* bsmtfintype1(지하실 마감 타입 1)은 정상 매물이 약간 더 높은 편 (0.1334)
* bsmtfintype2(지하실 마감 타입 2)는 정상 매물이 약간 더 높은 편 (0.0686)
* kitchenqual(부엌 품질 등급)은 정상 매물이 약간 더 높은 편 (0.0780)
* fireplacequ(벽난로 품질 등급)은 정상 매물이 약간 더 높은 편 (0.0713)
* garagefinish(차고 내부 마감 상태)는 정상 매물이 더 높은 편 (0.2479)
* garagequal(차고 품질 등급)은 정상 매물이 더 높은 편 (0.2001)

**저평가 매물 동네 분포**

* 총 35개 매물 중: Blmngtn 5개, CollgCr 8개, Edwards 6개, Gilbert 5개, Mitchel 1개, NridgHt 5개, Somerst 4개, Timber 1개

**저평가 매물 Kprototype 군집 결과 (4개 클러스터별 특성 요약)**

* **클러스터 0 (23건, 66%): 중산층 동네(Gilbert/CollgCr/Blmngtn 등)의 표준적인 중형 단독주택 — 품질(qual=7)도 준수, 가장 전형적인 저평가 유형**
  매물 번호: [26, 41, 64, 65, 70, 74, 77, 83, 86, 89, 91, 96, 108, 126, 131, 132, 136, 153, 178, 190, 197, 200, 226]
* **클러스터 1 (5건): 좁은 부지 + 2층 타운하우스, Edwards/Somerst 지역. 지하실 미완성·벽난로 없음 등 편의시설은 부족하나 방 개수는 많음**
  매물 번호: [21, 121, 122, 123, 124]
* **클러스터 2 (1건, 이상치성 단일 케이스): Mitchel 동네. 부지는 넓은데(17,217sqft) 건물은 작고 저품질(qual=5), 차고 없음. 나머지 그룹과 뚜렷이 이질적이며, 일반화보다는 개별 케이스로 취급 필요**
  매물 번호: [53]
* **클러스터 3 (6건): NridgHt 등 고급 동네의 대형 최고급 매물. qual=9, 등급 전부 Ex 수준 — 절대 스펙 최상급인데도 저평가된 특이 케이스**
  매물 번호: [103, 179, 230, 232, 273, 275]

---

# 결론

* Voting(LGBM+SVR) 모델은 test 데이터 기준 RMSLE 0.1457(약 14.57%의 상대오차)로, 부동산 가격처럼 변동성이 큰 타깃을 다루는 것치고는 준수한 예측력을 보였다. 다만 estimator 간 예측값 상관관계가 0.9 이상으로 매우 높아, 여러 모델을 섞는 것 자체의 이득은 크지 않았고 사실상 SVR 단독 성능에 수렴했다.
* 이 예측가를 기준으로 정의한 저평가 매물(예측가 대비 10% 이상 저렴하게 팔린 276개 중 35개)은, 개별 변수만 놓고 보면 정상 매물과 뚜렷한 차이가 크지 않았다. 다만 효과크기 검정 결과 **poolarea, fullbath, totalbsmtsf, exterqual**은 저평가 매물 쪽이 약간 더 크거나 높았고, 반대로 **garagearea, garagefinish, garagequal, kitchenabvgr, lotfrontage/lotarea**는 정상 매물 쪽이 더 크거나 높은 경향을 보였다. 즉 저평가는 한두 개의 강한 신호보다, **차고·부지 관련 스펙은 다소 아쉽지만 그 외 실내 요소는 준수한** 매물에서 상대적으로 더 자주 나타났다.
* K-Prototypes로 35개 저평가 매물을 세분화한 결과, 저평가 유형은 단일하지 않고 최소 3가지 이상의 뚜렷한 패턴으로 나뉘었다: (1) 중산층 동네의 표준적인 중형 단독주택(가장 많은 비중), (2) 좁은 부지의 타운하우스형 매물, (3) 절대 스펙이 최상급인데도 저평가된 고급 매물. 이는 "저평가 매물"이라는 라벨 하나로 압축하는 것 보다, **유형별로 다른 원인과 접근이 필요할 수 있음을 시사**한다.
* 한계점: (1) 모델 학습에 쓰이지 않은 test 276건 중 35건이라는 비교적 작은 표본을 기준으로 분석했기 때문에, 전체 매물 대비 저평가 비율이나 패턴을 일반화하기엔 표본이 제한적이다. (2) 실제 저평가 여부는 모델이 포착하지 못한 변수(매도자의 사정, 협상력, 시점별 시장 상황 등)에 영향을 받을 수 있어, 이번 결과는 "스펙 기반 적정가 대비 괴리"라는 제한된 정의 안에서의 저평가임을 감안해야 한다.
