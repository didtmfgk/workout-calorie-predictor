import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. 데이터 불러오기 (내려받은 CSV 파일명과 컬럼명에 맞게 수정)
DATA_PATH = os.path.join("data", "calories.csv")
df = pd.read_csv(DATA_PATH)

TARGET_COL = "Calories"
NUMERIC_COLS = ["Age", "Height", "Weight", "Duration", "Heart_Rate"]
CATEGORICAL_COLS = ["Gender"]

df = df[NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COL]].dropna()

X = df[NUMERIC_COLS + CATEGORICAL_COLS]
y = df[TARGET_COL]

# 2. 학습/테스트 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. 전처리 파이프라인 구성
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ]
)

# 4. 여러 알고리즘 비교
candidates = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
}

print("=== 알고리즘별 성능 비교 ===")
for name, model in candidates.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print(f"{name:18s} | R2: {r2:.4f} | MAE: {mae:.2f} kcal")

# 5. 하이퍼파라미터 튜닝
rf_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestRegressor(random_state=42)),
])

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5],
}

grid = GridSearchCV(rf_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
best_preds = best_model.predict(X_test)
best_r2 = r2_score(y_test, best_preds)
best_mae = mean_absolute_error(y_test, best_preds)

print("\n=== 튜닝 후 최종 모델 성능 ===")
print("최적 파라미터:", grid.best_params_)
print(f"최종 R2 Score: {best_r2:.4f} (약 {best_r2 * 100:.1f}%)")
print(f"최종 MAE: {best_mae:.2f} kcal")

# 6. 모델 저장
joblib.dump(best_model, "model.joblib")
print("\n'model.joblib' 파일로 저장 완료!")