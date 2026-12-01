import joblib
import pandas as pd

MODEL_PATH = "model.joblib"
RICE_BOWL_KCAL = 300.0
EXTRA_RUNNING_KCAL_PER_MIN = 8.0


def load_model():
    return joblib.load(MODEL_PATH)


def get_user_input():
    print("\n[사용자 정보 및 운동 조건 입력]")
    gender = input("성별 (예: male 또는 female): ").strip()
    age = float(input("나이 (세): "))
    height = float(input("키 (cm): "))
    weight = float(input("몸무게 (kg): "))
    duration = float(input("운동 시간 (분): "))
    heart_rate = float(input("평균 심박수 (bpm): "))

    return pd.DataFrame([{
        "Gender": gender,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Duration": duration,
        "Heart_Rate": heart_rate,
    }])


# [기능 A] 신체 정보와 운동 시간·강도를 입력받아 예상 소모 칼로리 계산
def feature_a_predict_calories(model):
    user_df = get_user_input()
    pred_kcal = max(0.0, float(model.predict(user_df)[0]))
    print(f"\n👉 [기능 A 결과] 예상 소모 칼로리는 약 {pred_kcal:.1f} kcal 입니다.")
    return pred_kcal


# [기능 B] 소모 칼로리를 밥 공기 수나 추가 러닝 시간(분)으로 환산
def feature_b_convert_activity(pred_kcal):
    rice_bowls = pred_kcal / RICE_BOWL_KCAL
    extra_run_min = pred_kcal / EXTRA_RUNNING_KCAL_PER_MIN
    print(f"\n👉 [기능 B 결과] {pred_kcal:.1f} kcal 환산 안내")
    print(f"   - 밥 공기 환산: 약 {rice_bowls:.2f} 공기 (1공기 {RICE_BOWL_KCAL:.0f}kcal 기준)")
    print(f"   - 추가 러닝 환산: 약 {extra_run_min:.1f} 분 (분당 {EXTRA_RUNNING_KCAL_PER_MIN:.0f}kcal 기준)")


# [기능 C] 목표 감량 칼로리 대비 달성률 진단 및 부족분 보충 운동 시간 안내
def feature_c_goal_diagnosis(pred_kcal):
    while True:
        target_kcal = float(input("\n목표 감량 칼로리를 입력하세요 (kcal, 0보다 큰 값): "))
        if target_kcal > 0:
            break
        print("0보다 큰 숫자를 입력해주세요.")

    achievement_rate = (pred_kcal / target_kcal) * 100.0
    deficit_kcal = max(0.0, target_kcal - pred_kcal)
    needed_run_min = deficit_kcal / EXTRA_RUNNING_KCAL_PER_MIN

    print(f"\n👉 [기능 C 결과] 목표 {target_kcal:.1f} kcal 대비 달성률: {achievement_rate:.1f}%")
    if deficit_kcal == 0:
        print("   - 축하합니다! 오늘 목표 감량 칼로리를 달성했습니다.")
    else:
        print(f"   - 부족 칼로리: 약 {deficit_kcal:.1f} kcal")
        print(f"   - 보충 가이드: 추가 러닝 약 {needed_run_min:.1f} 분 권장 (분당 {EXTRA_RUNNING_KCAL_PER_MIN:.0f}kcal 기준)")


def main():
    model = load_model()
    last_pred_kcal = None

    while True:
        print("\n=== 운동 소모 칼로리 예측 및 루틴 가이드 ===")
        print("1. 기능 A: 예상 소모 칼로리 계산")
        print("2. 기능 B: 음식(밥 공기)·추가 러닝 시간 환산")
        print("3. 기능 C: 목표 감량 칼로리 달성률 진단 및 보충 운동 추천")
        print("0. 종료")

        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            last_pred_kcal = feature_a_predict_calories(model)
        elif choice == "2":
            if last_pred_kcal is None:
                print("먼저 기능 A를 실행해 예상 소모 칼로리를 계산합니다.")
                last_pred_kcal = feature_a_predict_calories(model)
            feature_b_convert_activity(last_pred_kcal)
        elif choice == "3":
            if last_pred_kcal is None:
                print("먼저 기능 A를 실행해 예상 소모 칼로리를 계산합니다.")
                last_pred_kcal = feature_a_predict_calories(model)
            feature_c_goal_diagnosis(last_pred_kcal)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력해주세요.")


if __name__ == "__main__":
    main()