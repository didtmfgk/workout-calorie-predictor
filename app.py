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


def main():
    model = load_model()

    while True:
        print("\n=== 운동 소모 칼로리 예측 및 루틴 가이드 ===")
        print("1. 기능 A:예상 소모 칼로리 계산")
        print("0. 종료")

        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            feature_a_predict_calories(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 번호를 입력해주세요.")


if __name__ == "__main__":
    main()