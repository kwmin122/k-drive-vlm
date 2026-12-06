---
language: ko
license: cc-by-sa-4.0
task_categories: [visual-question-answering]
tags: [korean, driving, traffic-rules, vlm]
---

# K-Drive QA: 한국 도로 판단형 VQA

한국 도로 사진을 보고 교통 규칙에 맞게 판단하는 한국어 질문·답변 데이터셋입니다.
예: "지금 좌회전해도 되나요?" → "불가합니다. 녹색 신호지만 좌회전 화살표가 없어 좌회전할 수 없습니다."
단순히 사물을 맞히는 판별 문제가 아니라, 신호·표지를 인식한 뒤 규칙을 적용하는 2단계 판단을 묻습니다.

| split | 문항 수 |
|---|---|
| train | 3,168 |
| valid | 578 |
| test | 715 |

## 문항 유형 (`qtype`)
- `light_state`: 차량 신호등이 어떤 색인지
- `go_straight`, `turn_left`, `turn_right`: 지금 신호에서 직진·좌회전·우회전할 수 있는지(적색 신호 우회전은 일시정지)
- `speed_limit`: 제한속도 숫자
- `speed_judge`: 주어진 주행 속도를 줄여야 하는지
- `height_judge`: 주어진 차량 높이로 높이제한 아래를 통과할 수 있는지
- `sign_rule`: 표지 의미(금지·양보·주의 등)

모든 답은 `판정. 근거` 형식입니다. `key` 필드에 정답 판정(가능/불가, 예/아니오, 숫자, 색)이 들어 있어 자동 채점할 수 있습니다.

## 이미지 출처와 라이선스
- **Mapillary** (`source: mapillary`): CC BY-SA 4.0. 긴 변 896px로 줄여 `images/mapillary/`에 넣었습니다. 각 행에 촬영자(`credit`)와 원본 링크(`source_url`)가 있습니다.
- **AI Hub 「신호등-도로표지판 인지 영상(수도권)」** (`source: aihub`): 출처는 한국지능정보사회진흥원(NIA) AI Hub(https://aihub.or.kr, dataSetSn=188)입니다. 원본 이미지는 이용약관상 재배포할 수 없어 **이미지는 넣지 않았습니다**. `aihub_pack`(`sample` = 샘플 데이터, `c_validation_1280_720_daylight_3` = Validation 원천)과 `aihub_file`(원본 파일명)로 AI Hub에서 직접 받아 매칭하세요.
  - QA 텍스트는 AI Hub 라벨(신호등 점등 속성, 표지판 숫자)을 규칙 템플릿으로 변환해 만든 2차 저작물입니다.

## 분할
같은 주행 장면이 train과 test에 섞이지 않도록 그룹 단위로 나눴습니다(AI Hub는 100프레임 블록, Mapillary는 sequence). (문항 유형, 정답)별 비율도 맞췄습니다.
