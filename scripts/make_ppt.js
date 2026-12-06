// 발표 PPT 생성: NODE_PATH=~/.cache/pptgen/node_modules node scripts/make_ppt.js
// 수치는 docs/RESULTS.md(= scripts/compare_evals.py 출력)와 같다.
const pptxgen = require("pptxgenjs");
const path = require("path");
const ROOT = path.resolve(__dirname, "..");
const A = (f) => path.join(ROOT, "outputs/ppt_assets", f);

const C = { dark: "1F2329", ink: "22262C", mute: "6B7280", line: "E3E6EA", tint: "F3F5F7",
  amber: "F2A900", green: "2BA160", red: "D9483B", blue: "4A6FA5", gray: "A0A4AB" };
const F = "Malgun Gothic";
const NIA = "출처: 한국지능정보사회진흥원(NIA) AI Hub 「신호등-도로표지판 인지 영상(수도권)」";

// 대조 실험(같은 3,000 iter) — 평가 후 채움
const ABL = {
  cols: ["LoRA v2", "v3 데이터\n+ 언어 LoRA", "v3 데이터\n+ 비전 LoRA"],
  rows: [
    ["전체 (715)", "77%", "76%", "?"],
    ["깨끗한 부분집합 (565)", "77%", "79%", "?"],
    ["신호등: 화살표 포함 (29)", "0%", "34%", "?"],
    ["좌회전 정답=가능 (29)", "0%", "7%", "?"],
    ["좌회전 정답=불가 (40)", "100%", "100%", "?"],
    ["sign_rule (36)", "72%", "72%", "?"],
  ],
  take: ["?"],
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "K-Drive VLM";

function title(s, t, sub) {
  s.addText(t, { x: 0.6, y: 0.4, w: 12.1, h: 0.8, fontFace: F, fontSize: 32, bold: true, color: C.ink, margin: 0 });
  if (sub) s.addText(sub, { x: 0.6, y: 1.15, w: 12.1, h: 0.4, fontFace: F, fontSize: 15, color: C.mute, margin: 0 });
}
function credit(s, txt = NIA, dark = false) {
  s.addText(txt, { x: 0.6, y: 7.05, w: 12.1, h: 0.3, fontFace: F, fontSize: 9, color: dark ? "9AA0A6" : C.mute, align: "right", margin: 0 });
}
function num(s, n, x, y, col = C.amber) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color: col } });
  s.addText(String(n), { x, y, w: 0.5, h: 0.5, fontFace: F, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
}
function card(s, x, y, w, h, head, body, col = C.amber, n) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.tint }, rectRadius: 0.08, line: { color: C.line, width: 0.75 } });
  if (n !== undefined) num(s, n, x + 0.25, y + 0.25, col);
  const tx = n !== undefined ? x + 0.9 : x + 0.25;
  s.addText(head, { x: tx, y: y + 0.22, w: w - (tx - x) - 0.2, h: 0.55, fontFace: F, fontSize: 17, bold: true, color: C.ink, valign: "middle", margin: 0 });
  s.addText(body, { x: x + 0.25, y: y + 0.9, w: w - 0.5, h: h - 1.05, fontFace: F, fontSize: 13, color: C.ink, valign: "top", margin: 0, paraSpaceAfter: 4 });
}
const bullets = (arr, o = {}) => arr.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < arr.length - 1, ...o } }));

// 1. 제목
{
  const s = pres.addSlide(); s.background = { color: C.dark };
  s.addImage({ path: A("f000.jpg"), x: 6.9, y: 0, w: 6.43, h: 7.5, sizing: { type: "cover", w: 6.43, h: 7.5 } });
  s.addShape(pres.shapes.RECTANGLE, { x: 6.9, y: 0, w: 6.43, h: 7.5, fill: { color: C.dark, transparency: 55 } });
  s.addText("K-Drive VLM", { x: 0.7, y: 2.0, w: 6, h: 1.1, fontFace: F, fontSize: 54, bold: true, color: "FFFFFF", margin: 0 });
  s.addText("한국 도로 규칙을 판단하는\n경량 Vision-Language Model", { x: 0.7, y: 3.15, w: 6, h: 1.2, fontFace: F, fontSize: 24, color: C.amber, margin: 0 });
  s.addText("Qwen2.5-VL-3B (4bit) + LoRA · 직접 구축한 한국 도로 판단형 VQA 4,461문항 · 맥북 한 대(MLX)",
    { x: 0.7, y: 4.6, w: 5.8, h: 0.9, fontFace: F, fontSize: 14, color: "C9CDD2", margin: 0 });
  s.addText("시각지능 기말 프로젝트", { x: 0.7, y: 6.4, w: 5, h: 0.4, fontFace: F, fontSize: 13, color: "9AA0A6", margin: 0 });
  credit(s, NIA, true);
  s.addNotes("K-Drive VLM은 한국 도로 사진을 보고 교통 규칙에 맞게 판단하는 경량 VLM입니다. 3B 모델을 4bit로 줄여 맥북 한 대에서 LoRA로 학습했고, 학습 데이터는 AI Hub와 Mapillary 라벨로 직접 만들었습니다.");
}

// 2. 문제 정의
{
  const s = pres.addSlide();
  title(s, "문제: 보는 것과 판단하는 것은 다르다", "범용 VLM은 무엇이 보이는지는 답하지만, 한국 교통법규에 따른 판단은 못 한다");
  s.addImage({ path: A("f001.jpg"), x: 7.2, y: 1.8, w: 5.5, h: 3.25, sizing: { type: "contain", w: 5.5, h: 3.25 } });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.2, y: 5.2, w: 5.5, h: 1.6, fill: { color: C.tint }, rectRadius: 0.08, line: { color: C.line } });
  s.addText([
    { text: "Q. 지금 시속 110km로 달리고 있습니다. 속도를 줄여야 하나요?", options: { bold: true, breakLine: true } },
    { text: "zero-shot: \"…주변 차량들이 시속 110km를 유지하고 있으니…\" (판단 회피)", options: { color: C.red, breakLine: true } },
    { text: "정답: 예. 제한속도 100km/h 표지가 있어 줄여야 합니다.", options: { color: C.green } },
  ], { x: 7.4, y: 5.3, w: 5.1, h: 1.4, fontFace: F, fontSize: 12, color: C.ink, margin: 0, paraSpaceAfter: 4 });
  s.addText(bullets([
    "좌회전 가능 여부를 물으면 zero-shot은 거의 항상 \"가능\"이라고 답한다. 정답이 '불가'인 40문항은 하나도 맞히지 못했다.",
    "\"우회전하려면 먼저 주차장에 정차해야 합니다\"처럼 규칙과 무관한 답을 한다.",
    "목표: 3B 모델이 인식 → 규칙 적용의 2단계 판단을 하도록 만든다.",
    "제약: 맥북 한 대(Apple Silicon, MLX), 디스크·메모리 한계 안에서 학습한다.",
  ], { paraSpaceAfter: 14 }), { x: 0.6, y: 1.9, w: 6.2, h: 4.8, fontFace: F, fontSize: 17, color: C.ink, valign: "top", margin: 0 });
  credit(s);
  s.addNotes("zero-shot 모델은 제한속도 100 표지 앞에서 110km/h로 달린다고 해도 주변 차량 이야기를 하며 판단을 피했습니다. 좌회전도 거의 항상 가능하다고 답했습니다. 목표는 인식한 뒤 규칙을 적용하는 판단입니다.");
}

// 3. 데이터셋
{
  const s = pres.addSlide();
  title(s, "데이터셋: 라벨을 판단형 QA로 바꾸기", "답은 항상 '판정. 근거' 형식 · 8개 문항 유형 · 4,461문항");
  const steps = [
    ["출처", "AI Hub 신호등·도로표지판(수도권)\n샘플 3,070장 + Validation 2,981장\nMapillary 서울 (CC BY-SA)"],
    ["라벨 → 규칙", "신호등 점등 속성 → 직진·좌·우회전\n제한속도 + 질문 속 주행 속도\n높이제한 + 질문 속 차량 높이"],
    ["품질 관리", "신호등 bbox HSV 색 검증 (162→94)\n가장자리 잘린 박스·작은 bbox 제외\n연속 프레임 중복 억제"],
    ["그룹 분할", "주행 블록/시퀀스 단위 층화 분할\n같은 장면이 train/test에 섞이지 않음\n(유형, 정답)별 상한 200"],
  ];
  steps.forEach(([h, b], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.8, 2.85, 2.6, h, b, C.amber, i + 1);
    if (i < 3) s.addText("→", { x: x + 2.82, y: 2.8, w: 0.3, h: 0.5, fontSize: 20, color: C.mute, align: "center", margin: 0 });
  });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.dark } } });
  s.addTable([
    [hdr("split"), hdr("문항"), hdr("그룹"), hdr("AI Hub / Mapillary")],
    ["train", "3,168", "172", "2,955 / 213"],
    ["valid", "578", "15", "553 / 25"],
    ["test", "715", "72", "658 / 57"],
  ], { x: 0.6, y: 4.75, w: 6.2, colW: [1.3, 1.4, 1.2, 2.3], fontFace: F, fontSize: 13, color: C.ink, border: { type: "solid", color: C.line, pt: 0.75 }, rowH: 0.4, align: "center", valign: "middle" });
  s.addText([
    { text: "예시", options: { bold: true, breakLine: true } },
    { text: "Q. 지금 좌회전해도 되나요? (비보호 표지는 없습니다)", options: { breakLine: true } },
    { text: "A. 불가합니다. 녹색 신호지만 좌회전 화살표가 없어 좌회전할 수 없습니다.", options: { color: C.green, breakLine: true } },
    { text: "공개: QA 전체와 Mapillary 이미지. AI Hub 이미지는 약관상 제외하고 파일명만 남김.", options: { color: C.mute, fontSize: 11 } },
  ], { x: 7.2, y: 4.75, w: 5.5, h: 1.9, fontFace: F, fontSize: 13, color: C.ink, margin: 0, valign: "top", paraSpaceAfter: 6 });
  credit(s, NIA + " · Mapillary (CC BY-SA 4.0)");
  s.addNotes("AI Hub 라벨에는 신호등 점등 속성과 표지판 숫자만 있습니다. 이를 규칙 템플릿으로 판단형 질문과 답으로 바꿨습니다. 라벨 색은 bbox 내부 HSV로 다시 검증했고, 연속 프레임이 train과 test에 섞이지 않도록 주행 블록 단위로 나눴습니다.");
}

// 4. 모델·학습
{
  const s = pres.addSlide();
  title(s, "모델과 학습", "Qwen2.5-VL-3B-Instruct MLX 4bit · mlx-vlm LoRA (r16, α32, lr 1e-4, batch 1, 답변 토큰만 학습)");
  card(s, 0.6, 1.85, 3.9, 2.3, "bf16 사본으로 NaN 해결", "4bit 모델 안의 float16 텐서 1,077개가 학습 중 overflow → bf16으로 변환해 loss NaN 제거", C.blue);
  card(s, 0.6, 4.35, 3.9, 2.3, "엄격 채점", "답변에서 가장 먼저 나온 판정 표현이 정답 키와 같아야 정답. 키워드 포함 채점은 \"가능…불가\" 같은 답을 과대평가했다", C.blue);
  const vers = [
    ["v1", "샘플만 사용", "train 1,027문항, 2 epoch"],
    ["v2", "Validation 묶음 추가", "train 3,168문항, (유형, 정답)별 상한 200으로 균형"],
    ["v3", "화살표 문항 오버샘플링 + 비전 LoRA", "비전 인코더 마지막 8블록·merger에도 LoRA (33.0M 파라미터)\ngrad checkpoint 끄고 메모리 감시"],
  ];
  vers.forEach(([v, h, b], i) => {
    const y = 1.85 + i * 1.62;
    s.addShape(pres.shapes.OVAL, { x: 5.0, y: y + 0.1, w: 0.9, h: 0.9, fill: { color: i === 2 ? C.amber : C.dark } });
    s.addText(v, { x: 5.0, y: y + 0.1, w: 0.9, h: 0.9, fontFace: F, fontSize: 20, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
    s.addText(h, { x: 6.15, y: y + 0.05, w: 6.5, h: 0.45, fontFace: F, fontSize: 18, bold: true, color: C.ink, margin: 0 });
    s.addText(b, { x: 6.15, y: y + 0.52, w: 6.5, h: 0.9, fontFace: F, fontSize: 13, color: C.mute, valign: "top", margin: 0 });
  });
  s.addNotes("4bit 모델을 그대로 학습하면 float16 텐서에서 NaN이 나서 bf16 사본을 만들었습니다. 채점은 가장 먼저 나온 판정만 보는 엄격 방식입니다. v1에서 v3까지 데이터와 학습 대상을 단계적으로 바꿨습니다.");
}

// 5. 결과 전체
{
  const s = pres.addSlide();
  title(s, "결과: zero-shot 44% → LoRA v3 82%", "v2 test 715문항 · 깨끗한 부분집합 565문항 = v1 학습 장면과 겹치지 않는 문항");
  s.addChart(pres.charts.BAR, [
    { name: "전체", labels: ["zero-shot", "LoRA v1", "LoRA v2", "LoRA v3"], values: [46.4, 76.2, 76.9, 78.2] },
    { name: "깨끗한 부분집합", labels: ["zero-shot", "LoRA v1", "LoRA v2", "LoRA v3"], values: [44.2, 74.2, 77.3, 82.1] },
  ], { x: 0.5, y: 1.75, w: 7.6, h: 5.1, barDir: "col", chartColors: [C.gray, C.amber], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFontSize: 11, dataLabelFormatCode: "0.0", valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFontSize: 11, catAxisLabelFontSize: 13,
    valGridLine: { color: C.line, size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 12,
    catAxisLabelFontFace: F, legendFontFace: F, valAxisLabelColor: C.mute, catAxisLabelColor: C.ink });
  const stat = (big, small, y, col) => {
    s.addText(big, { x: 8.6, y, w: 4.2, h: 0.9, fontFace: F, fontSize: 44, bold: true, color: col, margin: 0 });
    s.addText(small, { x: 8.6, y: y + 0.9, w: 4.2, h: 0.5, fontFace: F, fontSize: 13, color: C.mute, margin: 0 });
  };
  stat("+38%p", "깨끗한 부분집합 44.2 → 82.1%", 1.9, C.amber);
  stat("26 → 96%", "turn_right (적색 신호 우회전 = 일시정지)", 3.45, C.green);
  stat("0 → 34%", "좌회전 화살표 신호 인식 (v3에서 처음)", 5.0, C.blue);
  s.addNotes("겹치는 장면을 뺀 깨끗한 부분집합에서 zero-shot 44%가 v3 82%가 됐습니다. 규칙 판단 문항이 가장 크게 올랐고, v3에서 처음으로 좌회전 화살표를 인식했습니다.");
}

// 6. 유형별
{
  const s = pres.addSlide();
  title(s, "문항 유형별 정답률", "규칙 판단(우회전·직진·속도)은 크게 오르고, 작은 숫자·표지 인식은 덜 올랐다");
  const labels = ["turn_right", "go_straight", "speed_judge", "light_state", "speed_limit", "turn_left", "sign_rule", "height_judge"];
  s.addChart(pres.charts.BAR, [
    { name: "zero-shot", labels, values: [26, 52, 42, 34, 65, 38, 36, 32] },
    { name: "LoRA v2", labels, values: [96, 90, 85, 70, 75, 58, 72, 55] },
    { name: "LoRA v3", labels, values: [95, 96, 84, 82, 71, 71, 56, 45] },
  ], { x: 0.5, y: 1.7, w: 12.3, h: 4.4, barDir: "col", chartColors: [C.gray, C.blue, C.amber], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFontSize: 10, valAxisMaxVal: 100, valAxisMinVal: 0, valAxisLabelFontSize: 11, catAxisLabelFontSize: 12,
    valGridLine: { color: C.line, size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 12,
    legendFontFace: F, valAxisLabelColor: C.mute, catAxisLabelColor: C.ink });
  s.addText(bullets([
    "speed_limit 65→75%: 896px로 줄이면 먼 표지 숫자가 뭉개져 30/50/60 같은 흔한 값으로 쏠린다.",
    "height_judge: 숫자는 맞게 읽고 크기 비교를 틀린다(\"4.5m이므로 4.9m 차량은 통과 가능\"). 문항 수가 적다(22).",
  ], { paraSpaceAfter: 6 }), { x: 0.6, y: 6.15, w: 12.1, h: 0.85, fontFace: F, fontSize: 13, color: C.ink, margin: 0, valign: "top" });
  s.addNotes("판단형 문항은 크게 올랐습니다. 반면 제한속도 숫자 읽기와 높이 비교는 덜 올랐습니다. v3에서 sign_rule이 떨어진 이유는 다음 슬라이드에서 설명합니다.");
}

// 7. 오답 분석: 화살표
{
  const s = pres.addSlide();
  title(s, "핵심 실패: 좌회전 화살표를 보지 못한다", "v2까지 화살표가 켜진 29문항은 모든 모델이 0% · turn_left 58%는 전부 \"불가\"라고 찍은 값");
  s.addText("좌회전 화살표 + 녹색", { x: 0.6, y: 1.75, w: 5.9, h: 0.35, fontFace: F, fontSize: 13, bold: true, color: C.green, margin: 0 });
  s.addImage({ path: A("arrow_yes.jpg"), x: 0.6, y: 2.12, w: 5.9, h: 0.95 });
  s.addText("녹색만 (화살표 없음)", { x: 0.6, y: 3.25, w: 5.9, h: 0.35, fontFace: F, fontSize: 13, bold: true, color: C.mute, margin: 0 });
  s.addImage({ path: A("arrow_no.jpg"), x: 0.6, y: 3.62, w: 5.9, h: 0.95 });
  s.addText("라벨 bbox로 자른 신호등. 원본 사진에서는 폭이 수십 픽셀이다.", { x: 0.6, y: 4.65, w: 5.9, h: 0.35, fontFace: F, fontSize: 11, color: C.mute, margin: 0 });
  const hyp = [
    ["해상도 부족?", "신호등만 잘라 448px로 키워도 0/25 → 기각"],
    ["라벨 오류?", "크롭을 눈으로 보면 화살표가 분명히 켜져 있다 → 기각"],
    ["원래 모델도 못 보나?", "\"화살표가 켜져 있나요?\" → 화살표 29/29 \"예\", 대조군 66/80 \"예\". 판별이 아니라 \"예\" 편향"],
  ];
  hyp.forEach(([h, b], i) => card(s, 6.9, 1.75 + i * 1.6, 5.85, 1.45, h, b, C.red, i + 1));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.25, w: 5.9, h: 1.55, fill: { color: C.dark }, rectRadius: 0.08 });
  s.addText([
    { text: "결론", options: { bold: true, color: C.amber, breakLine: true } },
    { text: "LoRA가 언어 모델에만 붙어 비전 특징은 학습 전과 같다 → v3에서 비전 인코더에도 LoRA", options: { color: "FFFFFF" } },
  ], { x: 0.85, y: 5.35, w: 5.4, h: 1.35, fontFace: F, fontSize: 14, margin: 0, valign: "middle", paraSpaceAfter: 4 });
  credit(s);
  s.addNotes("화살표가 켜진 문항은 모든 모델이 0%였습니다. 해상도, 라벨 오류, 원래 모델의 능력이라는 세 가설을 차례로 검증했습니다. 원래 모델은 화살표가 있든 없든 예라고 답하는 편향이 있었습니다. 그래서 비전 쪽 특징을 바꿔야 한다고 보고 v3에서 비전 LoRA를 붙였습니다.");
}

// 8. v3 + 대조 실험
{
  const s = pres.addSlide();
  title(s, "v3: 비전 LoRA는 무엇을 바꿨나", "같은 v3 데이터·같은 3,000 iter에서 비전 LoRA 유무만 바꾼 대조 실험");
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: C.dark } } });
  const tbl = [[hdr("지표 (문항 수)"), ...ABL.cols.map(hdr)], ...ABL.rows.map((r) => r.map((c, j) => (j === 0 ? { text: c, options: { align: "left" } } : c)))];
  s.addTable(tbl, { x: 0.6, y: 1.75, w: 7.3, colW: [2.8, 1.5, 1.5, 1.5], fontFace: F, fontSize: 13, color: C.ink,
    border: { type: "solid", color: C.line, pt: 0.75 }, rowH: 0.52, align: "center", valign: "middle" });
  s.addText(bullets(ABL.take, { paraSpaceAfter: 10 }), { x: 8.3, y: 1.75, w: 4.45, h: 5.0, fontFace: F, fontSize: 14, color: C.ink, margin: 0, valign: "top" });
  s.addNotes("화살표 오버샘플링만으로도 화살표 인식이 생겼는지, 비전 LoRA가 따로 기여했는지를 나누기 위해 같은 데이터로 언어 LoRA만 학습한 모델과 비교했습니다.");
}

// 9. 문제와 해결
{
  const s = pres.addSlide();
  title(s, "문제와 해결", "전체 24건은 docs/TROUBLESHOOTING.md에 기록");
  const items = [
    ["NaN (fp16 overflow)", "4bit 모델 안 float16 텐서 → bf16 사본"],
    ["다른 앱이 멈춤", "MLX 메모리 상한 래퍼, 순차 실행, 디스크 5GB 체크, 여유 메모리 20% 미만이면 강제 종료"],
    ["비전 학습 SIGKILL", "블록 수별 메모리를 따로 측정 → 원인은 vision 블록의 grad checkpoint. 마지막 8블록 LoRA로 해결"],
    ["AI Hub 이중 분할 tar", "스트리밍 해제로 필요한 이미지만 추출 (디스크 20GB 제약)"],
    ["평가 누출", "v1 학습 장면과 겹치는 150문항을 빼고 깨끗한 부분집합으로 따로 집계"],
    ["다른 VM의 swap으로 학습 정체", "220 s/it로 느려진 대조 학습을 중단하고 같은 3,000 iter 체크포인트끼리 비교"],
  ];
  items.forEach(([h, b], i) => card(s, 0.6 + (i % 3) * 4.15, 1.8 + Math.floor(i / 3) * 2.6, 3.9, 2.35, h, b, C.blue, i + 1));
  s.addNotes("가장 시간이 많이 든 문제는 비전 학습 중 프로세스가 강제 종료되는 것이었습니다. 블록 수를 바꿔가며 메모리를 측정해 grad checkpoint가 원인임을 찾았습니다.");
}

// 10. 한계·출처
{
  const s = pres.addSlide(); s.background = { color: C.dark };
  s.addText("한계와 향후 과제", { x: 0.6, y: 0.5, w: 12, h: 0.8, fontFace: F, fontSize: 32, bold: true, color: "FFFFFF", margin: 0 });
  s.addText(bullets([
    "인식과 판단이 따로 논다: 신호등 문항에선 화살표를 말하지 않으면서 좌회전 문항에선 \"화살표가 켜져 있어 가능\"(46장 중 22장)",
    "→ 인식 결과를 먼저 답하게 한 뒤 판단하는 2단계 질의",
    "작은 신호등·표지 숫자: 896px 입력 한계 → 크롭 기반 2단계 입력",
    "템플릿 답변이라 표현 다양성이 낮다. 주간 영상만 사용(야간·우천 없음)",
  ], { paraSpaceAfter: 12 }), { x: 0.6, y: 1.5, w: 12.1, h: 3.3, fontFace: F, fontSize: 17, color: "E5E7EB", margin: 0, valign: "top" });
  s.addText([
    { text: "출처", options: { bold: true, color: C.amber, breakLine: true } },
    { text: "한국지능정보사회진흥원(NIA) AI Hub 「신호등-도로표지판 인지 영상(수도권)」 (dataSetSn=188)", options: { breakLine: true } },
    { text: "Mapillary (CC BY-SA 4.0) · Qwen2.5-VL (Alibaba) · mlx-vlm", options: {} },
  ], { x: 0.6, y: 5.3, w: 12.1, h: 1.4, fontFace: F, fontSize: 13, color: "C9CDD2", margin: 0, valign: "top", paraSpaceAfter: 4 });
}

pres.writeFile({ fileName: path.join(ROOT, "docs/K-Drive_VLM_발표.pptx") }).then((f) => console.log("saved", f));
