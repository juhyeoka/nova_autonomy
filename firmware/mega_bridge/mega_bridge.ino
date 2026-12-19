// 메가를 카메라(ESP32-CAM) 업로드용 USB-시리얼 다리로 쓰는 임시 프로그램.
// MB 업로드 보드가 없을 때만 쓴다. 다 올린 뒤에는 bash firmware/upload_mega.sh 로 NOVA_main을 다시 올린다.
//
// 노트북 USB(Serial) <-> 메가 16·17번(Serial2) <-> 카메라 U0R·U0T 를 그대로 이어 준다.
// 바퀴 드라이버는 끄고(EN LOW, PWM LOW), 목 서보는 신호를 주지 않는다.
// 카메라를 업로드 대기로 넣으려면: IO0 핀을 GND에 이은 채로 카메라를 리셋(RST 버튼 또는 전원 껐다 켜기).

const int FWD_PIN[2] = {6, 7};
const int BACK_PIN[2] = {5, 8};
const int EN_PINS[4] = {24, 25, 26, 27};

void setup() {
  for (int i = 0; i < 2; i++) {
    pinMode(FWD_PIN[i], OUTPUT);
    pinMode(BACK_PIN[i], OUTPUT);
    digitalWrite(FWD_PIN[i], LOW);
    digitalWrite(BACK_PIN[i], LOW);
  }
  for (int i = 0; i < 4; i++) {
    pinMode(EN_PINS[i], OUTPUT);
    digitalWrite(EN_PINS[i], LOW);   // 드라이버 끄기
  }
  Serial.begin(115200);
  Serial2.begin(115200);
}

void loop() {
  while (Serial.available()) Serial2.write(Serial.read());
  while (Serial2.available()) Serial.write(Serial2.read());
}
