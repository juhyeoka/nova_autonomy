// NOVA 메가 본 프로그램 v3 (2026-12-12)
//   v1 -> v2: 바퀴 최고 속도 400 -> 1000 mm/초, 목 최고 속도 초당 100도 -> 250도,
//            목을 1도 계단 대신 0.1도 단위로 부드럽게 움직인다.
//   v2 -> v3: 화면에 표정 13가지 (E 명령), 눈동자 방향 (L 명령). 표정 모양은 face.h.
//            바뀐 칸만 3ms씩 나눠 그려서 바퀴 제어를 밀지 않는다. 나머지는 v2와 같다.
//
// 하는 일
//   - 카메라(ESP32-CAM)가 넘겨준 명령대로 바퀴와 목을 움직인다.
//   - 엔코더로 바퀴 속도를 재서, 좌우가 명령한 속도대로 돌게 맞춘다.
//   - 주행 명령이 0.5초 동안 안 오면 스스로 멈춘다 (와이파이가 끊겨도 안전하게).
//   - 화면에 눈을 그리고 가끔 깜빡인다.
//   - 온습도를 재고, 0.2초마다 상태 한 줄을 카메라로 보낸다.
//
// 명령 (카메라에서는 ">" 를 앞에 붙여서 온다. USB 시리얼 모니터에서는 ">" 없이 쳐도 된다)
//   M 왼쪽 오른쪽   바퀴 속도, 단위 mm/초, -1000 ~ 1000   예) M 200 200  직진,  M 150 -150  제자리 오른쪽 회전
//   S               정지
//   P 각도          목 좌우, 0 = 정면, + 는 왼쪽,  -60 ~ 60  (소수도 된다. 예) P 12.5)
//   T 각도          끄덕임, 0 = 수평, + 는 숙임,  -15 ~ 25
//   W 밀리초        주행 명령이 끊겼을 때 멈출 때까지의 시간 (기본 500, 책상 시험 때는 W 3000 처럼 늘린다)
//   R               엔코더 오류로 멈춘 상태를 푼다
//   E 번호          표정. 0 보통, 1 기쁨, 2 놀람, 3 슬픔, 4 화남, 5 졸림, 6 사랑, 7 궁금,
//                   8 어지러움, 9 집중, 10 감음, 11 찡긋(> <), 12 신남. 엔코더 오류 때는 저절로 8
//   L 가로 세로     눈동자 방향, -100 ~ 100. 가로 + 는 로봇의 왼쪽 (P와 같은 방향), 세로 + 는 아래
//
// 상태 줄 (메가 -> 카메라, 0.2초마다)
//   ST,왼쪽속도,오른쪽속도,목좌우,끄덕임,온도,습도,오류
//   오류: 0 = 정상, 1 = 왼쪽 엔코더 방향 이상, 2 = 오른쪽 엔코더 방향 이상
//
// 라이브러리 설치는 필요 없다 (SPI, Wire, Servo는 기본으로 들어 있다).

#include <SPI.h>
#include <Wire.h>
#include <Servo.h>
#include "face.h"

// ---------- 핀 ----------
const int TFT_CS = 53, TFT_RST = 48, TFT_DC = 49;
const int PAN_PIN = 9, TILT_PIN = 10;
const int FWD_PIN[2] = {6, 7};       // [0] 왼쪽, [1] 오른쪽
const int BACK_PIN[2] = {5, 8};
const int EN_PINS[4] = {24, 25, 26, 27};
const int L_A = 3, L_B = 2, R_A = 18, R_B = 19;

// ---------- 고칠 수 있는 값 ----------
const float MM_PER_COUNT = 0.1571;   // 바퀴 지름 66mm, 한 바퀴 1320 → 3.1416 x 66 / 1320
const int MAX_SPEED = 1000;          // mm/초. 모터가 낼 수 있는 속도보다 크면 세기 255에서 그냥 최고 속도로 돈다
                                     // (세기 90에서 약 340 mm/초였으니 255에서는 대략 그 2~3배)
const float ACCEL = 800.0;           // 속도를 올릴 때 (mm/초^2). 키가 큰 로봇이라 천천히 올린다
const float DECEL = 1600.0;          // 속도를 내릴 때
const unsigned long CONTROL_MS = 40; // 속도 제어 주기
const float KF = 0.19;               // 속도 1 mm/초당 미리 주는 세기 (세기 90에서 약 340 mm/초였음)
const int PWM_START = 25;            // 바퀴가 돌기 시작하는 세기 (어림값)
const float KP = 0.10;               // 속도 오차에 곱하는 값
const float KI = 0.60;               // 속도 오차를 쌓아서 곱하는 값

const int PAN_CENTER = 100;          // 정면 (12-07 실측)
const int TILT_CENTER = 90;          // 수평
const int PAN_MIN = -60, PAN_MAX = 60;
const int TILT_MIN = -15, TILT_MAX = 25;
const float NECK_RATE = 250.0;       // 목 최고 속도, 도/초 (노트북 쪽 동작은 160도/초 이하로 짜여 있다)
const float NECK_TAU = 0.04;         // 명령 각도로 다가가는 부드러움, 초 (1도 계단을 매끈하게 잇는다)

// ---------- 바퀴 ----------
volatile long cntL = 0, cntR = 0;
void isrLA() { if (digitalRead(L_A) == digitalRead(L_B)) cntL--; else cntL++; }
void isrLB() { if (digitalRead(L_A) == digitalRead(L_B)) cntL++; else cntL--; }
void isrRA() { if (digitalRead(R_A) == digitalRead(R_B)) cntR--; else cntR++; }
void isrRB() { if (digitalRead(R_A) == digitalRead(R_B)) cntR++; else cntR--; }

long readCount(int i) {
  noInterrupts();
  long v = (i == 0) ? cntL : cntR;
  interrupts();
  return v;
}

float cmdSpeed[2] = {0, 0};          // 명령받은 속도
float target[2] = {0, 0};            // 지금 따라가고 있는 속도 (천천히 cmdSpeed로 다가간다)
float speedNow[2] = {0, 0};          // 엔코더로 잰 속도
float integ[2] = {0, 0};
long lastCount[2] = {0, 0};
int wrongDir[2] = {0, 0};
int fault = 0;
unsigned long lastDriveCmd = 0;
unsigned long cmdTimeout = 500;
unsigned long lastControl = 0;

void drivePwm(int i, int v) {        // v > 0 앞, v < 0 뒤, 0 정지
  if (v > 0) {
    analogWrite(BACK_PIN[i], 0);
    analogWrite(FWD_PIN[i], v);
  } else if (v < 0) {
    analogWrite(FWD_PIN[i], 0);
    analogWrite(BACK_PIN[i], -v);
  } else {
    analogWrite(FWD_PIN[i], 0);
    analogWrite(BACK_PIN[i], 0);
  }
}

void controlStep(float dt) {
  if (millis() - lastDriveCmd > cmdTimeout || fault != 0) {
    cmdSpeed[0] = 0;
    cmdSpeed[1] = 0;
  }
  for (int i = 0; i < 2; i++) {
    // 1) 엔코더로 지금 속도를 잰다
    long c = readCount(i);
    speedNow[i] = (c - lastCount[i]) * MM_PER_COUNT / dt;
    lastCount[i] = c;

    // 2) 목표 속도를 조금씩 명령 속도로 옮긴다
    float diff = cmdSpeed[i] - target[i];
    bool slowing = fabs(cmdSpeed[i]) < fabs(target[i]);
    float step = (slowing ? DECEL : ACCEL) * dt;
    if (diff > step) diff = step;
    if (diff < -step) diff = -step;
    target[i] += diff;

    // 3) 세기를 정한다: 미리 주는 값 + 오차 보정
    float t = target[i];
    int pwm = 0;
    if (fabs(t) < 1.0) {
      target[i] = 0;
      integ[i] = 0;
      wrongDir[i] = 0;
    } else {
      float err = t - speedNow[i];
      integ[i] += KI * err * dt;
      integ[i] = constrain(integ[i], -120.0, 120.0);
      float u = KF * t + (t > 0 ? PWM_START : -PWM_START) + KP * err + integ[i];
      pwm = constrain((int)u, -255, 255);
      if (t > 0 && pwm < 0) pwm = 0;     // 목표와 반대쪽으로는 밀지 않는다
      if (t < 0 && pwm > 0) pwm = 0;

      // 엔코더가 목표와 반대 방향으로 세어지면 (선이나 부호가 틀리면) 폭주하므로 멈춘다
      if (fabs(t) >= 60 && fabs(speedNow[i]) > 40 && speedNow[i] * t < 0) wrongDir[i]++;
      else wrongDir[i] = 0;
      if (wrongDir[i] > 12) fault = i + 1;
    }
    if (fault != 0) pwm = 0;
    drivePwm(i, pwm);
  }
}

// ---------- 목 ----------
Servo pan, tilt;
float panCmd = 0, tiltCmd = 0;       // 명령 각도 (0 = 정면·수평)
float panPos = 0, tiltPos = 0;       // 지금 각도 (소수까지)
int panNow = 0, tiltNow = 0;         // 상태 줄에 보내는 지금 각도 (정수)
int panUs = -1, tiltUs = -1;         // 마지막으로 보낸 펄스 폭
unsigned long lastNeck = 0;

// Servo.write(각도)와 같은 눈금(0도 = 544us, 180도 = 2400us)을 마이크로초로 써서 0.1도 단위로 움직인다
int angleToUs(float servoAngle) {
  return (int)(544.0 + constrain(servoAngle, 0.0, 180.0) * (2400.0 - 544.0) / 180.0 + 0.5);
}

float neckApproach(float pos, float cmd, float dt) {
  float k = 1.0 - exp(-dt / NECK_TAU);
  float step = (cmd - pos) * k;
  float cap = NECK_RATE * dt;
  if (step > cap) step = cap;
  if (step < -cap) step = -cap;
  if (fabs(cmd - pos) < 0.05) return cmd;
  return pos + step;
}

void neckStep(float dt) {            // 20ms마다 명령 각도로 부드럽게 다가간다 (최고 초당 250도)
  panPos = neckApproach(panPos, panCmd, dt);
  tiltPos = neckApproach(tiltPos, tiltCmd, dt);
  panNow = (int)lround(panPos);
  tiltNow = (int)lround(tiltPos);
  int us = angleToUs(PAN_CENTER + panPos);
  if (us != panUs) {
    panUs = us;
    pan.writeMicroseconds(us);
  }
  us = angleToUs(TILT_CENTER + tiltPos);
  if (us != tiltUs) {
    tiltUs = us;
    tilt.writeMicroseconds(us);
  }
}

// ---------- 화면 ----------
SPISettings tftSPI(2000000, MSBFIRST, SPI_MODE0);

void writeCmd(uint8_t c) {
  digitalWrite(TFT_DC, LOW);
  digitalWrite(TFT_CS, LOW);
  SPI.transfer(c);
  digitalWrite(TFT_CS, HIGH);
}

void writeData(uint8_t d) {
  digitalWrite(TFT_DC, HIGH);
  digitalWrite(TFT_CS, LOW);
  SPI.transfer(d);
  digitalWrite(TFT_CS, HIGH);
}

void cmdWithData(uint8_t c, const uint8_t *d, int n) {
  writeCmd(c);
  for (int i = 0; i < n; i++) writeData(d[i]);
}

void fillRect(int x, int y, int w, int h, uint8_t r, uint8_t g, uint8_t b) {
  int x1 = x + w - 1;
  int y1 = y + h - 1;
  writeCmd(0x2A);
  writeData(x >> 8);  writeData(x & 0xFF);
  writeData(x1 >> 8); writeData(x1 & 0xFF);
  writeCmd(0x2B);
  writeData(y >> 8);  writeData(y & 0xFF);
  writeData(y1 >> 8); writeData(y1 & 0xFF);
  writeCmd(0x2C);
  digitalWrite(TFT_DC, HIGH);
  digitalWrite(TFT_CS, LOW);
  long count = (long)w * h;
  for (long i = 0; i < count; i++) {
    SPI.transfer(r);
    SPI.transfer(g);
    SPI.transfer(b);
  }
  digitalWrite(TFT_CS, HIGH);
}

void tftInit() {
  digitalWrite(TFT_RST, HIGH); delay(50);
  digitalWrite(TFT_RST, LOW);  delay(100);
  digitalWrite(TFT_RST, HIGH); delay(200);
  writeCmd(0x01); delay(200);

  const uint8_t gp[] = {0x00, 0x03, 0x09, 0x08, 0x16, 0x0A, 0x3F, 0x78, 0x4C, 0x09, 0x0A, 0x08, 0x16, 0x1A, 0x0F};
  const uint8_t gn[] = {0x00, 0x16, 0x19, 0x03, 0x0F, 0x05, 0x32, 0x45, 0x46, 0x04, 0x0E, 0x0D, 0x35, 0x37, 0x0F};
  const uint8_t c0[] = {0x17, 0x15};
  const uint8_t c1[] = {0x41};
  const uint8_t c5[] = {0x00, 0x12, 0x80};
  const uint8_t m36[] = {0x28};
  const uint8_t p3a[] = {0x66};
  const uint8_t b0[] = {0x00};
  const uint8_t b1[] = {0xA0};
  const uint8_t b4[] = {0x02};
  const uint8_t b6[] = {0x02, 0x02};
  const uint8_t e9[] = {0x00};
  const uint8_t f7[] = {0xA9, 0x51, 0x2C, 0x82};

  cmdWithData(0xE0, gp, 15);
  cmdWithData(0xE1, gn, 15);
  cmdWithData(0xC0, c0, 2);
  cmdWithData(0xC1, c1, 1);
  cmdWithData(0xC5, c5, 3);
  cmdWithData(0x36, m36, 1);
  cmdWithData(0x3A, p3a, 1);
  cmdWithData(0xB0, b0, 1);
  cmdWithData(0xB1, b1, 1);
  cmdWithData(0xB4, b4, 1);
  cmdWithData(0xB6, b6, 2);
  cmdWithData(0xE9, e9, 1);
  cmdWithData(0xF7, f7, 4);

  writeCmd(0x11); delay(150);
  writeCmd(0x29); delay(50);
}

void clearScreen() {                 // 화면 전체를 검게. 3초쯤 걸린다
  fillRect(0, 0, 480, 320, 0, 0, 0);
}

// ---------- 표정 ----------
// 바뀐 칸만 그린다. 한 번에 FACE_SLICE_US 동안만 그리고 loop로 돌아가서 바퀴 제어를 밀지 않는다.
const unsigned long FACE_SLICE_US = 3000;
const int LOOK_SIGN = 1;             // L 가로 + (로봇 왼쪽)를 화면 오른쪽으로. 눈동자가 반대로 가면 -1
const int EYE_CELLS = EYE_ROWS * EYE_COLS;
const int FACE_CELLS = 2 * EYE_CELLS + MOUTH_ROWS * MOUTH_COLS;
uint8_t shownEye[2][EYE_ROWS][EYE_COLS];   // 지금 화면에 그려진 색 (처음엔 모두 검정)
uint8_t shownMouth[MOUTH_ROWS][MOUTH_COLS];
uint8_t faceCmd = F_NORMAL;          // 노트북이 고른 표정
unsigned long faceCmdAt = 0;         // 노트북이 마지막으로 E를 보낸 때 (0 = 아직 없음)
uint8_t moodFace = F_NORMAL;         // 노트북이 없을 때: 온습도에 맞춘 표정
int shiverX = 0;                     // 추움: 눈 전체를 좌우로 한 칸씩 떤다
uint8_t faceNow = F_NORMAL;          // 실제로 그리는 표정 (엔코더 오류 때는 어지러움)
int lookX = 0, lookY = 0;            // 눈동자 칸 이동
int lid = 0;                         // 깜빡임: 위아래에서 가린 줄 수
bool faceBusy = true;                // 훑으며 그리는 중
bool faceAgain = false;              // 훑는 도중에 바뀌어서 한 바퀴 더 훑어야 함
int faceCursor = 0;

void faceChanged() {
  if (faceBusy) faceAgain = true;
  else {
    faceBusy = true;
    faceCursor = 0;
  }
}

void drawCell(int x, int y, uint8_t color) {
  fillRect(x, y, FACE_CELL, FACE_CELL, FACE_RGB[color][0], FACE_RGB[color][1], FACE_RGB[color][2]);
}

void faceStep() {
  if (!faceBusy) return;
  unsigned long start = micros();
  while (micros() - start < FACE_SLICE_US) {
    if (faceCursor >= FACE_CELLS) {
      if (!faceAgain) {
        faceBusy = false;
        return;
      }
      faceAgain = false;
      faceCursor = 0;
    }
    int i = faceCursor++;
    if (i < 2 * EYE_CELLS) {
      int side = i / EYE_CELLS, k = i % EYE_CELLS;
      int r = k / EYE_COLS, c = k % EYE_COLS;
      int cc = c - (faceNow == F_COLD ? shiverX : 0);
      uint8_t color = (cc < 0 || cc >= EYE_COLS) ? (uint8_t)C_BLACK
                      : faceEyeColor(faceNow, side, cc, r, lookX, lookY, lid);
      if (color != shownEye[side][r][c]) {
        drawCell(EYE_X0[side] + c * FACE_CELL, EYE_Y0 + r * FACE_CELL, color);
        shownEye[side][r][c] = color;
      }
    } else {
      int k = i - 2 * EYE_CELLS;
      int r = k / MOUTH_COLS, c = k % MOUTH_COLS;
      uint8_t color = faceMouthColor(faceNow, c, r);
      if (color != shownMouth[r][c]) {
        drawCell(MOUTH_X0 + c * FACE_CELL, MOUTH_Y0 + r * FACE_CELL, color);
        shownMouth[r][c] = color;
      }
    }
  }
}

// 깜빡임: 위아래에서 두 줄씩 가렸다가 다시 연다. 앞 단계가 다 그려진 뒤에 다음 단계로 간다.
int blinkDir = 0;                    // 0 쉬는 중, 1 감는 중, -1 뜨는 중
unsigned long nextBlink = 5000;
unsigned long lastLidStep = 0;

void blinkStep(unsigned long now) {
  if (!faceBlinks(faceNow)) {
    if (lid != 0) {
      lid = 0;
      faceChanged();
    }
    blinkDir = 0;
    return;
  }
  if (blinkDir == 0) {
    if (now >= nextBlink && !faceBusy) blinkDir = 1;
    return;
  }
  if (faceBusy || now - lastLidStep < 10) return;
  lastLidStep = now;
  lid += blinkDir * 2;
  if (lid >= LID_MAX) {
    lid = LID_MAX;
    blinkDir = -1;
  } else if (lid <= 0) {
    lid = 0;
    blinkDir = 0;
    nextBlink = now + 3000 + random(4000);
  }
  faceChanged();
}

unsigned long lastShiver = 0;
void shiverStep(unsigned long now) {   // 추움: 0.25초마다 눈을 좌우로 한 칸
  if (faceNow != F_COLD) {
    if (shiverX != 0) {
      shiverX = 0;
      faceChanged();
    }
    return;
  }
  if (faceBusy || now - lastShiver < 250) return;
  lastShiver = now;
  shiverX = shiverX > 0 ? -1 : 1;
  faceChanged();
}

void faceUpdate(unsigned long now) {   // 고른 표정이나 오류가 바뀌면 다시 그린다
  // 노트북이 15초 넘게 표정을 안 보내면 로봇 혼자 온습도로 표정을 고른다.
  bool laptop = faceCmdAt != 0 && now - faceCmdAt < 15000;
  uint8_t wanted = fault != 0 ? F_DIZZY : (laptop ? faceCmd : moodFace);
  if (wanted != faceNow) {
    faceNow = wanted;
    lid = 0;
    blinkDir = 0;
    nextBlink = now + 2500;
    faceChanged();
  }
}

// ---------- 온습도 센서 ----------
float tempC = 0, humid = 0;
bool sensorOk = false;
int sensorState = 0;                 // 0 쉬는 중, 1 측정 기다리는 중
unsigned long sensorTime = 0;

// 온습도 -> 표정. 지금 표정에서 벗어날 때는 0.5도 / 2% 더 넘어야 해서 경계에서 깜빡이지 않는다.
// 노트북 nova/climate.py 의 mood()와 같은 기준.
uint8_t climateFace(uint8_t now) {
  float t = tempC, h = humid;
  float di = 0.81 * t + 0.01 * h * (0.99 * t - 14.3) + 46.3;   // 불쾌지수
  if (t >= (now == F_HOT ? 27.5 : 28.0) || di >= (now == F_HOT ? 74.5 : 75.0)) return F_HOT;
  if (t <= (now == F_COLD ? 17.5 : 17.0)) return F_COLD;
  if (h < (now == F_THIRSTY ? 32.0 : 30.0)) return F_THIRSTY;
  if (h > (now == F_SLEEPY ? 68.0 : 70.0)) return F_SLEEPY;
  return F_NORMAL;
}

void sensorStep(unsigned long now) {
  if (sensorState == 0) {
    if (now - sensorTime < 2000) return;
    sensorTime = now;
    Wire.beginTransmission(0x44);
    Wire.write(0x24);
    Wire.write(0x00);
    if (Wire.endTransmission() == 0) sensorState = 1;
    else sensorOk = false;
  } else if (now - sensorTime >= 20) {
    sensorState = 0;
    Wire.requestFrom((uint8_t)0x44, (uint8_t)6);
    if (Wire.available() == 6) {
      uint8_t b[6];
      for (int i = 0; i < 6; i++) b[i] = Wire.read();
      uint16_t rawT = ((uint16_t)b[0] << 8) | b[1];
      uint16_t rawH = ((uint16_t)b[3] << 8) | b[4];
      tempC = -45.0 + 175.0 * rawT / 65535.0;
      humid = 100.0 * rawH / 65535.0;
      sensorOk = true;
      moodFace = climateFace(moodFace);
    } else {
      sensorOk = false;
    }
  }
}

// ---------- 명령 ----------
void handleCommand(char *s) {
  char c = s[0];
  char *p = s + 1;
  if (c == 'M') {
    long l = strtol(p, &p, 10);
    long r = strtol(p, &p, 10);
    cmdSpeed[0] = constrain(l, -MAX_SPEED, MAX_SPEED);
    cmdSpeed[1] = constrain(r, -MAX_SPEED, MAX_SPEED);
    lastDriveCmd = millis();
  } else if (c == 'S') {
    cmdSpeed[0] = 0;
    cmdSpeed[1] = 0;
  } else if (c == 'P') {
    panCmd = constrain(atof(p), (float)PAN_MIN, (float)PAN_MAX);
  } else if (c == 'T') {
    tiltCmd = constrain(atof(p), (float)TILT_MIN, (float)TILT_MAX);
  } else if (c == 'W') {
    long ms = strtol(p, NULL, 10);
    if (ms >= 100 && ms <= 10000) cmdTimeout = ms;
  } else if (c == 'R') {
    fault = 0;
    wrongDir[0] = 0;
    wrongDir[1] = 0;
  } else if (c == 'E') {
    long n = strtol(p, NULL, 10);
    if (n >= 0 && n < F_COUNT) {
      faceCmd = (uint8_t)n;
      faceCmdAt = millis();
      if (faceCmdAt == 0) faceCmdAt = 1;
    }
  } else if (c == 'L') {
    long x = constrain(strtol(p, &p, 10), -100, 100);
    long y = constrain(strtol(p, &p, 10), -100, 100);
    int nx = (int)lround(LOOK_SIGN * x * LOOK_MAX / 100.0);
    int ny = (int)lround(y * LOOK_MAX / 100.0);
    if (nx != lookX || ny != lookY) {
      lookX = nx;
      lookY = ny;
      faceChanged();
    }
  }
  // 그 밖의 줄(">IP ..." 등)은 무시한다
}

char usbBuf[64];
int usbLen = 0;
char camBuf[64];
int camLen = 0;

void readUsb() {
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      usbBuf[usbLen] = 0;
      if (usbLen > 0) handleCommand(usbBuf[0] == '>' ? usbBuf + 1 : usbBuf);
      usbLen = 0;
    } else if (usbLen < 63) {
      usbBuf[usbLen++] = ch;
    }
  }
}

void readCamera() {
  while (Serial2.available()) {
    char ch = Serial2.read();
    if (ch == '\n' || ch == '\r') {
      camBuf[camLen] = 0;
      if (camLen > 1 && camBuf[0] == '>') handleCommand(camBuf + 1);   // ">" 로 시작하는 줄만 받는다
      camLen = 0;
    } else if (camLen < 63) {
      camBuf[camLen++] = ch;
    }
  }
}

void printStatus(Stream &out) {
  out.print("ST,");
  out.print((int)speedNow[0]);
  out.print(',');
  out.print((int)speedNow[1]);
  out.print(',');
  out.print(panNow);
  out.print(',');
  out.print(tiltNow);
  out.print(',');
  if (sensorOk) out.print(tempC, 1); else out.print("x");
  out.print(',');
  if (sensorOk) out.print(humid, 1); else out.print("x");
  out.print(',');
  out.println(fault);
}

unsigned long lastStatus = 0;
unsigned long lastUsbStatus = 0;

void setup() {
  Serial.begin(115200);
  Serial2.begin(115200);             // 카메라 (메가 17 = 받기, 16 = 보내기)

  for (int i = 0; i < 2; i++) {
    pinMode(FWD_PIN[i], OUTPUT);
    pinMode(BACK_PIN[i], OUTPUT);
    digitalWrite(FWD_PIN[i], LOW);
    digitalWrite(BACK_PIN[i], LOW);
  }
  for (int i = 0; i < 4; i++) {
    pinMode(EN_PINS[i], OUTPUT);
    digitalWrite(EN_PINS[i], HIGH);  // 드라이버 켜기 (세기가 0이면 바퀴는 멈춰 있다)
  }
  pinMode(L_A, INPUT_PULLUP); pinMode(L_B, INPUT_PULLUP);
  pinMode(R_A, INPUT_PULLUP); pinMode(R_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(L_A), isrLA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(L_B), isrLB, CHANGE);
  attachInterrupt(digitalPinToInterrupt(R_A), isrRA, CHANGE);
  attachInterrupt(digitalPinToInterrupt(R_B), isrRB, CHANGE);

  pan.write(PAN_CENTER);
  tilt.write(TILT_CENTER);
  pan.attach(PAN_PIN);
  tilt.attach(TILT_PIN);

  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(25000, true);
#endif

  pinMode(TFT_CS, OUTPUT);
  pinMode(TFT_RST, OUTPUT);
  pinMode(TFT_DC, OUTPUT);
  digitalWrite(TFT_CS, HIGH);
  SPI.begin();
  SPI.beginTransaction(tftSPI);
  tftInit();
  clearScreen();                     // 3초쯤 걸린다. 표정은 loop에서 조금씩 그린다

  lastCount[0] = readCount(0);
  lastCount[1] = readCount(1);
  lastControl = millis();
  nextBlink = millis() + 4000;
  Serial.println("NOVA v5 ready  (M l r / S / P deg / T deg / W ms / R / E face / L x y)");
}

void loop() {
  unsigned long now = millis();

  readUsb();
  readCamera();

  if (now - lastControl >= CONTROL_MS) {
    float dt = (now - lastControl) / 1000.0;
    lastControl = now;
    controlStep(dt);
  }

  if (now - lastNeck >= 20) {
    float neckDt = (now - lastNeck) / 1000.0;
    if (neckDt > 0.1) neckDt = 0.1;
    lastNeck = now;
    neckStep(neckDt);
  }

  sensorStep(now);

  if (now - lastStatus >= 200) {
    lastStatus = now;
    printStatus(Serial2);
  }
  if (now - lastUsbStatus >= 1000) {
    lastUsbStatus = now;
    printStatus(Serial);
  }

  faceUpdate(now);
  blinkStep(now);
  shiverStep(now);
  faceStep();
}
