// NOVA LCD 표정 모양 (v5: 더움·추움·목마름 추가)
//
// 눈 두 개는 12 x 14 칸, 입은 20 x 4 칸. 한 칸은 8 x 8 점이다.
// 칸마다 "무슨 색이어야 하는지"만 계산한다. 그리는 일은 NOVA_main.ino가 한다.
// 아두이노 전용 함수를 쓰지 않아서, 노트북에서도 그대로 컴파일해 미리보기를 만들 수 있다.

#pragma once
#include <stdint.h>
#include <math.h>

enum FaceColor : uint8_t {
  C_BLACK, C_TEAL, C_DARK, C_WHITE, C_PINK, C_RED, C_BLUE, C_YELLOW, C_ORANGE, C_COUNT
};

// 화면에 보내는 색 (빨강, 초록, 파랑)
static const uint8_t FACE_RGB[C_COUNT][3] = {
  {0, 0, 0},        // 검정 (바탕)
  {53, 222, 192},   // 청록 (기본 눈)
  {15, 42, 51},     // 어두운 눈동자
  {237, 255, 250},  // 흰색 (반짝임, 놀람)
  {255, 110, 160},  // 분홍 (사랑)
  {255, 72, 88},    // 빨강 (화남)
  {90, 150, 255},   // 파랑 (슬픔)
  {255, 209, 102},  // 노랑 (신남)
  {255, 138, 80},   // 주황 (더움)
};

// 번호가 곧 명령 "E 번호" 의 번호다. 노트북(nova/face.py)과 순서가 같아야 한다.
enum Face : uint8_t {
  F_NORMAL,     // 0 보통
  F_HAPPY,      // 1 기쁨  ^ ^
  F_SURPRISED,  // 2 놀람  동그란 흰 눈
  F_SAD,        // 3 슬픔  바깥쪽이 처진 파란 눈
  F_ANGRY,      // 4 화남  안쪽이 내려간 빨간 눈
  F_SLEEPY,     // 5 졸림  반쯤 감은 눈
  F_LOVE,       // 6 사랑  하트 눈
  F_CURIOUS,    // 7 궁금  한쪽 눈만 가늘게
  F_DIZZY,      // 8 어지러움  X X (바퀴 센서 오류 때도)
  F_FOCUSED,    // 9 집중  가늘게 뜬 눈
  F_CLOSED,     // 10 감음  ‿ ‿
  F_SQUEEZE,    // 11 찡긋  > <
  F_EXCITED,    // 12 신남  노란 ^ ^
  F_HOT,        // 13 더움  주황 눈 반쯤 감고 땀방울, 헥헥 벌린 입
  F_COLD,       // 14 추움  파란 가는 눈, 덜덜 떠는 이 (NOVA_main이 눈을 좌우로 떤다)
  F_THIRSTY,    // 15 목마름  살짝 처진 눈, 혀를 내민 입
  F_COUNT
};

const int8_t EYE_COLS = 12, EYE_ROWS = 14;
const int8_t MOUTH_COLS = 20, MOUTH_ROWS = 4;
const int8_t LOOK_MAX = 3;           // 눈동자가 움직이는 최대 칸 수
const int8_t LID_MAX = 6;            // 깜빡일 때 위아래에서 가리는 최대 줄 수 (가운데 두 줄은 남는다)

// 화면(480 x 320)에서의 자리, 점 단위
const int FACE_CELL = 8;
const int EYE_X0[2] = {104, 280};    // 화면 왼쪽 눈, 오른쪽 눈의 왼쪽 끝
const int EYE_Y0 = 60;
const int MOUTH_X0 = 160, MOUTH_Y0 = 212;

static inline int faceAbs(int v) { return v < 0 ? -v : v; }

static inline uint8_t faceMainColor(uint8_t face) {
  switch (face) {
    case F_SURPRISED: case F_DIZZY: return C_WHITE;
    case F_SAD: return C_BLUE;
    case F_ANGRY: return C_RED;
    case F_LOVE: return C_PINK;
    case F_EXCITED: return C_YELLOW;
    case F_HOT: return C_ORANGE;
    case F_COLD: return C_BLUE;
    default: return C_TEAL;
  }
}

// 눈을 뜨고 있어서 깜빡일 수 있는 표정
static inline bool faceBlinks(uint8_t face) {
  switch (face) {
    case F_NORMAL: case F_SURPRISED: case F_SAD: case F_ANGRY:
    case F_LOVE: case F_CURIOUS: case F_FOCUSED: case F_THIRSTY: return true;
    default: return false;
  }
}

// 반 칸 단위 좌표: dx -11..11, dy -13..13
static inline bool faceRoundRect(int dx, int dy) {      // 모서리가 둥근 네모 (11 x 13, 모서리 반지름 2칸)
  int ax = faceAbs(dx), ay = faceAbs(dy);
  if (ax > 11 || ay > 13) return false;
  if (ax <= 7 || ay <= 9) return true;
  return (ax - 7) * (ax - 7) + (ay - 9) * (ay - 9) <= 18;
}

static inline bool faceEllipse(int dx, int dy, int rx, int ry) {
  return (long)dx * dx * ry * ry + (long)dy * dy * rx * rx <= (long)rx * rx * ry * ry;
}

// 눈 한 칸의 색. side 0 = 화면 왼쪽 눈, 1 = 화면 오른쪽 눈.
// lookX, lookY: 눈동자 칸 이동 (+ 는 화면 오른쪽, 아래). lid: 깜빡임 줄 수.
static inline uint8_t faceEyeColor(uint8_t face, uint8_t side, int c, int r,
                                   int lookX, int lookY, int lid) {
  if (lid > 0 && faceBlinks(face) && (r < lid || r >= EYE_ROWS - lid)) return C_BLACK;
  int dx = 2 * c + 1 - EYE_COLS;
  int dy = 2 * r + 1 - EYE_ROWS;
  int out = side == 0 ? -dx : dx;    // + 는 얼굴 바깥쪽
  uint8_t main = faceMainColor(face);
  int lx = lookX, ly = lookY;
  if (face == F_SAD) ly += 1;
  if (face == F_SLEEPY || face == F_HOT) ly = 2;
  if (face == F_THIRSTY) ly += 1;
  if (face == F_CURIOUS) ly -= 1;
  bool pupil = c >= 4 + lx && c < 8 + lx && r >= 4 + ly && r < 10 + ly;   // 4 x 6칸
  if (pupil && (c == 4 + lx || c == 7 + lx) && (r == 4 + ly || r == 9 + ly)) pupil = false;  // 둥글게
  bool shine = (c == 5 + lx && r == 5 + ly);
  bool body;
  switch (face) {
    case F_HAPPY: case F_EXCITED: {           // ∩ 모양 웃는 눈
      int d = dy - 8;
      return (d <= 0 && faceEllipse(dx, d, 11, 15) && !faceEllipse(dx, d, 6, 9)) ? main : C_BLACK;
    }
    case F_CLOSED: {                          // ‿ 모양 감은 눈
      if (faceAbs(dx) > 10) return C_BLACK;
      int line = 4 * 30 - dx * dx;            // 30배: 4 - dx^2/30
      return faceAbs(dy * 30 - line) <= 2 * 30 ? main : C_BLACK;
    }
    case F_SQUEEZE: {                         // > <
      int sx = side == 0 ? dx : -dx;
      int line = 70 - faceAbs(dy) * 8;        // 10배
      return (faceAbs(dy) <= 10 && faceAbs(sx * 10 - line) <= 22) ? main : C_BLACK;
    }
    case F_DIZZY:                             // X
      return (faceRoundRect(dx, dy) && faceAbs(faceAbs(dx) * 13 - faceAbs(dy) * 11) <= 30) ? main : C_BLACK;
    case F_LOVE: {                            // 하트
      if (c == 3 && r == 4) return C_WHITE;
      float x = dx / 10.0f, y = -dy / 11.0f + 0.15f;
      float q = x * x + y * y - 1.0f;
      return (q * q * q - x * x * y * y * y <= 0.0f) ? main : C_BLACK;
    }
    case F_SURPRISED: {                       // 동그란 흰 눈, 작은 눈동자
      if (!faceEllipse(dx, dy, 11, 13)) return C_BLACK;
      bool small = c >= 5 + lx && c < 7 + lx && r >= 6 + ly && r < 8 + ly;
      return small ? C_DARK : main;
    }
    case F_SAD:     body = faceRoundRect(dx, dy) && dy * 10 >= -40 + out * 7; break;
    case F_ANGRY:   body = faceRoundRect(dx, dy) && dy * 10 >= -40 - out * 7; break;
    case F_SLEEPY:  body = faceRoundRect(dx, dy) && dy >= 3; break;
    case F_HOT:                               // 반쯤 감은 눈 + 바깥 위에 파란 땀방울
      if (side == 1 && c >= 9 && r <= 3 && ((r == 1 || r == 2) || c == 10)) return C_BLUE;
      body = faceRoundRect(dx, dy) && dy >= -3; break;
    case F_COLD:    body = faceRoundRect(dx, dy) && dy >= -5 && dy <= 5; break;
    case F_THIRSTY: body = faceRoundRect(dx, dy) && dy * 10 >= -70 + out * 4; break;
    case F_FOCUSED: body = faceRoundRect(dx, dy) && dy >= -6 && dy <= 8; break;
    case F_CURIOUS: body = faceRoundRect(dx, dy) && (side == 1 || (dy >= -3 && dy <= 9)); break;
    default:        body = faceRoundRect(dx, dy); break;
  }
  if (!body) return C_BLACK;
  if (shine) return C_WHITE;
  if (pupil) return C_DARK;
  return main;
}

// 입 한 칸의 색. 반 칸 단위 dx -19..19, 줄 r 0..3 (0이 위)
static inline uint8_t faceMouthColor(uint8_t face, int c, int r) {
  int dx = 2 * c + 1 - MOUTH_COLS;
  int adx = faceAbs(dx);
  uint8_t main = faceMainColor(face);
  switch (face) {
    case F_HAPPY: case F_EXCITED: {           // 벌린 입 D
      if (adx > 13) return C_BLACK;
      int curve = (3 * (169 - dx * dx) + 84) / 169;   // 3*(1-(dx/13)^2) 반올림
      if (r > curve) return C_BLACK;
      return (r == 3 && adx <= 5) ? C_PINK : main;
    }
    case F_SAD: case F_ANGRY: {               // ∩
      int width = face == F_SAD ? 11 : 9;
      if (adx > width) return C_BLACK;
      int curve = 3 - (3 * (width * width - dx * dx) + width * width / 2) / (width * width);
      return r == curve ? main : C_BLACK;
    }
    case F_SURPRISED:                         // O
      if ((r == 0 || r == 3) && adx <= 3) return main;
      if ((r == 1 || r == 2) && adx == 5) return main;
      return C_BLACK;
    case F_FOCUSED: case F_SQUEEZE:           // 일자
      return (r == 2 && adx <= (face == F_FOCUSED ? 7 : 9)) ? main : C_BLACK;
    case F_SLEEPY:
      return (r == 2 && adx <= 3) ? main : C_BLACK;
    case F_HOT: {                             // 헥헥: 벌린 입 + 혀
      if (adx > 9) return C_BLACK;
      int curve = (3 * (81 - dx * dx) + 40) / 81;
      if (r > curve) return C_BLACK;
      return (r >= 2 && adx <= 3) ? C_PINK : main;
    }
    case F_COLD:                              // 덜덜 떠는 이
      return (adx <= 11 && r == "\2\1\0\1"[c % 4]) ? main : C_BLACK;
    case F_THIRSTY:                           // 일자 입 + 내민 혀
      if (r == 0) return adx <= 7 ? main : C_BLACK;
      return adx <= (r == 3 ? 1 : 3) ? C_PINK : C_BLACK;
    case F_CURIOUS:                           // 한쪽으로 치우친 짧은 입
      return (r == 2 && dx >= 1 && dx <= 9) ? main : C_BLACK;
    case F_DIZZY:                             // 물결
      return (adx <= 13 && r == (((c / 2) % 2) ? 1 : 2)) ? main : C_BLACK;
    case F_CLOSED: {                          // 작은 미소
      if (adx > 7) return C_BLACK;
      int curve = (3 * (49 - dx * dx) + 24) / 49;
      return r == curve ? main : C_BLACK;
    }
    default: {                                // 미소 ∪
      if (adx > 13) return C_BLACK;
      int curve = (3 * (169 - dx * dx) + 84) / 169;
      return r == curve ? main : C_BLACK;
    }
  }
}
