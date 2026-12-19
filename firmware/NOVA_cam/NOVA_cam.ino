// NOVA 카메라 프로그램 (ESP32-CAM, 2026-12-08)
//
// 기본 영상은 640 × 480입니다. 와이파이 설정은 nova_secrets.h에서 읽습니다.
//
// 하는 일
//   1) 카메라 영상을 와이파이로 보낸다      http://<주소>:81/stream   (노트북의 OpenCV가 읽는다)
//   2) 사진 한 장                            http://<주소>/capture
//   3) 노트북이 보낸 명령을 메가로 넘긴다    http://<주소>/cmd?c=명령
//        → 메가에는  ">명령"  한 줄로 간다 (카메라 U0T → 메가 17번)
//   4) 메가가 보낸 마지막 한 줄을 돌려준다   http://<주소>/status
//        (메가 16번 → 레벨 변환 보드 → 카메라 U0R)
//   5) 시험용 화면                           http://<주소>/
//
// 와이파이
//   - WIFI_SSID 를 적어 두면 그 공유기에 붙는다. 12초 안에 못 붙으면 아래 방식으로 넘어간다.
//   - WIFI_SSID 가 비어 있으면 로봇이 직접 와이파이(NOVA-ROBOT)를 만든다. 이때 주소는 192.168.4.1
//   - 주소는 10초마다 ">IP 주소" 한 줄로 내보낸다. 업로드 보드에 꽂은 채 시리얼 모니터(115200)로 볼 수 있다.
//
// 아두이노 설정: 보드 = AI Thinker ESP32-CAM, 나머지는 기본값

#include "esp_camera.h"
#include <WiFi.h>
#include <ESPmDNS.h>
#include "esp_http_server.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// nova_secrets.example.h를 nova_secrets.h로 복사한 뒤 AP_PASS를 설정하세요.
#include "nova_secrets.h"
static_assert(sizeof(AP_PASS) >= 9 && sizeof(AP_PASS) <= 64,
              "Set AP_PASS to 8-63 ASCII characters in nova_secrets.h");

const framesize_t FRAME_SIZE = FRAMESIZE_VGA;    // 640x480. 예전 값: FRAMESIZE_QVGA (320x240, 가볍지만 흐림)
const int JPEG_QUALITY = 12;             // 10~63. 숫자가 작을수록 화질이 좋고 느리다
const bool FLIP_VERTICAL = false;        // 영상이 위아래로 뒤집혀 보이면 true
const bool MIRROR_HORIZONTAL = false;    // 영상이 좌우로 뒤집혀 보이면 true

// ---------- AI Thinker ESP32-CAM 카메라 핀 (고치지 않는다) ----------
#define PWDN_GPIO_NUM 32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 0
#define SIOD_GPIO_NUM 26
#define SIOC_GPIO_NUM 27
#define Y9_GPIO_NUM 35
#define Y8_GPIO_NUM 34
#define Y7_GPIO_NUM 39
#define Y6_GPIO_NUM 36
#define Y5_GPIO_NUM 21
#define Y4_GPIO_NUM 19
#define Y3_GPIO_NUM 18
#define Y2_GPIO_NUM 5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM 23
#define PCLK_GPIO_NUM 22
#define FLASH_LED_PIN 4

// ---------- 메가와 주고받는 줄 ----------
#define LINE_MAX 120
char rxBuf[LINE_MAX];                    // 메가에서 오고 있는 줄
int rxLen = 0;
char lastLine[LINE_MAX] = "";            // 메가가 마지막으로 보낸 줄
portMUX_TYPE lineMux = portMUX_INITIALIZER_UNLOCKED;

bool cameraOk = false;
bool apMode = false;
unsigned long lastIpTime = 0;

void copyLastLine(char *out) {
  portENTER_CRITICAL(&lineMux);
  strncpy(out, lastLine, LINE_MAX);
  portEXIT_CRITICAL(&lineMux);
  out[LINE_MAX - 1] = 0;
}

// 주소창에서 %20, + 로 바뀐 글자를 원래대로 돌린다
void urlDecode(char *s) {
  char *o = s;
  while (*s) {
    if (*s == '%' && isxdigit((unsigned char)s[1]) && isxdigit((unsigned char)s[2])) {
      char h[3] = {s[1], s[2], 0};
      *o++ = (char)strtol(h, NULL, 16);
      s += 3;
    } else if (*s == '+') {
      *o++ = ' ';
      s++;
    } else {
      *o++ = *s++;
    }
  }
  *o = 0;
}

// ---------- 웹 요청 처리 ----------
static const char INDEX_HTML[] = R"HTML(<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NOVA</title></head>
<body style="font-family:sans-serif;margin:12px">
<h3>NOVA camera</h3>
<img id="v" style="width:100%;max-width:640px;background:#ddd"><br><br>
<input id="c" placeholder="command" style="font-size:18px;width:60%">
<button onclick="send()" style="font-size:18px">send</button>
<pre id="r"></pre>
<script>
document.getElementById('v').src='http://'+location.hostname+':81/stream';
function send(){
  fetch('/cmd?c='+encodeURIComponent(document.getElementById('c').value))
    .then(function(r){return r.text()})
    .then(function(t){document.getElementById('r').textContent='mega: '+t});
}
</script></body></html>)HTML";

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = cameraOk ? esp_camera_fb_get() : NULL;
  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

static esp_err_t status_handler(httpd_req_t *req) {
  char out[LINE_MAX];
  copyLastLine(out);
  httpd_resp_set_type(req, "text/plain");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, out, strlen(out));
}

static esp_err_t cmd_handler(httpd_req_t *req) {
  char query[200];
  char val[LINE_MAX];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "c", val, sizeof(val)) != ESP_OK) {
    httpd_resp_send_404(req);
    return ESP_FAIL;
  }
  urlDecode(val);
  for (char *p = val; *p; p++) {         // 줄바꿈 같은 글자는 빈칸으로
    if ((unsigned char)*p < 32) *p = ' ';
  }
  Serial.print('>');                     // 메가로 보낸다
  Serial.print(val);
  Serial.print('\n');
  return status_handler(req);            // 답으로 메가의 마지막 줄을 돌려준다
}

#define PART_BOUNDARY "novaframe1234567890"
static const char *STREAM_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t *req) {
  if (!cameraOk) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  esp_err_t res = httpd_resp_set_type(req, STREAM_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char part[80];
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      res = ESP_FAIL;
      break;
    }
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) {
      int n = snprintf(part, sizeof(part), STREAM_PART, (unsigned int)fb->len);
      res = httpd_resp_send_chunk(req, part, n);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    }
    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;            // 보는 쪽이 끊으면 여기서 끝난다
  }
  return res;
}

void startServers() {
  // 주소 하나를 서버에 등록하는 작은 도우미
  auto addPage = [](httpd_handle_t server, const char *uri, esp_err_t (*handler)(httpd_req_t *)) {
    httpd_uri_t u = {};
    u.uri = uri;
    u.method = HTTP_GET;
    u.handler = handler;
    u.user_ctx = NULL;
    httpd_register_uri_handler(server, &u);
  };

  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  httpd_handle_t ctrlServer = NULL;
  cfg.server_port = 80;
  if (httpd_start(&ctrlServer, &cfg) == ESP_OK) {
    addPage(ctrlServer, "/", index_handler);
    addPage(ctrlServer, "/capture", capture_handler);
    addPage(ctrlServer, "/cmd", cmd_handler);
    addPage(ctrlServer, "/status", status_handler);
  }
  // 영상은 계속 보내느라 서버를 붙잡고 있으므로, 81번에 따로 연다
  httpd_handle_t streamServer = NULL;
  cfg.server_port = 81;
  cfg.ctrl_port = cfg.ctrl_port + 1;
  if (httpd_start(&streamServer, &cfg) == ESP_OK) {
    addPage(streamServer, "/stream", stream_handler);
  }
}

// ---------- 카메라 ----------
bool startCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAME_SIZE;
  config.jpeg_quality = JPEG_QUALITY;
  if (psramFound()) {
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;     // 항상 가장 새 장면을 준다 (밀림이 적다)
  } else {
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }
  if (esp_camera_init(&config) != ESP_OK) return false;

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, FLIP_VERTICAL ? 1 : 0);
    s->set_hmirror(s, MIRROR_HORIZONTAL ? 1 : 0);
  }
  return true;
}

// ---------- 와이파이 ----------
bool connectRouter() {
  if (strlen(WIFI_SSID) == 0) return false;
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                  // 절전을 끄면 영상이 덜 끊긴다
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 12000) {
    delay(250);
  }
  return WiFi.status() == WL_CONNECTED;
}

void announceIP() {
  Serial.print(">IP ");
  Serial.print(apMode ? WiFi.softAPIP() : WiFi.localIP());
  Serial.print(apMode ? " AP" : " STA");
  Serial.print(cameraOk ? " CAM_OK" : " CAM_FAIL");
  Serial.print('\n');
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);   // 전압이 잠깐 내려가도 꺼지지 않게
  Serial.begin(115200);
  Serial.setDebugOutput(false);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);            // 앞의 밝은 LED는 끈다

  cameraOk = startCamera();

  if (!connectRouter()) {
    apMode = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS);
    delay(300);
  }
  MDNS.begin("nova");                          // http://nova.local 로도 열 수 있다 (안 되면 숫자 주소로)
  startServers();
  announceIP();
  lastIpTime = millis();
}

void loop() {
  // 메가에서 오는 글자를 한 줄씩 모은다
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n') {
      rxBuf[rxLen] = 0;
      portENTER_CRITICAL(&lineMux);
      strncpy(lastLine, rxBuf, LINE_MAX);
      portEXIT_CRITICAL(&lineMux);
      rxLen = 0;
    } else if (ch != '\r' && rxLen < LINE_MAX - 1) {
      rxBuf[rxLen++] = ch;
    }
  }

  if (millis() - lastIpTime >= 10000) {
    lastIpTime = millis();
    announceIP();
  }
  delay(2);
}
