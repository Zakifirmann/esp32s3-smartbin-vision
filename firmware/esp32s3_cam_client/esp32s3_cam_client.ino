#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include "esp_camera.h"
#include "secrets.h"

// Verified GENERIC_ESP32S3_N16R8 pinout from Step A (OV3660 PID=0x3660)
#define PWDN_GPIO_NUM   -1
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM   15
#define SIOD_GPIO_NUM    4
#define SIOC_GPIO_NUM    5
#define Y9_GPIO_NUM     16
#define Y8_GPIO_NUM     17
#define Y7_GPIO_NUM     18
#define Y6_GPIO_NUM     12
#define Y5_GPIO_NUM     10
#define Y4_GPIO_NUM      8
#define Y3_GPIO_NUM      9
#define Y2_GPIO_NUM     11
#define VSYNC_GPIO_NUM   6
#define HREF_GPIO_NUM    7
#define PCLK_GPIO_NUM   13

#define BOOT_BTN_PIN           0
#define BTN_DEBOUNCE_MS       50UL
#define BTN_LONG_PRESS_MS    800UL
#define AUTO_CAPTURE_MS     1500UL
#define BASE_BACKOFF_MS     2000UL
#define MAX_BACKOFF_MS     16000UL
#define HTTP_TIMEOUT_MS     8000UL
#define WIFI_BOOT_TIMEOUT_MS 15000UL

enum SystemState {
  STATE_IDLE,
  STATE_CAPTURE,
  STATE_UPLOAD,
  STATE_SHOW_STATUS,
  STATE_ERROR_BACKOFF
};

enum UploadMode {
  MODE_PREDICT,
  MODE_CAPTURE_LABEL
};

struct ParsedUrl {
  String host;
  uint16_t port;
  String basePath;
  bool valid;
};

static SystemState g_state = STATE_IDLE;
static UploadMode g_uploadMode = MODE_PREDICT;
static String g_captureLabel = "";
static bool g_autoCapture = false;
static unsigned long g_lastAutoMs = 0;

static unsigned long g_backoffMs = BASE_BACKOFF_MS;
static unsigned long g_backoffStartMs = 0;
static String g_lastError = "";

static int g_lastHttpStatus = 0;
static String g_lastJson = "";
static camera_fb_t* g_fb = nullptr;
static bool g_cameraReady = false;

// Button debounce & short/long press state
static int g_btnLastRaw = HIGH;
static int g_btnStable = HIGH;
static unsigned long g_btnLastChangeMs = 0;
static unsigned long g_btnPressedAtMs = 0;
static bool g_btnLongHandled = false;

// Serial input buffer
static String g_serialLine = "";
static ParsedUrl g_serverUrl;

static const char* stateName(SystemState st) {
  switch (st) {
    case STATE_IDLE: return "IDLE";
    case STATE_CAPTURE: return "CAPTURE";
    case STATE_UPLOAD: return "UPLOAD";
    case STATE_SHOW_STATUS: return "SHOW_STATUS";
    case STATE_ERROR_BACKOFF: return "ERROR_BACKOFF";
    default: return "UNKNOWN";
  }
}

static void setState(SystemState next) {
  g_state = next;
  Serial.printf("STATE: %s\n", stateName(next));
}

static ParsedUrl parseServerUrl(const char* rawUrl) {
  ParsedUrl out;
  out.host = "";
  out.port = 80;
  out.basePath = "";
  out.valid = false;

  String s(rawUrl);
  s.trim();
  if (s.startsWith("http://")) {
    s = s.substring(7);
  } else if (s.startsWith("https://")) {
    // Plain WiFiClient expects HTTP on local LAN
    s = s.substring(8);
  }

  int slashIdx = s.indexOf('/');
  String hostPort = (slashIdx >= 0) ? s.substring(0, slashIdx) : s;
  out.basePath = (slashIdx >= 0) ? s.substring(slashIdx) : "";
  if (out.basePath == "/") {
    out.basePath = "";
  }

  int colonIdx = hostPort.indexOf(':');
  if (colonIdx >= 0) {
    out.host = hostPort.substring(0, colonIdx);
    long p = hostPort.substring(colonIdx + 1).toInt();
    out.port = (p > 0 && p <= 65535) ? (uint16_t)p : 80;
  } else {
    out.host = hostPort;
    out.port = 80;
  }
  out.valid = out.host.length() > 0;
  return out;
}

static bool initCamera() {
  size_t psramSize = ESP.getPsramSize();
  bool hasPsram = psramFound() && psramSize > 0;
  Serial.printf("PSRAM: %s (%u bytes)\n", hasPsram ? "YES" : "NO", (unsigned int)psramSize);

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
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;
  config.fb_count = hasPsram ? 2 : 1;
  config.fb_location = hasPsram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode = hasPsram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("CAMERA_INIT_FAIL: err=0x%x\n", (unsigned int)err);
    esp_camera_deinit();
    return false;
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor != nullptr) {
    Serial.printf("CAMERA_OK: preset=GENERIC_ESP32S3_N16R8 PID=0x%04X\n", sensor->id.PID);
  }
  return true;
}

static bool connectWiFi(unsigned long timeoutMs) {
  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("WIFI_CONNECTING: SSID=\"%s\"\n", WIFI_SSID);

  unsigned long startMs = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startMs) < timeoutMs) {
    delay(250);
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("WIFI_CONNECTED: SSID=\"%s\" IP=%s RSSI=%d\n",
                  WIFI_SSID,
                  WiFi.localIP().toString().c_str(),
                  WiFi.RSSI());
    return true;
  }

  Serial.printf("WIFI_CONNECT_TIMEOUT: status=%d\n", (int)WiFi.status());
  return false;
}

static void releaseFrameBuffer() {
  if (g_fb != nullptr) {
    esp_camera_fb_return(g_fb);
    g_fb = nullptr;
  }
}

static String extractJsonField(const String& json, const char* key) {
  String quotedKey = String("\"") + key + "\"";
  int keyIdx = json.indexOf(quotedKey);
  if (keyIdx < 0) return "";
  int colonIdx = json.indexOf(':', keyIdx + quotedKey.length());
  if (colonIdx < 0) return "";

  int i = colonIdx + 1;
  while (i < (int)json.length() && (json[i] == ' ' || json[i] == '\t')) {
    i++;
  }
  if (i >= (int)json.length()) return "";

  if (json[i] == '"') {
    int endIdx = json.indexOf('"', i + 1);
    if (endIdx < 0) return "";
    return json.substring(i + 1, endIdx);
  }

  int endIdx = i;
  while (endIdx < (int)json.length() &&
         json[endIdx] != ',' &&
         json[endIdx] != '}' &&
         json[endIdx] != ']') {
    endIdx++;
  }
  String val = json.substring(i, endIdx);
  val.trim();
  return val;
}

static bool postMultipartJpeg(const String& endpointPath,
                              const uint8_t* jpegBuf,
                              size_t jpegLen,
                              int& outStatus,
                              String& outBody,
                              String& outErr) {
  outStatus = 0;
  outBody = "";
  outErr = "";

  if (!g_serverUrl.valid) {
    outErr = "Invalid SERVER_BASE_URL";
    return false;
  }
  if (WiFi.status() != WL_CONNECTED) {
    outErr = "Wi-Fi not connected";
    return false;
  }

  WiFiClient client;
  client.setTimeout(HTTP_TIMEOUT_MS / 1000);
  if (!client.connect(g_serverUrl.host.c_str(), g_serverUrl.port, 3000)) {
    outErr = String("TCP connect failed to ") + g_serverUrl.host + ":" + String(g_serverUrl.port);
    return false;
  }

  const String boundary = "----SmartBinBoundary7MA4YWxkTrZu0gW";
  String devicePart =
    "--" + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"device_id\"\r\n\r\n" +
    String(DEVICE_ID) + "\r\n";

  String fileHeader =
    "--" + boundary + "\r\n"
    "Content-Disposition: form-data; name=\"file\"; filename=\"frame.jpg\"\r\n"
    "Content-Type: image/jpeg\r\n\r\n";

  String closing = "\r\n--" + boundary + "--\r\n";

  size_t totalContentLen =
    devicePart.length() + fileHeader.length() + jpegLen + closing.length();

  String fullPath = g_serverUrl.basePath + endpointPath;
  String reqHeaders =
    "POST " + fullPath + " HTTP/1.1\r\n"
    "Host: " + g_serverUrl.host + ":" + String(g_serverUrl.port) + "\r\n"
    "User-Agent: ESP32S3-SmartBin-Client/1.0\r\n"
    "Connection: close\r\n"
    "Content-Type: multipart/form-data; boundary=" + boundary + "\r\n"
    "Content-Length: " + String((unsigned int)totalContentLen) + "\r\n\r\n";

  client.print(reqHeaders);
  client.print(devicePart);
  client.print(fileHeader);

  // Stream JPEG payload in chunks
  size_t sent = 0;
  const size_t kChunkSize = 2048;
  while (sent < jpegLen) {
    size_t toWrite = jpegLen - sent;
    if (toWrite > kChunkSize) toWrite = kChunkSize;
    size_t written = client.write(jpegBuf + sent, toWrite);
    if (written == 0) {
      client.stop();
      outErr = "Socket write failed during JPEG upload";
      return false;
    }
    sent += written;
  }
  client.print(closing);

  // Read HTTP status line
  unsigned long waitStart = millis();
  while (!client.available() && client.connected() && (millis() - waitStart) < HTTP_TIMEOUT_MS) {
    delay(10);
  }
  if (!client.available()) {
    client.stop();
    outErr = "HTTP response timeout";
    return false;
  }

  String statusLine = client.readStringUntil('\n');
  statusLine.trim();
  int sp1 = statusLine.indexOf(' ');
  if (sp1 >= 0) {
    outStatus = statusLine.substring(sp1 + 1).toInt();
  }

  // Consume response headers
  int contentLength = -1;
  while (client.connected() || client.available()) {
    String headerLine = client.readStringUntil('\n');
    String lower = headerLine;
    lower.toLowerCase();
    if (lower.startsWith("content-length:")) {
      contentLength = lower.substring(15).toInt();
    }
    if (headerLine == "\r" || headerLine.length() == 0) {
      break;
    }
  }

  // Read response body
  unsigned long bodyStart = millis();
  while ((client.connected() || client.available()) && (millis() - bodyStart) < HTTP_TIMEOUT_MS) {
    while (client.available()) {
      outBody += (char)client.read();
      if (contentLength >= 0 && (int)outBody.length() >= contentLength) {
        break;
      }
    }
    if (contentLength >= 0 && (int)outBody.length() >= contentLength) break;
    if (!client.connected() && !client.available()) break;
    delay(5);
  }
  client.stop();
  outBody.trim();

  if (outStatus < 200 || outStatus >= 300) {
    outErr = String("HTTP error ") + String(outStatus) + ": " + outBody;
    return false;
  }
  return true;
}

static bool isValidLabel(const String& label) {
  return label == "cardboard" || label == "metal" || label == "paper" || label == "plastic";
}

static void triggerPredict() {
  if (g_state != STATE_IDLE) {
    Serial.printf("BUSY: ignoring trigger in STATE: %s\n", stateName(g_state));
    return;
  }
  g_uploadMode = MODE_PREDICT;
  g_captureLabel = "";
  setState(STATE_CAPTURE);
}

static void triggerSave(const String& label) {
  if (g_state != STATE_IDLE) {
    Serial.printf("BUSY: ignoring save command in STATE: %s\n", stateName(g_state));
    return;
  }
  if (!isValidLabel(label)) {
    Serial.printf("INVALID_LABEL: '%s' (expected cardboard|metal|paper|plastic)\n", label.c_str());
    return;
  }
  g_uploadMode = MODE_CAPTURE_LABEL;
  g_captureLabel = label;
  setState(STATE_CAPTURE);
}

static void handleSerialCommand(String cmd) {
  cmd.trim();
  cmd.toLowerCase();
  if (cmd.length() == 0) return;

  if (cmd == "c") {
    Serial.println("CMD: capture -> /predict");
    triggerPredict();
  } else if (cmd.startsWith("save ")) {
    String label = cmd.substring(5);
    label.trim();
    Serial.printf("CMD: save -> /capture?label=%s\n", label.c_str());
    triggerSave(label);
  } else if (cmd == "auto") {
    g_autoCapture = !g_autoCapture;
    g_lastAutoMs = millis();
    Serial.printf("AUTO_CAPTURE: %s (interval=%lu ms)\n",
                  g_autoCapture ? "ON" : "OFF", AUTO_CAPTURE_MS);
  } else if (cmd == "status") {
    Serial.printf("STATUS: state=%s wifi=%s ip=%s auto=%s server=%s\n",
                  stateName(g_state),
                  (WiFi.status() == WL_CONNECTED) ? "CONNECTED" : "DISCONNECTED",
                  WiFi.localIP().toString().c_str(),
                  g_autoCapture ? "ON" : "OFF",
                  SERVER_BASE_URL);
  } else if (cmd == "help") {
    Serial.println("Commands: 'c' (/predict), 'save <cardboard|metal|paper|plastic>' (/capture), 'auto' (toggle 1.5s loop), 'status'");
    Serial.println("BOOT button (GPIO 0): short press (<800 ms) = single /predict, long press (>=800 ms) = toggle AUTO");
  } else {
    Serial.printf("UNKNOWN_CMD: '%s' (send 'help' for commands)\n", cmd.c_str());
  }
}

static void pollInputs() {
  // Serial line commands
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\r' || ch == '\n') {
      if (g_serialLine.length() > 0) {
        handleSerialCommand(g_serialLine);
        g_serialLine = "";
      }
    } else if (g_serialLine.length() < 128) {
      g_serialLine += ch;
    }
  }

  // BOOT button (GPIO 0 active-low with debounce: short <800ms = predict, long >=800ms = toggle auto)
  int raw = digitalRead(BOOT_BTN_PIN);
  unsigned long now = millis();
  if (raw != g_btnLastRaw) {
    g_btnLastChangeMs = now;
    g_btnLastRaw = raw;
  }
  if ((now - g_btnLastChangeMs) >= BTN_DEBOUNCE_MS && raw != g_btnStable) {
    g_btnStable = raw;
    if (g_btnStable == LOW) {
      g_btnPressedAtMs = now;
      g_btnLongHandled = false;
    } else if (!g_btnLongHandled) {
      unsigned long heldMs = now - g_btnPressedAtMs;
      Serial.printf("TRIGGER: BOOT short press (%lu ms)\n", heldMs);
      triggerPredict();
    }
  }
  if (g_btnStable == LOW && !g_btnLongHandled && (now - g_btnPressedAtMs) >= BTN_LONG_PRESS_MS) {
    g_btnLongHandled = true;
    g_autoCapture = !g_autoCapture;
    g_lastAutoMs = now;
    Serial.printf("TRIGGER: BOOT long press (>= %lu ms)\n", BTN_LONG_PRESS_MS);
    Serial.printf("AUTO_CAPTURE: %s (interval=%lu ms)\n",
                  g_autoCapture ? "ON" : "OFF", AUTO_CAPTURE_MS);
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("=== ESP32-S3-CAM SMARTBIN CLIENT ===");
  Serial.printf("Device ID: %s\n", DEVICE_ID);
  Serial.printf("Server URL: %s\n", SERVER_BASE_URL);

  pinMode(BOOT_BTN_PIN, INPUT_PULLUP);
  g_serverUrl = parseServerUrl(SERVER_BASE_URL);

  g_cameraReady = initCamera();
  if (!g_cameraReady) {
    Serial.println("FATAL: Camera init failed; retrying via ERROR_BACKOFF");
    g_lastError = "Camera init failed";
    g_backoffStartMs = millis();
    setState(STATE_ERROR_BACKOFF);
    return;
  }

  connectWiFi(WIFI_BOOT_TIMEOUT_MS);
  g_lastAutoMs = millis();
  setState(STATE_IDLE);
  Serial.println("Ready. Commands: c | save <class> | auto | status | help");
}

void loop() {
  pollInputs();

  switch (g_state) {
    case STATE_IDLE: {
      if (g_autoCapture && (millis() - g_lastAutoMs) >= AUTO_CAPTURE_MS) {
        g_lastAutoMs = millis();
        Serial.println("TRIGGER: auto-capture (1.5s)");
        triggerPredict();
      }
      break;
    }

    case STATE_CAPTURE: {
      releaseFrameBuffer();
      // Flush one stale buffered frame when double-buffering in PSRAM
      if (psramFound()) {
        camera_fb_t* stale = esp_camera_fb_get();
        if (stale != nullptr) {
          esp_camera_fb_return(stale);
        }
      }
      g_fb = esp_camera_fb_get();
      if (g_fb == nullptr || g_fb->len == 0) {
        releaseFrameBuffer();
        g_lastError = "Camera frame capture failed";
        g_backoffStartMs = millis();
        setState(STATE_ERROR_BACKOFF);
        break;
      }
      Serial.printf("CAPTURED: %ux%u JPEG (%u bytes)\n",
                    (unsigned int)g_fb->width,
                    (unsigned int)g_fb->height,
                    (unsigned int)g_fb->len);
      setState(STATE_UPLOAD);
      break;
    }

    case STATE_UPLOAD: {
      if (g_fb == nullptr) {
        g_lastError = "Missing frame buffer in UPLOAD";
        g_backoffStartMs = millis();
        setState(STATE_ERROR_BACKOFF);
        break;
      }

      String path;
      if (g_uploadMode == MODE_CAPTURE_LABEL) {
        path = String("/capture?label=") + g_captureLabel;
      } else {
        path = "/predict";
      }

      Serial.printf("UPLOADING: POST %s%s (%u bytes)...\n",
                    SERVER_BASE_URL, path.c_str(), (unsigned int)g_fb->len);

      String errMsg;
      bool ok = postMultipartJpeg(path, g_fb->buf, g_fb->len, g_lastHttpStatus, g_lastJson, errMsg);
      releaseFrameBuffer();

      if (!ok) {
        g_lastError = errMsg;
        g_backoffStartMs = millis();
        setState(STATE_ERROR_BACKOFF);
        break;
      }

      g_backoffMs = BASE_BACKOFF_MS;
      setState(STATE_SHOW_STATUS);
      break;
    }

    case STATE_SHOW_STATUS: {
      Serial.printf("HTTP_STATUS: %d\n", g_lastHttpStatus);
      Serial.printf("RESPONSE_JSON: %s\n", g_lastJson.c_str());

      if (g_uploadMode == MODE_PREDICT) {
        String cls = extractJsonField(g_lastJson, "predicted_class");
        String conf = extractJsonField(g_lastJson, "confidence");
        String ms = extractJsonField(g_lastJson, "inference_ms");
        String logId = extractJsonField(g_lastJson, "log_id");
        Serial.printf("PREDICTION: class=%s confidence=%s inference_ms=%s log_id=%s\n",
                      cls.c_str(), conf.c_str(), ms.c_str(), logId.c_str());
      } else {
        String lbl = extractJsonField(g_lastJson, "label");
        String cnt = extractJsonField(g_lastJson, "count_for_label");
        String saved = extractJsonField(g_lastJson, "saved_path");
        Serial.printf("CAPTURE_SAVED: label=%s count=%s path=%s\n",
                      lbl.c_str(), cnt.c_str(), saved.c_str());
      }

      setState(STATE_IDLE);
      break;
    }

    case STATE_ERROR_BACKOFF: {
      if (g_lastError.length() > 0) {
        Serial.printf("ERROR: %s (backoff %lu ms)\n", g_lastError.c_str(), g_backoffMs);
        g_lastError = "";
      }
      if ((millis() - g_backoffStartMs) >= g_backoffMs) {
        if (!g_cameraReady) {
          g_cameraReady = initCamera();
          if (!g_cameraReady) {
            g_lastError = "Camera init failed";
            g_backoffStartMs = millis();
            g_backoffMs = min(g_backoffMs * 2UL, MAX_BACKOFF_MS);
            break;
          }
        }
        if (WiFi.status() != WL_CONNECTED) {
          connectWiFi(5000);
        }
        g_backoffMs = BASE_BACKOFF_MS;
        setState(STATE_IDLE);
      }
      break;
    }
  }

  delay(10);
}
