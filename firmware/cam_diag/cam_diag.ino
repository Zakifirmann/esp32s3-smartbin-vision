#include <Arduino.h>
#include "esp_camera.h"

struct CamPinPreset {
  const char* name;
  int pwdn;
  int reset;
  int xclk;
  int siod;
  int sioc;
  int y9;
  int y8;
  int y7;
  int y6;
  int y5;
  int y4;
  int y3;
  int y2;
  int vsync;
  int href;
  int pclk;
  int xclk_freq_hz;
};

// Primary: Standard generic ESP32-S3-N16R8 CAM (also matches Freenove / ESP32-S3-EYE).
// Fallbacks cover alternate ESP32-S3 camera board wirings.
static const CamPinPreset kPresets[] = {
  {
    "GENERIC_ESP32S3_N16R8",
    -1, -1, 15, 4, 5,
    16, 17, 18, 12, 10, 8, 9, 11,
    6, 7, 13, 20000000
  },
  {
    "ESP32S3_EYE_FREENOVE_10MHZ",
    -1, -1, 15, 4, 5,
    16, 17, 18, 12, 10, 8, 9, 11,
    6, 7, 13, 10000000
  },
  {
    "ESP32S3_CAM_LCD",
    -1, -1, 40, 17, 18,
    39, 41, 42, 12, 3, 14, 47, 13,
    21, 38, 11, 20000000
  },
  {
    "XIAO_ESP32S3_SENSE",
    -1, -1, 10, 40, 39,
    48, 11, 12, 14, 16, 18, 17, 15,
    38, 47, 13, 20000000
  }
};

static const size_t kNumPresets = sizeof(kPresets) / sizeof(kPresets[0]);
static int g_activePresetIdx = -1;

static camera_config_t buildConfig(const CamPinPreset& p, bool usePsram) {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = p.y2;
  config.pin_d1 = p.y3;
  config.pin_d2 = p.y4;
  config.pin_d3 = p.y5;
  config.pin_d4 = p.y6;
  config.pin_d5 = p.y7;
  config.pin_d6 = p.y8;
  config.pin_d7 = p.y9;
  config.pin_xclk = p.xclk;
  config.pin_pclk = p.pclk;
  config.pin_vsync = p.vsync;
  config.pin_href = p.href;
  config.pin_sccb_sda = p.siod;
  config.pin_sccb_scl = p.sioc;
  config.pin_pwdn = p.pwdn;
  config.pin_reset = p.reset;
  config.xclk_freq_hz = p.xclk_freq_hz;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;
  config.fb_count = usePsram ? 2 : 1;
  config.fb_location = usePsram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode = usePsram ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
  return config;
}

static void runDiagnostic() {
  Serial.println();
  Serial.println("=== ESP32-S3-CAM HARDWARE DIAGNOSTIC ===");
  Serial.printf("Chip Model: %s (Rev %d)\n", ESP.getChipModel(), ESP.getChipRevision());
  Serial.printf("Flash Size: %u bytes\n", ESP.getFlashChipSize());

  size_t psramSize = ESP.getPsramSize();
  bool hasPsram = psramFound() && psramSize > 0;
  Serial.printf("PSRAM Found: %s\n", hasPsram ? "YES" : "NO");
  Serial.printf("PSRAM Size: %u bytes (%.2f MB)\n", (unsigned int)psramSize, psramSize / (1024.0 * 1024.0));
  Serial.printf("Free PSRAM: %u bytes\n", (unsigned int)ESP.getFreePsram());

  if (g_activePresetIdx >= 0) {
    esp_camera_deinit();
    g_activePresetIdx = -1;
  }

  for (size_t i = 0; i < kNumPresets; i++) {
    const CamPinPreset& p = kPresets[i];
    Serial.printf("Probing preset [%u]: %s (XCLK=%d SIOD=%d SIOC=%d)...\n",
                  (unsigned int)i, p.name, p.xclk, p.siod, p.sioc);
    camera_config_t cfg = buildConfig(p, hasPsram);
    esp_err_t err = esp_camera_init(&cfg);
    if (err == ESP_OK) {
      g_activePresetIdx = (int)i;
      Serial.printf("PRESET_OK: %s\n", p.name);
      break;
    }
    Serial.printf("PRESET_FAIL: %s (err=0x%x)\n", p.name, (unsigned int)err);
    esp_camera_deinit();
    delay(100);
  }

  if (g_activePresetIdx < 0) {
    Serial.println("CAM_DIAG_ERROR: All camera presets failed!");
    return;
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor != nullptr) {
    Serial.printf("SENSOR_PID: 0x%04X (MIDH=0x%02X MIDL=0x%02X VER=0x%02X)\n",
                  sensor->id.PID, sensor->id.MIDH, sensor->id.MIDL, sensor->id.VER);
  } else {
    Serial.println("SENSOR_PID: UNKNOWN (sensor handle null)");
  }

  // Discard one warmup frame if using 2 frame buffers, then capture a QVGA JPEG frame.
  camera_fb_t* warmup = esp_camera_fb_get();
  if (warmup != nullptr) {
    esp_camera_fb_return(warmup);
  }
  delay(100);

  camera_fb_t* fb = esp_camera_fb_get();
  if (fb == nullptr) {
    Serial.println("JPEG_CAPTURE_FAIL: esp_camera_fb_get returned NULL");
    return;
  }

  Serial.printf("JPEG_CAPTURE_OK: width=%u height=%u format=%d bytes=%u\n",
                (unsigned int)fb->width,
                (unsigned int)fb->height,
                (int)fb->format,
                (unsigned int)fb->len);
  esp_camera_fb_return(fb);
  Serial.println("=== CAM_DIAG_COMPLETE ===");
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  runDiagnostic();
}

void loop() {
  if (Serial.available()) {
    char c = (char)Serial.read();
    if (c == 'r' || c == 'R') {
      runDiagnostic();
    }
  }
  delay(50);
}
