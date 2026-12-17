#include <Arduino.h>
#include <Wire.h>

// Wire-backed SCCB implementation for ESP32-S3-CAM OV3660 compatibility with
// Arduino-ESP32 3.3.13 (sccb-ng fails on OV3660 software reset / 10ms settle).
extern "C" {

static bool s_wireInit = false;
static TwoWire* s_wire = &Wire;
static int s_sdaPin = -1;
static int s_sclPin = -1;
static const uint32_t kSccbFreqHz = 100000;

static void resetWireBus() {
  if (s_sdaPin >= 0 && s_sclPin >= 0) {
    s_wire->end();
    delay(5);
    s_wire->begin(s_sdaPin, s_sclPin, kSccbFreqHz);
    s_wire->setTimeOut(100);
    s_wireInit = true;
  }
}

int SCCB_Init(int pin_sda, int pin_scl) {
  if (s_wireInit) {
    s_wire->end();
    s_wireInit = false;
  }
  s_wire = &Wire;
  s_sdaPin = pin_sda;
  s_sclPin = pin_scl;
  if (!s_wire->begin(pin_sda, pin_scl, kSccbFreqHz)) {
    return -1;
  }
  s_wire->setTimeOut(100);
  s_wireInit = true;
  return 0;
}

int SCCB_Use_Port(int sccb_i2c_port) {
  s_wire = (sccb_i2c_port == 1) ? &Wire1 : &Wire;
  s_wireInit = true;
  return 0;
}

int SCCB_Deinit(void) {
  if (s_wireInit) {
    s_wire->end();
    s_wireInit = false;
  }
  return 0;
}

int SCCB_Probe(uint8_t slv_addr) {
  if (!s_wireInit) return -1;
  s_wire->beginTransmission(slv_addr);
  uint8_t err = s_wire->endTransmission(true);
  return (err == 0) ? 0 : 0x105;  // ESP_OK : ESP_ERR_NOT_FOUND
}

uint8_t SCCB_Read(uint8_t slv_addr, uint8_t reg) {
  if (!s_wireInit) return 0;
  s_wire->beginTransmission(slv_addr);
  s_wire->write(reg);
  if (s_wire->endTransmission(true) != 0) {
    return 0;
  }
  if (s_wire->requestFrom(slv_addr, (uint8_t)1) != 1) {
    return 0;
  }
  return (uint8_t)s_wire->read();
}

int SCCB_Write(uint8_t slv_addr, uint8_t reg, uint8_t data) {
  if (!s_wireInit) return -1;
  for (int attempt = 0; attempt < 4; attempt++) {
    s_wire->beginTransmission(slv_addr);
    s_wire->write(reg);
    s_wire->write(data);
    if (s_wire->endTransmission(true) == 0) {
      delayMicroseconds(200);
      return 0;
    }
    resetWireBus();
  }
  Serial.printf("SCCB_Write FAIL addr=0x%02X reg=0x%02X\n", slv_addr, reg);
  return -1;
}

uint8_t SCCB_Read16(uint8_t slv_addr, uint16_t reg) {
  if (!s_wireInit) return 0;
  for (int attempt = 0; attempt < 4; attempt++) {
    s_wire->beginTransmission(slv_addr);
    s_wire->write((uint8_t)(reg >> 8));
    s_wire->write((uint8_t)(reg & 0xFF));
    if (s_wire->endTransmission(true) == 0 && s_wire->requestFrom(slv_addr, (uint8_t)1) == 1) {
      delayMicroseconds(200);
      return (uint8_t)s_wire->read();
    }
    resetWireBus();
  }
  Serial.printf("SCCB_Read16 FAIL addr=0x%02X reg=0x%04X\n", slv_addr, reg);
  return 0;
}

int SCCB_Write16(uint8_t slv_addr, uint16_t reg, uint8_t data) {
  if (!s_wireInit) return -1;
  uint8_t lastErr = 0;
  for (int attempt = 0; attempt < 5; attempt++) {
    s_wire->beginTransmission(slv_addr);
    s_wire->write((uint8_t)(reg >> 8));
    s_wire->write((uint8_t)(reg & 0xFF));
    s_wire->write(data);
    lastErr = s_wire->endTransmission(true);
    if (lastErr == 0) {
      // OV3660 needs extra settle time after software reset (0x3008 = 0x82)
      if (reg == 0x3008 && (data & 0x80)) {
        delay(100);
      } else {
        delayMicroseconds(200);
      }
      return 0;
    }
    resetWireBus();
  }
  Serial.printf("SCCB_Write16 FAIL addr=0x%02X reg=0x%04X data=0x%02X err=%u\n",
                slv_addr, reg, data, lastErr);
  return -1;
}

uint16_t SCCB_Read_Addr16_Val16(uint8_t slv_addr, uint16_t reg) {
  if (!s_wireInit) return 0;
  s_wire->beginTransmission(slv_addr);
  s_wire->write((uint8_t)(reg >> 8));
  s_wire->write((uint8_t)(reg & 0xFF));
  if (s_wire->endTransmission(true) != 0) {
    return 0;
  }
  if (s_wire->requestFrom(slv_addr, (uint8_t)2) != 2) {
    return 0;
  }
  uint16_t hi = s_wire->read();
  uint16_t lo = s_wire->read();
  return (hi << 8) | lo;
}

int SCCB_Write_Addr16_Val16(uint8_t slv_addr, uint16_t reg, uint16_t data) {
  if (!s_wireInit) return -1;
  s_wire->beginTransmission(slv_addr);
  s_wire->write((uint8_t)(reg >> 8));
  s_wire->write((uint8_t)(reg & 0xFF));
  s_wire->write((uint8_t)(data >> 8));
  s_wire->write((uint8_t)(data & 0xFF));
  return (s_wire->endTransmission(true) == 0) ? 0 : -1;
}

}  // extern "C"
