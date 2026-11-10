// FS-iA6B receiver (iBUS) -> USB joystick, on an ESP32-S3.
//
// Lets a FlySky FS-i6 (which has no USB port) fly the simulator: the transmitter talks to
// its own receiver as it would on the drone, the receiver's iBUS output goes into this
// board, and the board shows up on the PC as a joystick with 8 axes (channels 1-8).
//
// NOT TESTED ON HARDWARE. The iBUS decoding mirrors src/drone_sim/input/ibus.py, which is
// tested against the format Betaflight reads (rx/ibus.c, telemetry/ibus_shared.c).
//
// Arduino IDE: board "ESP32S3 Dev Module" (or your board), Tools > USB Mode: "USB-OTG
// (TinyUSB)", USB CDC On Boot: Disabled. ESP32 Arduino core 2.0.x or 3.x.
//
// Wiring (see README.md): receiver iBUS servo port signal -> RX_PIN through a 1k/2k
// divider if the signal is above 3.3 V (measure it); receiver + and - to the board's
// 5V and GND. Bind the receiver to the transmitter first.

#include "USB.h"
#include "USBHID.h"

static const int RX_PIN = 4;          // any free GPIO
static const int LED_PIN = 48;        // the RGB LED on many S3 boards; -1 for none
static const uint32_t BAUD = 115200;  // iBUS
static const uint8_t FRAME_LEN = 32;
static const uint8_t COMMAND = 0x40;
static const uint32_t FRAME_GAP_US = 500;  // Betaflight IBUS_FRAME_GAP
static const uint32_t LOST_MS = 100;       // no valid frame this long: report failsafe
static const uint8_t REPORT_ID = 1;
static const int AXES = 8;

// A joystick with 8 signed 16-bit axes, -1000..1000 (X Y Z Rx Ry Rz Slider Dial).
static const uint8_t report_descriptor[] = {
    0x05, 0x01,        // Usage Page (Generic Desktop)
    0x09, 0x04,        // Usage (Joystick)
    0xA1, 0x01,        // Collection (Application)
    0x85, REPORT_ID,   //   Report ID
    0x09, 0x30, 0x09, 0x31, 0x09, 0x32, 0x09, 0x33,  // X Y Z Rx
    0x09, 0x34, 0x09, 0x35, 0x09, 0x36, 0x09, 0x37,  // Ry Rz Slider Dial
    0x16, 0x18, 0xFC,  //   Logical Minimum (-1000)
    0x26, 0xE8, 0x03,  //   Logical Maximum (1000)
    0x75, 0x10,        //   Report Size (16)
    0x95, AXES,        //   Report Count (8)
    0x81, 0x02,        //   Input (Data, Variable, Absolute)
    0xC0               // End Collection
};

USBHID HID;

class IbusJoystick : public USBHIDDevice {
 public:
  IbusJoystick() {
    static bool added = false;
    if (!added) {
      added = true;
      HID.addDevice(this, sizeof(report_descriptor));
    }
  }
  uint16_t _onGetDescriptor(uint8_t* buffer) override {
    memcpy(buffer, report_descriptor, sizeof(report_descriptor));
    return sizeof(report_descriptor);
  }
  bool send(const int16_t* axes) { return HID.SendReport(REPORT_ID, axes, AXES * 2); }
};

IbusJoystick joystick;

static uint8_t frame[FRAME_LEN];
static uint8_t pos = 0;
static uint32_t last_byte_us = 0;
static uint32_t last_good_ms = 0;
static int16_t axes[AXES];

static int16_t to_axis(uint16_t us) {  // 1000-2000 us -> -1000..1000
  int32_t v = 2 * ((int32_t)us - 1500);
  return (int16_t)(v < -1000 ? -1000 : (v > 1000 ? 1000 : v));
}

static bool frame_ok() {
  if (frame[0] != FRAME_LEN || frame[1] != COMMAND) return false;
  uint16_t sum = 0xFFFF;
  for (int i = 0; i < FRAME_LEN - 2; i++) sum -= frame[i];
  return sum == (uint16_t)(frame[30] | (frame[31] << 8));
}

static void on_frame() {
  for (int i = 0; i < AXES; i++) {
    uint16_t us = frame[2 + 2 * i] | ((frame[3 + 2 * i] & 0x0F) << 8);
    axes[i] = to_axis(us);
  }
  last_good_ms = millis();
  joystick.send(axes);
}

static void failsafe() {
  // As an FS-iA6B with failsafe set on CH3 only (see the README): roll, pitch and yaw
  // centred, the throttle at the bottom; the switches (CH5 and up) keep their last
  // positions, as the receiver keeps them, so a dropout does not flip arm or mode.
  for (int i = 0; i < 4; i++) axes[i] = 0;
  axes[2] = -1000;
  joystick.send(axes);
}

void setup() {
  for (int i = 0; i < AXES; i++) axes[i] = 0;
  axes[2] = -1000;  // throttle low until the receiver speaks
  Serial1.begin(BAUD, SERIAL_8N1, RX_PIN, -1);
  HID.begin();
  USB.begin();
  if (LED_PIN >= 0) pinMode(LED_PIN, OUTPUT);
}

void loop() {
  while (Serial1.available()) {
    uint8_t b = Serial1.read();
    uint32_t now = micros();
    if (now - last_byte_us > FRAME_GAP_US) pos = 0;  // a pause: a new frame starts
    last_byte_us = now;
    if (pos == 0 && b != FRAME_LEN) continue;
    frame[pos++] = b;
    if (pos == FRAME_LEN) {
      if (frame_ok()) on_frame();
      pos = 0;
    }
  }
  static uint32_t last_fs_ms = 0;
  uint32_t now_ms = millis();
  bool lost = now_ms - last_good_ms > LOST_MS;
  if (lost && now_ms - last_fs_ms > 20) {
    last_fs_ms = now_ms;
    failsafe();
  }
  if (LED_PIN >= 0) digitalWrite(LED_PIN, lost ? ((now_ms / 250) & 1) : HIGH);
}
