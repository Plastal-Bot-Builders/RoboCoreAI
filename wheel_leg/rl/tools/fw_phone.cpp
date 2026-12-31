// The board's own code (firmware/test/robot3d.cpp, used unchanged) with a pretend phone's drive stick, for pass_test.py.
// The start and the order of the ticks are those of firmware/test/drive_test.cpp and pretend.h's run().
//   c++ -std=c++17 -O2 -w -shared -fPIC -I <firmware/test> tools/fw_phone.cpp -o <lib>
#include "robot3d.cpp"
extern "C" {
void fw_phone_start(int seed) { fw_start(seed); joins(); }
void fw_tell(const char* text) { tell(text); }
void phone_stick(int on, float v, float t) { phone.stick = on; phone.v = v; phone.t = t; }     // m/s, rad/s, 10 a second
int fw_phone_ms(const float* acc, const float* gyr, const int* enc, double bat) {
  clockMs = (uint32_t)(tms + 1); if (onlyBalance) Solo::byButton = false; phoneTick(); wirelessTick();
  return fw_ms(acc, gyr, enc, 0, bat); }
}
