#pragma once
#ifndef LC_LIVE_VIZ_VEHICLE_H
#define LC_LIVE_VIZ_VEHICLE_H

#include <cstdint>

namespace LC {

struct LiveVizVehicle {
  int32_t id;
  uint32_t indexPathCurr;
  float posInLaneM;
  float v;
};

}  // namespace LC

#endif  // LC_LIVE_VIZ_VEHICLE_H
