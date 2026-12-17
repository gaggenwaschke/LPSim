#pragma once
#ifndef LC_LIVE_VIZ_H
#define LC_LIVE_VIZ_H

#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "lpsim/vehicle.h"
#include "live_viz_vehicle.h"
#include "sp/graph.h"

namespace LC {

class LiveVizPacer {
 public:
  explicit LiveVizPacer(float maxFps);
  bool shouldEmit(double nowSeconds);

 private:
  double minIntervalS_;
  double lastEmitS_ = 0.0;
  bool hasEmitted_ = false;
};

class LiveVizWriter {
 public:
  bool open(const std::string& networkPath, const std::string& outPath);

  void writeFrame(float simTime,
                  const std::vector<B18TrafficVehicle>& vehicles,
                  const std::vector<uint>& allPathsInEdgesCUDAFormat,
                  const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
                      laneMapNumToEdgeDescSP);

  void writeFrame(float simTime,
                  const std::vector<LiveVizVehicle>& vehicles,
                  const std::vector<uint>& allPathsInEdgesCUDAFormat,
                  const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
                      laneMapNumToEdgeDescSP);

  void setTimeStep(float timeStepS) { timeStepS_ = timeStepS; }
  void close();
  bool isOpen() const { return out_.is_open(); }

 private:
  struct EdgeGeom {
    uint32_t edgeId = 0;
    bool valid = false;
  };

  void ensureEdgeGeom(
      const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
          laneMapNumToEdgeDescSP);

  std::ofstream out_;
  std::vector<EdgeGeom> edgeGeom_;
  bool edgeGeomReady_ = false;
  std::vector<float> edgeSpeedSum_;
  std::vector<uint32_t> edgeCount_;
  std::vector<uint32_t> activeEdges_;
  std::vector<uint32_t> segmentIds_;
  std::vector<float> segmentSpeeds_;
  std::vector<char> buf_;
  float timeStepS_ = 0.0f;
};

}  // namespace LC

#endif  // LC_LIVE_VIZ_H
