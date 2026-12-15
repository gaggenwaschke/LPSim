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

  void close();
  bool isOpen() const { return out_.is_open(); }

 private:
  struct EdgeGeom {
    double lonU = 0.0;
    double latU = 0.0;
    double dLon = 0.0;
    double dLat = 0.0;
    float invLen = 0.0f;
    bool valid = false;
  };

  void ensureEdgeGeom(
      const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
          laneMapNumToEdgeDescSP);

  std::ofstream out_;
  std::vector<double> nodeLon_;
  std::vector<double> nodeLat_;
  std::vector<EdgeGeom> edgeGeom_;
  bool edgeGeomReady_ = false;
  std::vector<int32_t> ids_;
  std::vector<double> lons_;
  std::vector<double> lats_;
  std::vector<float> speeds_;
  std::vector<char> buf_;
};

}  // namespace LC

#endif  // LC_LIVE_VIZ_H
