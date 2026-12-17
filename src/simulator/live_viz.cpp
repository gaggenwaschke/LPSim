#include "live_viz.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace LC {

LiveVizPacer::LiveVizPacer(float maxFps)
    : minIntervalS_(maxFps > 0.0f ? 1.0 / static_cast<double>(maxFps) : 0.0) {}

bool LiveVizPacer::shouldEmit(double nowSeconds) {
  if (minIntervalS_ <= 0.0) return true;
  if (hasEmitted_ && nowSeconds - lastEmitS_ < minIntervalS_) return false;
  hasEmitted_ = true;
  lastEmitS_ = nowSeconds;
  return true;
}

bool LiveVizWriter::open(const std::string& networkPath,
                         const std::string& outPath) {
  (void)networkPath;
  out_.open(outPath, std::ios::out | std::ios::trunc);
  if (!out_) {
    std::cerr << "LiveViz: cannot open output file " << outPath << std::endl;
    return false;
  }
  std::cout << "LiveViz: writing segment frames to " << outPath << std::endl;
  return true;
}

void LiveVizWriter::writeFrame(
    float simTime, const std::vector<B18TrafficVehicle>& vehicles,
    const std::vector<uint>& allPathsInEdgesCUDAFormat,
    const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
        laneMapNumToEdgeDescSP) {
  std::vector<LiveVizVehicle> compact;
  compact.reserve(vehicles.size());
  for (const B18TrafficVehicle& v : vehicles) {
    if (v.active != 1) continue;
    compact.push_back({static_cast<int32_t>(v.id), v.indexPathCurr,
                       v.posInLaneM, v.v});
  }
  writeFrame(simTime, compact, allPathsInEdgesCUDAFormat,
             laneMapNumToEdgeDescSP);
}

void LiveVizWriter::ensureEdgeGeom(
    const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
        laneMapNumToEdgeDescSP) {
  if (edgeGeomReady_) return;
  uint maxLaneMapNum = 0;
  for (const auto& kv : laneMapNumToEdgeDescSP) {
    maxLaneMapNum = std::max(maxLaneMapNum, kv.first);
  }
  edgeGeom_.assign(static_cast<size_t>(maxLaneMapNum) + 1, EdgeGeom{});
  edgeSpeedSum_.assign(static_cast<size_t>(maxLaneMapNum) + 1, 0.0f);
  edgeCount_.assign(static_cast<size_t>(maxLaneMapNum) + 1, 0);
  for (const auto& kv : laneMapNumToEdgeDescSP) {
    const abm::Graph::Edge& edge = *(kv.second);
    if (edge.second.edge_id < 0) continue;
    EdgeGeom& geom = edgeGeom_[kv.first];
    geom.edgeId = static_cast<uint32_t>(edge.second.edge_id);
    geom.valid = true;
  }
  edgeGeomReady_ = true;
}

void LiveVizWriter::writeFrame(
    float simTime, const std::vector<LiveVizVehicle>& vehicles,
    const std::vector<uint>& allPathsInEdgesCUDAFormat,
    const std::map<uint, std::shared_ptr<abm::Graph::Edge>>&
        laneMapNumToEdgeDescSP) {
  if (!out_.is_open()) return;
  ensureEdgeGeom(laneMapNumToEdgeDescSP);

  activeEdges_.clear();
  if (activeEdges_.capacity() < vehicles.size()) {
    activeEdges_.reserve(vehicles.size());
  }

  for (const LiveVizVehicle& v : vehicles) {
    if (v.indexPathCurr >= allPathsInEdgesCUDAFormat.size()) continue;
    const uint laneMapNum = allPathsInEdgesCUDAFormat[v.indexPathCurr];
    if (laneMapNum >= edgeGeom_.size()) continue;
    const EdgeGeom& geom = edgeGeom_[laneMapNum];
    if (!geom.valid) continue;
    if (edgeCount_[laneMapNum] == 0) activeEdges_.push_back(laneMapNum);
    edgeCount_[laneMapNum] += 1;
    edgeSpeedSum_[laneMapNum] += std::max(0.0f, v.v);
  }

  const uint32_t count = static_cast<uint32_t>(activeEdges_.size());
  segmentIds_.resize(count);
  segmentSpeeds_.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint laneMapNum = activeEdges_[i];
    segmentIds_[i] = edgeGeom_[laneMapNum].edgeId;
    segmentSpeeds_[i] =
        edgeSpeedSum_[laneMapNum] / static_cast<float>(edgeCount_[laneMapNum]);
    edgeCount_[laneMapNum] = 0;
    edgeSpeedSum_[laneMapNum] = 0.0f;
  }

  const uint32_t activeAgents = static_cast<uint32_t>(vehicles.size());
  const uint32_t payloadBytes = 8 + count * (4 + 4);
  const size_t headerBytes = 4 + 4 + 8 + 4 + 4;

  buf_.resize(headerBytes + payloadBytes);
  char* p = buf_.data();
  const uint32_t magic = 0x5653504C;  // 'LPSV' little-endian
  const uint32_t version = 4;
  const double t64 = static_cast<double>(simTime);
  const float timeStepS = timeStepS_;
  std::memcpy(p, &magic, 4); p += 4;
  std::memcpy(p, &version, 4); p += 4;
  std::memcpy(p, &t64, 8); p += 8;
  std::memcpy(p, &count, 4); p += 4;
  std::memcpy(p, &payloadBytes, 4); p += 4;
  std::memcpy(p, &activeAgents, 4); p += 4;
  std::memcpy(p, &timeStepS, 4); p += 4;
  if (count > 0) {
    std::memcpy(p, segmentIds_.data(), segmentIds_.size() * 4);
    p += segmentIds_.size() * 4;
    std::memcpy(p, segmentSpeeds_.data(), segmentSpeeds_.size() * 4);
  }
  out_.write(buf_.data(), static_cast<std::streamsize>(buf_.size()));
  out_.flush();
}

void LiveVizWriter::close() {
  if (out_.is_open()) out_.close();
}

}  // namespace LC
