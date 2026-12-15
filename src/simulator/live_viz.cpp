#include "live_viz.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>

namespace LC {

namespace {

std::vector<std::string> splitCsv(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream ss(line);
  std::string field;
  while (std::getline(ss, field, ',')) {
    fields.push_back(field);
  }
  return fields;
}

}  // namespace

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
  const std::string nodeFileName = networkPath + "nodes.csv";
  std::ifstream nodes(nodeFileName);
  if (!nodes) {
    std::cerr << "LiveViz: cannot open " << nodeFileName << std::endl;
    return false;
  }

  std::string header;
  std::getline(nodes, header);
  const std::vector<std::string> headerFields = splitCsv(header);
  int osmidCol = -1, xCol = -1, yCol = -1, indexCol = -1;
  for (int i = 0; i < static_cast<int>(headerFields.size()); ++i) {
    const std::string& h = headerFields[i];
    if (h == "osmid") osmidCol = i;
    else if (h == "x") xCol = i;
    else if (h == "y") yCol = i;
    else if (h == "index") indexCol = i;
  }
  if (xCol < 0 || yCol < 0) {
    std::cerr << "LiveViz: nodes.csv missing x/y columns" << std::endl;
    return false;
  }

  long maxIndex = -1;
  struct Row {
    long idx;
    double lon, lat;
  };
  std::vector<Row> rows;
  std::string line;
  long autoIndex = 0;
  while (std::getline(nodes, line)) {
    if (line.empty()) continue;
    const std::vector<std::string> f = splitCsv(line);
    if (static_cast<int>(f.size()) <= std::max(xCol, yCol)) continue;
    Row r;
    r.lon = std::stod(f[xCol]);
    r.lat = std::stod(f[yCol]);
    if (indexCol >= 0 && static_cast<int>(f.size()) > indexCol &&
        !f[indexCol].empty()) {
      r.idx = std::stol(f[indexCol]);
    } else {
      r.idx = autoIndex;
    }
    ++autoIndex;
    maxIndex = std::max(maxIndex, r.idx);
    rows.push_back(r);
  }
  if (rows.empty()) {
    std::cerr << "LiveViz: no nodes in " << nodeFileName << std::endl;
    return false;
  }

  nodeLon_.assign(maxIndex + 1, 0.0);
  nodeLat_.assign(maxIndex + 1, 0.0);
  for (const Row& r : rows) {
    nodeLon_[r.idx] = r.lon;
    nodeLat_[r.idx] = r.lat;
  }

  out_.open(outPath, std::ios::out | std::ios::trunc);
  if (!out_) {
    std::cerr << "LiveViz: cannot open output file " << outPath << std::endl;
    return false;
  }
  std::cout << "LiveViz: writing frames to " << outPath << std::endl;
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
  for (const auto& kv : laneMapNumToEdgeDescSP) {
    const abm::Graph::Edge& edge = *(kv.second);
    const long u = edge.first.first;
    const long w = edge.first.second;
    if (u < 0 || w < 0 || u >= static_cast<long>(nodeLon_.size()) ||
        w >= static_cast<long>(nodeLon_.size())) {
      continue;
    }
    EdgeGeom& geom = edgeGeom_[kv.first];
    geom.lonU = nodeLon_[u];
    geom.latU = nodeLat_[u];
    geom.dLon = nodeLon_[w] - nodeLon_[u];
    geom.dLat = nodeLat_[w] - nodeLat_[u];
    geom.invLen = edge.second.length > 1e-3f
                      ? 1.0f / edge.second.length
                      : 0.0f;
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

  ids_.clear();
  lons_.clear();
  lats_.clear();
  speeds_.clear();
  if (ids_.capacity() < vehicles.size()) {
    const size_t capacity = vehicles.size();
    ids_.reserve(capacity);
    lons_.reserve(capacity);
    lats_.reserve(capacity);
    speeds_.reserve(capacity);
  }

  for (const LiveVizVehicle& v : vehicles) {
    if (v.indexPathCurr >= allPathsInEdgesCUDAFormat.size()) continue;
    const uint laneMapNum = allPathsInEdgesCUDAFormat[v.indexPathCurr];
    if (laneMapNum >= edgeGeom_.size()) continue;
    const EdgeGeom& geom = edgeGeom_[laneMapNum];
    if (!geom.valid) continue;
    const float t = std::min(1.0f, std::max(0.0f, v.posInLaneM * geom.invLen));
    ids_.push_back(v.id);
    lons_.push_back(geom.lonU + t * geom.dLon);
    lats_.push_back(geom.latU + t * geom.dLat);
    speeds_.push_back(v.v);
  }

  const uint32_t count = static_cast<uint32_t>(ids_.size());
  const uint32_t payloadBytes = count * (4 + 8 + 8 + 4);
  const size_t headerBytes = 4 + 4 + 8 + 4 + 4;

  buf_.resize(headerBytes + payloadBytes);
  char* p = buf_.data();
  const uint32_t magic = 0x5653504C;  // 'LPSV' little-endian
  const uint32_t version = 1;
  const double t64 = static_cast<double>(simTime);
  std::memcpy(p, &magic, 4); p += 4;
  std::memcpy(p, &version, 4); p += 4;
  std::memcpy(p, &t64, 8); p += 8;
  std::memcpy(p, &count, 4); p += 4;
  std::memcpy(p, &payloadBytes, 4); p += 4;
  if (count > 0) {
    std::memcpy(p, ids_.data(), ids_.size() * 4); p += ids_.size() * 4;
    std::memcpy(p, lons_.data(), lons_.size() * 8); p += lons_.size() * 8;
    std::memcpy(p, lats_.data(), lats_.size() * 8); p += lats_.size() * 8;
    std::memcpy(p, speeds_.data(), speeds_.size() * 4);
  }
  out_.write(buf_.data(), static_cast<std::streamsize>(buf_.size()));
  out_.flush();
}

void LiveVizWriter::close() {
  if (out_.is_open()) out_.close();
}

}  // namespace LC
