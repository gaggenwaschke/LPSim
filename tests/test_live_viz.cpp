#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "live_viz.h"

namespace fs = std::filesystem;

namespace {

int failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond \
                << std::endl;                                           \
      ++failures;                                                       \
    }                                                                   \
  } while (0)

std::vector<uint8_t> fromHex(const std::string& hex) {
  std::vector<uint8_t> out;
  out.reserve(hex.size() / 2);
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(
        static_cast<uint8_t>(std::stoul(hex.substr(i, 2), nullptr, 16)));
  }
  return out;
}

std::shared_ptr<abm::Graph::Edge> makeEdge(long u, long w, float length) {
  abm::EdgeProperties props{};
  props.length = length;
  props.lanes = 1.0f;
  props.max_speed_limit_mps = 20.0f;
  props.weight = static_cast<abm::graph::weight_t>(length);
  return std::make_shared<abm::Graph::Edge>(
      std::make_pair(std::make_pair(u, w), props));
}

LC::B18TrafficVehicle makeVehicle(int id, unsigned short active,
                                  unsigned int indexPathCurr, float posInLaneM,
                                  float speed) {
  LC::B18TrafficVehicle veh{};
  veh.id = id;
  veh.active = active;
  veh.indexPathCurr = indexPathCurr;
  veh.posInLaneM = posInLaneM;
  veh.v = speed;
  return veh;
}

struct DecodedFrame {
  uint32_t version = 0;
  double t = 0.0;
  uint32_t count = 0;
  uint32_t payloadBytes = 0;
  std::vector<int32_t> ids;
  std::vector<double> lons;
  std::vector<double> lats;
  std::vector<float> speeds;
};

DecodedFrame decodeFrame(const std::vector<uint8_t>& bytes, size_t offset) {
  DecodedFrame f;
  const uint8_t* p = bytes.data() + offset;
  CHECK(std::memcmp(p, "LPSV", 4) == 0);
  p += 4;
  std::memcpy(&f.version, p, 4); p += 4;
  std::memcpy(&f.t, p, 8); p += 8;
  std::memcpy(&f.count, p, 4); p += 4;
  std::memcpy(&f.payloadBytes, p, 4); p += 4;
  f.ids.resize(f.count);
  f.lons.resize(f.count);
  f.lats.resize(f.count);
  f.speeds.resize(f.count);
  if (f.count > 0) {
    std::memcpy(f.ids.data(), p, f.count * 4); p += f.count * 4;
    std::memcpy(f.lons.data(), p, f.count * 8); p += f.count * 8;
    std::memcpy(f.lats.data(), p, f.count * 8); p += f.count * 8;
    std::memcpy(f.speeds.data(), p, f.count * 4);
  }
  return f;
}

}  // namespace

int main() {
  {
    LC::LiveVizPacer pacer(4.0f);
    CHECK(pacer.shouldEmit(0.0));
    CHECK(!pacer.shouldEmit(0.1));
    CHECK(!pacer.shouldEmit(0.249));
    CHECK(pacer.shouldEmit(0.25));
    CHECK(!pacer.shouldEmit(0.4));
    CHECK(pacer.shouldEmit(0.5));
  }
  {
    LC::LiveVizPacer unlimited(0.0f);
    CHECK(unlimited.shouldEmit(0.0));
    CHECK(unlimited.shouldEmit(0.0));
  }
  {
    LC::LiveVizPacer negative(-1.0f);
    CHECK(negative.shouldEmit(0.0));
    CHECK(negative.shouldEmit(0.0));
  }

  const fs::path tmp =
      fs::temp_directory_path() /
      ("lpsim_live_viz_test_" + std::to_string(static_cast<long>(getpid())));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  {
    std::ofstream nodes(tmp / "nodes.csv");
    nodes << "osmid,x,y,index\n";
    nodes << "1001,-122.0,37.0,0\n";
    nodes << "1002,-123.0,37.5,1\n";
    nodes << "1003,-121.0,38.0,2\n";
    nodes << "1004,-120.0,38.0,3\n";
  }

  const std::string outPath = (tmp / "frames.lpf").string();
  LC::LiveVizWriter writer;
  CHECK(writer.open(tmp.string() + "/", outPath));
  CHECK(writer.isOpen());

  std::map<uint, std::shared_ptr<abm::Graph::Edge>> lanes;
  lanes[10] = makeEdge(0, 1, 100.0f);
  lanes[20] = makeEdge(2, 3, 50.0f);
  lanes[30] = makeEdge(0, 1, 100.0f);

  std::vector<uint> paths = {10, 20, 30, 999};

  // Frame 1: two active vehicles, plus four that must be filtered out.
  std::vector<LC::B18TrafficVehicle> vehicles = {
      makeVehicle(42, 1, 0, 50.0f, 5.5f),    // path 10 -> edge 0->1 at t=0.5
      makeVehicle(7, 1, 1, 25.0f, 12.5f),   // path 20 -> edge 2->3 at t=0.5
      makeVehicle(99, 0, 0, 10.0f, 1.0f),    // inactive
      makeVehicle(100, 2, 0, 10.0f, 1.0f),   // finished
      makeVehicle(101, 1, 3, 10.0f, 1.0f),   // unknown laneMapNum
      makeVehicle(102, 1, 4, 10.0f, 1.0f),   // indexPathCurr out of range
  };
  writer.writeFrame(18010.0f, vehicles, paths, lanes);

  // Frame 2: no active vehicles -> empty frame.
  std::vector<LC::B18TrafficVehicle> inactive = {
      makeVehicle(99, 0, 0, 10.0f, 1.0f),
  };
  writer.writeFrame(18020.0f, inactive, paths, lanes);

  // Frame 3: posInLaneM beyond edge length clamps to the end node.
  std::vector<LC::B18TrafficVehicle> clamped = {
      makeVehicle(103, 1, 2, 1000.0f, 1.0f),
  };
  writer.writeFrame(18030.0f, clamped, paths, lanes);
  writer.close();

  std::ifstream in(outPath, std::ios::binary);
  CHECK(in.good());
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  in.close();

  // Wire compatibility: identical golden bytes are decoded in the Python test.
  const std::vector<uint8_t> golden = fromHex(
      "4c50535601000000000000008096d14002000000300000002a00000007000000"
      "0000000000a05ec00000000000205ec00000000000a042400000000000004340"
      "0000b04000004841");
  CHECK(bytes.size() == 72 + 24 + 48);
  if (bytes.size() >= golden.size()) {
    CHECK(std::equal(golden.begin(), golden.end(), bytes.begin()));
  }

  const DecodedFrame f1 = decodeFrame(bytes, 0);
  CHECK(f1.version == 1);
  CHECK(f1.t == 18010.0);
  CHECK(f1.count == 2);
  CHECK(f1.payloadBytes == 48);
  if (f1.count == 2) {
    CHECK(f1.ids[0] == 42);
    CHECK(f1.ids[1] == 7);
    CHECK(f1.lons[0] == -122.5);
    CHECK(f1.lons[1] == -120.5);
    CHECK(f1.lats[0] == 37.25);
    CHECK(f1.lats[1] == 38.0);
    CHECK(f1.speeds[0] == 5.5f);
    CHECK(f1.speeds[1] == 12.5f);
  }

  const DecodedFrame f2 = decodeFrame(bytes, 72);
  CHECK(f2.version == 1);
  CHECK(f2.t == 18020.0);
  CHECK(f2.count == 0);
  CHECK(f2.payloadBytes == 0);

  const DecodedFrame f3 = decodeFrame(bytes, 96);
  CHECK(f3.version == 1);
  CHECK(f3.t == 18030.0);
  CHECK(f3.count == 1);
  CHECK(f3.payloadBytes == 24);
  if (f3.count == 1) {
    CHECK(f3.ids[0] == 103);
    CHECK(f3.lons[0] == -123.0);
    CHECK(f3.lats[0] == 37.5);
    CHECK(f3.speeds[0] == 1.0f);
  }

  fs::remove_all(tmp);

  if (failures > 0) {
    std::cerr << failures << " check(s) failed" << std::endl;
    return 1;
  }
  std::cout << "test_live_viz: all checks passed" << std::endl;
  return 0;
}
