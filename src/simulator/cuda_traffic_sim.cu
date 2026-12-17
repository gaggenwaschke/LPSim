/************************************************************************************************
*
*		LPSim Development - B18 trafficSimulator
*
*		@author xuan, jiaying, luze
*
************************************************************************************************/


//CUDA CODE
#include <stdio.h>
#include "cuda_runtime.h"
#include "curand_kernel.h"
#include "device_launch_parameters.h"
#include "assert.h"
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include "lpsim/vehicle.h"
#include "lpsim/edge_data.h"
#include "live_viz_vehicle.h"
#include "vehicle_soa.h"
#include <vector>
#include <iostream>
#include <cstring>
#include <map>
#include <algorithm> 
#include "lpsim/benchmarker.h"
#include "config.h"
#include <iomanip>
#include <chrono>
#include <ctime>
#include <atomic>

#ifndef LPSIM_CUDA_ARCHITECTURES
#define LPSIM_CUDA_ARCHITECTURES "unknown"
#endif

#ifndef LPSIM_CUDA_COMPILER_VERSION
#define LPSIM_CUDA_COMPILER_VERSION "unknown"
#endif

#ifndef ushort
#define ushort uint16_t
#endif
#include <thread>
#ifndef uint
#define uint uint32_t
#endif
#ifndef uchar
#define uchar uint8_t
#endif

///////////////////////////////
// CONSTANTS

#define MINIMUM_NUMBER_OF_CARS_TO_MEASURE_SPEED 5

__constant__ float intersectionClearance = 0.0f; //TODO(pavan): WHAT IS THIS?

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}
#define LPSIM_VEHICLE_SOA_FIELDS(F) \
  F(id) \
  F(init_intersection) \
  F(end_intersection) \
  F(window_flag) \
  F(time_departure) \
  F(dist_traveled) \
  F(last_time_simulated) \
  F(active) \
  F(numOfLaneInEdge) \
  F(posInLaneM) \
  F(edgeNumLanes) \
  F(edgeNextInters) \
  F(length) \
  F(maxSpeedMperSec) \
  F(nextEdgeNumLanes) \
  F(nextEdgeNextInters) \
  F(nextEdgeLength) \
  F(nextEdgemaxSpeedMperSec) \
  F(indexPathInit) \
  F(indexPathCurr) \
  F(path_length_cpu) \
  F(path_length_gpu) \
  F(currentEdge) \
  F(nextEdge) \
  F(prevEdge) \
  F(curEdge) \
  F(start_time_on_prev_edge) \
  F(end_time_on_prev_edge) \
  F(manual_v) \
  F(num_steps) \
  F(color) \
  F(co) \
  F(gas) \
  F(v) \
  F(a) \
  F(b) \
  F(T) \
  F(cum_v) \
  F(LC_initOKLanes) \
  F(LC_endOKLanes) \
  F(LC_stateofLaneChanging) \
  F(isInIntersection)

__global__ void copyAoSVehiclesToSoA(
    LC::VehicleSoA dst,
    const LC::B18TrafficVehicle * __restrict__ src,
    int count,
    int dstOffset) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int d = dstOffset + i;
#define LPSIM_COPY_FIELD(field) dst.field[d] = src[i].field;
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_COPY_FIELD)
#undef LPSIM_COPY_FIELD
  for (int k = 0; k < 64; ++k) {
    dst.travel_time[d][k] = src[i].travel_time[k];
  }
}

__global__ void copySoAVehiclesToAoS(
    LC::VehicleSoA src,
    LC::B18TrafficVehicle * __restrict__ dst,
    int count,
    int srcOffset) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int s = srcOffset + i;
  LC::B18TrafficVehicle out{};
#define LPSIM_COPY_FIELD(field) out.field = src.field[s];
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_COPY_FIELD)
#undef LPSIM_COPY_FIELD
  for (int k = 0; k < 64; ++k) {
    out.travel_time[k] = src.travel_time[s][k];
  }
  dst[i] = out;
}

__global__ void gatherSoAVehicles(
    LC::VehicleSoA src,
    const int * __restrict__ indices,
    LC::B18TrafficVehicle * __restrict__ dst,
    int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int s = indices[i];
  LC::B18TrafficVehicle out{};
#define LPSIM_COPY_FIELD(field) out.field = src.field[s];
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_COPY_FIELD)
#undef LPSIM_COPY_FIELD
  for (int k = 0; k < 64; ++k) {
    out.travel_time[k] = src.travel_time[s][k];
  }
  dst[i] = out;
}

__global__ void scatterSoAVehicles(
    LC::VehicleSoA dst,
    const LC::B18TrafficVehicle * __restrict__ src,
    const int * __restrict__ indices,
    int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int d = indices[i];
#define LPSIM_COPY_FIELD(field) dst.field[d] = src[i].field;
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_COPY_FIELD)
#undef LPSIM_COPY_FIELD
  for (int k = 0; k < 64; ++k) {
    dst.travel_time[d][k] = src[i].travel_time[k];
  }
}

template <typename T>
void allocSoAField(T *&ptr, size_t count) {
  ptr = nullptr;
  if (count == 0) return;
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&ptr), count * sizeof(T)));
  gpuErrchk(cudaMemset(ptr, 0, count * sizeof(T)));
}

template <typename T>
void freeSoAField(T *&ptr) {
  if (ptr != nullptr) {
    gpuErrchk(cudaFree(ptr));
    ptr = nullptr;
  }
}

LC::VehicleSoA allocVehicleSoA(size_t capacity) {
  LC::VehicleSoA s{};
  s.capacity = capacity;
  s.size = 0;
  if (capacity == 0) return s;
#define LPSIM_ALLOC_FIELD(field) allocSoAField(s.field, capacity);
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_ALLOC_FIELD)
#undef LPSIM_ALLOC_FIELD
  allocSoAField(s.travel_time, capacity);
  return s;
}

void freeVehicleSoA(LC::VehicleSoA &s) {
#define LPSIM_FREE_FIELD(field) freeSoAField(s.field);
  LPSIM_VEHICLE_SOA_FIELDS(LPSIM_FREE_FIELD)
#undef LPSIM_FREE_FIELD
  freeSoAField(s.travel_time);
  s = LC::VehicleSoA{};
}

void resizeVehicleSoA(LC::VehicleSoA &s, size_t newSize) {
  if (newSize <= s.capacity) {
    s.size = newSize;
    return;
  }
  const size_t newCapacity = std::max(newSize, s.capacity == 0 ? size_t(1) : s.capacity * 2);
  LC::VehicleSoA ns = allocVehicleSoA(newCapacity);
  if (s.size > 0) {
#define LPSIM_COPY_DEVICE_FIELD(field) \
    gpuErrchk(cudaMemcpy(ns.field, s.field, s.size * sizeof(*s.field), cudaMemcpyDeviceToDevice));
    LPSIM_VEHICLE_SOA_FIELDS(LPSIM_COPY_DEVICE_FIELD)
#undef LPSIM_COPY_DEVICE_FIELD
    gpuErrchk(cudaMemcpy(ns.travel_time, s.travel_time,
                         s.size * sizeof(*s.travel_time), cudaMemcpyDeviceToDevice));
  }
  freeVehicleSoA(s);
  ns.size = newSize;
  s = ns;
}

void uploadVehiclesToSoA(
    LC::VehicleSoA &dst,
    const std::vector<LC::B18TrafficVehicle> &src,
    cudaStream_t stream = 0) {
  if (src.empty()) {
    dst.size = 0;
    return;
  }
  resizeVehicleSoA(dst, src.size());
  LC::B18TrafficVehicle *d_src = nullptr;
  const size_t bytes = src.size() * sizeof(LC::B18TrafficVehicle);
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&d_src), bytes));
  gpuErrchk(cudaMemcpyAsync(d_src, src.data(), bytes, cudaMemcpyHostToDevice, stream));
  const int count = static_cast<int>(src.size());
  copyAoSVehiclesToSoA<<<(count + 255) / 256, 256, 0, stream>>>(
      dst, d_src, count, 0);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaStreamSynchronize(stream));
  gpuErrchk(cudaFree(d_src));
  dst.size = src.size();
}

void downloadVehiclesFromSoA(
    const LC::VehicleSoA &src,
    int srcOffset,
    int count,
    LC::B18TrafficVehicle *dst,
    cudaStream_t stream = 0) {
  if (count <= 0) return;
  LC::B18TrafficVehicle *d_dst = nullptr;
  const size_t bytes = static_cast<size_t>(count) * sizeof(LC::B18TrafficVehicle);
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&d_dst), bytes));
  copySoAVehiclesToAoS<<<(count + 255) / 256, 256, 0, stream>>>(
      src, d_dst, count, srcOffset);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaStreamSynchronize(stream));
  gpuErrchk(cudaMemcpyAsync(dst, d_dst, bytes, cudaMemcpyDeviceToHost, stream));
  gpuErrchk(cudaStreamSynchronize(stream));
  gpuErrchk(cudaFree(d_dst));
}

inline void printMemoryUsage() {
  // show memory usage of GPU
  size_t free_byte;
  size_t total_byte;
  cudaError_t cuda_status = cudaMemGetInfo(&free_byte, &total_byte);
  if (cudaSuccess != cuda_status) {
    printf("Error: cudaMemGetInfo fails, %s \n", cudaGetErrorString(cuda_status));
    exit(1);
  }
  double free_db = (double) free_byte;
  double total_db = (double) total_byte;
  double used_db = total_db - free_db;
  printf("GPU memory usage: used = %.0f, free = %.0f MB, total = %.0f MB\n", used_db / 1024.0 / 1024.0, free_db / 1024.0 / 1024.0, total_db / 1024.0 / 1024.0);
}

inline void printCudaEnvironment(int deviceCount, int selectedDeviceCount) {
  int driverVersion = 0;
  int runtimeVersion = 0;
  gpuErrchk(cudaDriverGetVersion(&driverVersion));
  gpuErrchk(cudaRuntimeGetVersion(&runtimeVersion));

  printf("[LPSim CUDA] nvcc=%s architectures=%s\n",
         LPSIM_CUDA_COMPILER_VERSION, LPSIM_CUDA_ARCHITECTURES);
  printf("[LPSim CUDA] driver_api=%d.%d runtime=%d.%d visible_devices=%d selected_devices=%d\n",
         driverVersion / 1000, (driverVersion % 1000) / 10,
         runtimeVersion / 1000, (runtimeVersion % 1000) / 10,
         deviceCount, selectedDeviceCount);

  for (int device = 0; device < selectedDeviceCount; ++device) {
    cudaDeviceProp properties{};
    gpuErrchk(cudaGetDeviceProperties(&properties, device));
    printf("[LPSim CUDA] device=%d name=\"%s\" cc=%d.%d memory_mib=%zu sms=%d\n",
           device, properties.name, properties.major, properties.minor,
           properties.totalGlobalMem / (1024 * 1024),
           properties.multiProcessorCount);
  }

  for (int source = 0; source < selectedDeviceCount; ++source) {
    for (int target = 0; target < selectedDeviceCount; ++target) {
      if (source == target) {
        continue;
      }
      int canAccessPeer = 0;
      gpuErrchk(cudaDeviceCanAccessPeer(&canAccessPeer, source, target));
      printf("[LPSim CUDA] p2p=%d->%d available=%s\n",
             source, target, canAccessPeer ? "yes" : "no");
    }
  }
}
////////////////////////////////
// Multi-GPU device state
//
// Each GPU holds a partition of the road network (edges, intersections,
// lane map) plus the vehicles currently travelling in that partition.
// Vehicles crossing partition boundaries are migrated via the ghost-zone
// protocol (copy + remove buffers).

__constant__ bool calculatePollution = true;
__constant__ float cellSize = 1.0f;

static constexpr int kVehicleMigrationBufferSize = 10000;
static constexpr int kGhostLaneBufferSize = 100000;

int ngpus;
int num_people_gpu;

// Per-GPU structure-of-arrays vehicle state (indexed by GPU ordinal).
LC::VehicleSoA *vehicleStates = nullptr;
uint **indexPathVec_d = nullptr;
uint indexPathVec_d_size;
LC::B18EdgeData **edgesData_d = nullptr;
uint *edgesData_d_size = nullptr;
uint *laneMap_d_size = nullptr;
uint *trafficLights_d_size = nullptr;
uint accSpeedPerLinePerTimeInterval_d_size;
uint numVehPerLinePerTimeInterval_d_size;
size_t *size_gpu_part = nullptr;

uchar **laneMap_d = nullptr;
uchar **laneMap_d_gpus = nullptr;
uint **laneIdMapper = nullptr;
uint **laneIdMapper_d = nullptr;
int **vertexIdToPar_d = nullptr;

bool readFirstMapC = true;
uint mapToReadShift;
uint *mapToReadShift_n = nullptr;
uint mapToWriteShift;
uint *mapToWriteShift_n = nullptr;
uint halfLaneMap;
uint *halfLaneMap_n = nullptr;
float startTime;

// Persistent per-GPU CUDA streams (created once, reused every timestep)
cudaStream_t *gpuStreams = nullptr;

// Ghost-zone migration buffers (device-side)
uint **vehicleToCopy_d = nullptr;
uint **copyCursor_d = nullptr;
uint **vehicleToRemove_d = nullptr;
uint **removeCursor_d = nullptr;
uint *copyCursor = nullptr;
uint *removeCursor = nullptr;
uint **ghostLaneBuffer_d = nullptr;
uint **ghostLaneCursor_d = nullptr;
uint *ghostLaneCursor = nullptr;
uint **laneToUpdateIndex_d = nullptr;
uint **laneToUpdateValues_d = nullptr;
uint **laneMapDirty_d = nullptr;
uint **laneMapDirtyCount_d = nullptr;
uint laneMapDirtyCapacity = 0;

LC::LiveVizVehicle *liveVizVehicles_d = nullptr;
uint *liveVizCount_d = nullptr;
uint liveVizCapacity = 0;

__global__ void kernel_compactLiveViz(
    LC::VehicleSoA vehicles,
    uint numPeople,
    LC::LiveVizVehicle * __restrict__ out,
    uint * __restrict__ count);

LC::B18IntersectionData **intersections_d = nullptr;
uchar **trafficLights_d = nullptr;

float *accSpeedPerLinePerTimeInterval_d;
float *numVehPerLinePerTimeInterval_d;
void b18InitCUDA_n(
  int num_gpus,
  bool firstInitialization,
  const std::vector<int>& vertexIdToPar,
  int edges_num,
  std::map<uint, uint>laneIdToLaneIdInGpu[],
  std::vector<LC::B18TrafficVehicle>& trafficVehicleVec, 
  std::vector<uint> indexPathVec_n[], 
  std::vector<LC::B18EdgeData> edgesData_n[], 
  std::vector<uchar> laneMap_n[], 
  std::vector<uchar> trafficLights_n[], 
  std::vector<LC::B18IntersectionData> intersections_n[],
  float startTimeH, float endTimeH,
  std::vector<float>& accSpeedPerLinePerTimeInterval,
  std::vector<float>& numVehPerLinePerTimeInterval,
  float deltaTime) {
  ngpus = num_gpus;
  if (ngpus <= 0) {
    fprintf(stderr, "NUM_GPUS must be positive, got %d\n", ngpus);
    exit(1);
  }

  int maxGpus = 0;
  cudaError_t deviceCountStatus = cudaGetDeviceCount(&maxGpus);
  if (deviceCountStatus != cudaSuccess) {
    fprintf(stderr, "Unable to enumerate CUDA devices: %s\n",
            cudaGetErrorString(deviceCountStatus));
    exit(deviceCountStatus);
  }
  if(maxGpus<ngpus){
    fprintf(stderr, "NUM_GPUS is %d but only %d GPUs are visible\n",ngpus,maxGpus);
    exit(1);
  }
  assert(maxGpus>=ngpus);
  if (firstInitialization) {
    printCudaEnvironment(maxGpus, ngpus);
  }
  if (vehicleStates == nullptr) {
    vehicleStates = new LC::VehicleSoA[ngpus]();
  }
  indexPathVec_d = new uint*[ngpus];
  edgesData_d = new LC::B18EdgeData*[ngpus];
  edgesData_d_size= new uint[ngpus];
  laneMap_d_size= new uint[ngpus];
  trafficLights_d_size= new uint[ngpus];
  size_gpu_part= new size_t[ngpus];
  laneMap_d = new uchar*[ngpus];
  laneMap_d_gpus = new uchar*[ngpus];
  laneIdMapper_d=new uint*[ngpus];
  vertexIdToPar_d= new int*[ngpus];
  mapToReadShift_n= new uint[ngpus];
  mapToWriteShift_n= new uint[ngpus];
  halfLaneMap_n = new uint[ngpus];
  vehicleToCopy_d = new uint*[ngpus];
  copyCursor_d= new uint*[ngpus];
  vehicleToRemove_d = new uint*[ngpus];
  removeCursor_d= new uint*[ngpus];
  copyCursor= new uint[ngpus];
  removeCursor= new uint[ngpus];
  laneIdMapper= new uint*[ngpus];
  ghostLaneBuffer_d = new uint*[ngpus];
  ghostLaneCursor_d= new uint*[ngpus];
  ghostLaneCursor= new uint[ngpus];
  laneToUpdateIndex_d = new uint*[ngpus];
  laneToUpdateValues_d = new uint*[ngpus];
  laneMapDirty_d = new uint*[ngpus];
  laneMapDirtyCount_d = new uint*[ngpus];
  intersections_d  = new LC::B18IntersectionData*[ngpus];
  trafficLights_d = new uchar*[ngpus];

  cudaStream_t *streams = new cudaStream_t[ngpus];
  for(int i = 0; i < ngpus; i++){
      cudaStreamCreate( &streams[i]);
  }
  //printf(">>b18InitCUDA firstInitialization %s\n", (firstInitialization?"INIT":"ALREADY INIT"));
  //printMemoryUsage();
  const uint numStepsPerSample = 30.0f / deltaTime; //each min
  const uint numStepsTogether = 12; //change also in density (10 per hour)
  { // people
    num_people_gpu = int(trafficVehicleVec.size() / ngpus);
    std::vector<std::vector<LC::B18TrafficVehicle>> partitioned(ngpus);
    for (const LC::B18TrafficVehicle &trafficPerson_i : trafficVehicleVec) {
      const int targetPartition =
          vertexIdToPar[trafficPerson_i.init_intersection];
      partitioned[targetPartition].push_back(trafficPerson_i);
    }
    for (int i = 0; i < ngpus; i++) {
      cudaSetDevice(i);
      freeVehicleSoA(vehicleStates[i]);
      vehicleStates[i] = allocVehicleSoA(partitioned[i].size());
      uploadVehiclesToSoA(vehicleStates[i], partitioned[i]);
      size_gpu_part[i] =
          partitioned[i].size() * sizeof(LC::B18TrafficVehicle);
    }
  }
  { 
    for(int i = 0; i < ngpus; i++){
      gpuErrchk(cudaSetDevice(i));
      // indexPathVec
      size_t sizeIn = indexPathVec_n[i].size() * sizeof(uint);
      indexPathVec_d_size = indexPathVec_n[i].size();
      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &indexPathVec_d[i], sizeIn));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(indexPathVec_d[i], indexPathVec_n[i].data(), sizeIn, cudaMemcpyHostToDevice, streams[i]));
      }
    }
  }
  {
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);
      //edgeData
      size_t sizeD = edgesData_n[i].size() * sizeof(LC::B18EdgeData);
      edgesData_d_size[i] = edgesData_n[i].size();
      if (firstInitialization){
        gpuErrchk(cudaMalloc((void **) &edgesData_d[i], sizeD));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(edgesData_d[i], edgesData_n[i].data(), sizeD, cudaMemcpyHostToDevice, streams[i]));
      } 
    }
  }
  {//laneMap
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);

      size_t sizeL = laneMap_n[i].size() * sizeof(uchar);
      laneMap_d_size[i] = laneMap_n[i].size();
      if (firstInitialization) 
      {
        gpuErrchk(cudaMalloc((void **) &laneMap_d[i], sizeL));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(laneMap_d[i], laneMap_n[i].data(), sizeL, cudaMemcpyHostToDevice, streams[i]));
      }
      halfLaneMap_n[i] = laneMap_n[i].size() / 2;
    }    
  }

  {// intersections
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);
      size_t sizeI = intersections_n[i].size() * sizeof(LC::B18IntersectionData);
      if (firstInitialization){
        gpuErrchk(cudaMalloc((void **) &intersections_d[i], sizeI));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(intersections_d[i], intersections_n[i].data(), sizeI, cudaMemcpyHostToDevice, streams[i]));   

      }
      
      size_t sizeT = trafficLights_n[i].size() * sizeof(uchar);//total number of lanes
      trafficLights_d_size[i] = trafficLights_n[i].size();
      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &trafficLights_d[i], sizeT));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(trafficLights_d[i], trafficLights_n[i].data(), sizeT, cudaMemcpyHostToDevice, streams[i]));
      }
    }
      // cudaSetDevice(0);
      // gpuErrchk(cudaMemPrefetchAsync(trafficLights_d, sizeT, 0, streams[0]));
      // cudaSetDevice(1);
      // gpuErrchk(cudaMemPrefetchAsync(trafficLights_d, sizeT, 1, streams[1]));

  }
  {// ghost data structure
      // size_t sizeI = edges_num * sizeof(bool);
      laneMapDirtyCapacity = (uint)(trafficVehicleVec.size() * 2 + kGhostLaneBufferSize);
      if (firstInitialization){
      for(int i = 0; i < ngpus; i++){
        cudaSetDevice(i);
        
        gpuErrchk(cudaMalloc((void **) &vertexIdToPar_d[i], vertexIdToPar.size()*sizeof(int)));   // Allocate array on device
        // gpuErrchk(cudaMemcpy(vertexIdToPar_d[i], vertexIdToPar.data(), vertexIdToPar.size()*sizeof(int), cudaMemcpyHostToDevice));

        gpuErrchk(cudaMemcpyAsync(vertexIdToPar_d[i], vertexIdToPar.data(), vertexIdToPar.size()*sizeof(int), cudaMemcpyHostToDevice, streams[i]));
        gpuErrchk(cudaMalloc((void **) &vehicleToCopy_d[i], kVehicleMigrationBufferSize*sizeof(uint)*2)); 
        gpuErrchk(cudaMalloc((void **) &vehicleToRemove_d[i], kVehicleMigrationBufferSize*sizeof(uint))); 
        gpuErrchk(cudaMalloc((void **)&removeCursor_d[i], sizeof(uint))); 
        gpuErrchk(cudaMemset(removeCursor_d[i], 0, sizeof(uint)));
        gpuErrchk(cudaMalloc((void **)&copyCursor_d[i], sizeof(uint))); 
        gpuErrchk(cudaMemset(copyCursor_d[i], 0, sizeof(uint)));
        gpuErrchk(cudaMalloc((void **) &ghostLaneBuffer_d[i], kGhostLaneBufferSize*sizeof(uint)*4)); 
        gpuErrchk(cudaMalloc((void **)&ghostLaneCursor_d[i], sizeof(uint))); 
        gpuErrchk(cudaMemset(ghostLaneCursor_d[i], 0, sizeof(uint)));   
        gpuErrchk(cudaMalloc((void **) &laneToUpdateIndex_d[i], kGhostLaneBufferSize*sizeof(uint)));
        gpuErrchk(cudaMalloc((void **) &laneToUpdateValues_d[i], kGhostLaneBufferSize*sizeof(uint)));            
        gpuErrchk(cudaMalloc((void **) &laneMapDirty_d[i], 2ull*laneMapDirtyCapacity*sizeof(uint)));
        gpuErrchk(cudaMalloc((void **) &laneMapDirtyCount_d[i], 2*sizeof(uint)));
        gpuErrchk(cudaMemset(laneMapDirtyCount_d[i], 0, 2*sizeof(uint)));
      }
      
      }
  }
  {// laneIdToLaneIdInGpu
    if (firstInitialization){
      
      
      for(int i=0;i<ngpus;i++){
        std::map<uint,uint>laneMapper=laneIdToLaneIdInGpu[i];
        uint largestKey=0;
       if (!laneMapper.empty()){
        auto largestKeyIter = laneMapper.rbegin(); // biggest key
        largestKey = largestKeyIter->first+1;
       } 
        laneIdMapper[i]= new uint[largestKey];
        std::fill_n(laneIdMapper[i], largestKey, -1);
        
        uint laneMapper_size=laneMapper.size();
        int j = 0;
        for (const auto& kv : laneMapper){
          laneIdMapper[i][kv.first]=kv.second;
        }
        cudaSetDevice(i); 
        gpuErrchk(cudaMalloc((void **) &laneIdMapper_d[i], largestKey*sizeof(uint))); 
        gpuErrchk(cudaMemcpyAsync(laneIdMapper_d[i], laneIdMapper[i], largestKey*sizeof(uint), cudaMemcpyHostToDevice, streams[i]));
      }
      

      
      // for (int i = 0; i < ngpus; ++i) {
      //   delete[] laneIdMapper[i];
      // }    
      // delete[] laneIdMapper;
    }
  }
  
  {
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);

      startTime = startTimeH * 3600.0f;
      uint numSamples = ceil(((endTimeH*3600.0f - startTimeH*3600.0f) / (deltaTime * numStepsPerSample * numStepsTogether))) + 1; //!!!
      accSpeedPerLinePerTimeInterval.clear();
      numVehPerLinePerTimeInterval.clear();
      accSpeedPerLinePerTimeInterval.resize(numSamples * trafficLights_n[i].size());
      numVehPerLinePerTimeInterval.resize(numSamples * trafficLights_n[i].size());
      size_t sizeAcc = accSpeedPerLinePerTimeInterval.size() * sizeof(float);
      if (firstInitialization)
      {
        gpuErrchk(cudaMalloc((void **) &accSpeedPerLinePerTimeInterval_d, sizeAcc));   // Allocate array on device
      }


      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &numVehPerLinePerTimeInterval_d, sizeAcc));   // Allocate array on device
      }
      
      gpuErrchk(cudaMemset(&accSpeedPerLinePerTimeInterval_d[0], 0, sizeAcc));
      gpuErrchk(cudaMemset(&numVehPerLinePerTimeInterval_d[0], 0, sizeAcc));
      accSpeedPerLinePerTimeInterval_d_size = sizeAcc;
      numVehPerLinePerTimeInterval_d_size = sizeAcc;
    }  
  }
  // peer to peer
  {
    for (int i = 0; i < ngpus; i++) {
      gpuErrchk(cudaSetDevice(i));
        for (int j = 0; j < ngpus; j++) {
            if (i != j) {
                int canAccessPeer = 0;
                gpuErrchk(cudaDeviceCanAccessPeer(&canAccessPeer, i, j));
                if (canAccessPeer) {
                  cudaError_t peerStatus = cudaDeviceEnablePeerAccess(j, 0);
                  if (peerStatus == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                  } else {
                    gpuErrchk(peerStatus);
                  }
                    printf("Peer2Peer support: %d-%d\n",i,j);
                }
            }
        }
    }   

  }
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);
    gpuErrchk(cudaStreamSynchronize(streams[i]));
    gpuErrchk(cudaStreamDestroy(streams[i]));
    printMemoryUsage();
  }
  delete[] streams;

  // Create persistent per-GPU streams for the simulation loop
  gpuStreams = new cudaStream_t[ngpus];
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    gpuErrchk(cudaStreamCreateWithFlags(&gpuStreams[i], cudaStreamNonBlocking));
  }

  cudaError_t error = cudaGetLastError();
  printf("CUDA error: %s\n", cudaGetErrorString(error));
}

void b18InitCUDA(
  bool firstInitialization,
  std::vector<LC::B18TrafficVehicle>& trafficVehicleVec, 
  std::vector<uint> &indexPathVec, 
  std::vector<LC::B18EdgeData>& edgesData, 
  std::vector<uchar>& laneMap, 
  std::vector<uchar>& trafficLights, 
  std::vector<LC::B18IntersectionData>& intersections,
  float startTimeH, float endTimeH,
  std::vector<float>& accSpeedPerLinePerTimeInterval,
  std::vector<float>& numVehPerLinePerTimeInterval,
  float deltaTime) {
  cudaStream_t streams[ngpus];
  for(int i = 0; i < ngpus; i++){
      cudaStreamCreate( &streams[i]);
  }
  //printf(">>b18InitCUDA firstInitialization %s\n", (firstInitialization?"INIT":"ALREADY INIT"));
  //printMemoryUsage();
  const uint numStepsPerSample = 30.0f / deltaTime; //each min
  const uint numStepsTogether = 12; //change also in density (10 per hour)
  { // people
    if (vehicleStates == nullptr) {
      vehicleStates = new LC::VehicleSoA[ngpus]();
    }
    num_people_gpu = int(trafficVehicleVec.size() / ngpus);
    std::vector<std::vector<LC::B18TrafficVehicle>> partitioned(ngpus);
    for (int p = 0; p < (int)trafficVehicleVec.size(); ++p) {
      int targetPartition = num_people_gpu == 0 ? std::min(p, ngpus - 1)
                                                : p / num_people_gpu;
      if (targetPartition >= ngpus) targetPartition = ngpus - 1;
      partitioned[targetPartition].push_back(trafficVehicleVec[p]);
    }
    for (int i = 0; i < ngpus; i++) {
      gpuErrchk(cudaSetDevice(i));
      freeVehicleSoA(vehicleStates[i]);
      vehicleStates[i] = allocVehicleSoA(partitioned[i].size());
      uploadVehiclesToSoA(vehicleStates[i], partitioned[i]);
      size_gpu_part[i] =
          partitioned[i].size() * sizeof(LC::B18TrafficVehicle);
    }
  }
  { 
    for(int i = 0; i < ngpus; i++){
      gpuErrchk(cudaSetDevice(i));
      // indexPathVec
      size_t sizeIn = indexPathVec.size() * sizeof(uint);
      indexPathVec_d_size = indexPathVec.size();
      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &indexPathVec_d[i], sizeIn));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(indexPathVec_d[i], indexPathVec.data(), sizeIn, cudaMemcpyHostToDevice, streams[i]));
      }
    }
  }
  {
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);
      //edgeData
      size_t sizeD = edgesData_d_size[i] * sizeof(LC::B18EdgeData);
      edgesData_d_size[i] = edgesData.size();
      if (firstInitialization){
        gpuErrchk(cudaMalloc((void **) &edgesData_d[i], sizeD));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(edgesData_d[i], edgesData.data(), sizeD, cudaMemcpyHostToDevice, streams[i]));
      } 
    }
  }
  {//laneMap
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);

      size_t sizeL = laneMap.size() * sizeof(uchar);
      laneMap_d_size[i] = laneMap.size();
      if (firstInitialization) 
      {
        gpuErrchk(cudaMalloc((void **) &laneMap_d[i], sizeL));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(laneMap_d[i], laneMap.data(), sizeL, cudaMemcpyHostToDevice, streams[i]));
      }
    }    
  }

  {// intersections
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);
      size_t sizeI = intersections.size() * sizeof(LC::B18IntersectionData);
      if (firstInitialization){
        gpuErrchk(cudaMalloc((void **) &intersections_d[i], sizeI));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(intersections_d[i], intersections.data(), sizeI, cudaMemcpyHostToDevice, streams[i]));
      }
      
      size_t sizeT = trafficLights.size() * sizeof(uchar);//total number of lanes
      trafficLights_d_size[i] = trafficLights.size();
      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &trafficLights_d[i], sizeT));   // Allocate array on device
        gpuErrchk(cudaMemcpyAsync(trafficLights_d[i], trafficLights.data(), sizeT, cudaMemcpyHostToDevice, streams[i]));
      }
    }
      // cudaSetDevice(0);
      // gpuErrchk(cudaMemPrefetchAsync(trafficLights_d, sizeT, 0, streams[0]));
      // cudaSetDevice(1);
      // gpuErrchk(cudaMemPrefetchAsync(trafficLights_d, sizeT, 1, streams[1]));

  }
  {
    for(int i = 0; i < ngpus; i++){
      cudaSetDevice(i);

      startTime = startTimeH * 3600.0f;
      uint numSamples = ceil(((endTimeH*3600.0f - startTimeH*3600.0f) / (deltaTime * numStepsPerSample * numStepsTogether))) + 1; //!!!
      accSpeedPerLinePerTimeInterval.clear();
      numVehPerLinePerTimeInterval.clear();
      accSpeedPerLinePerTimeInterval.resize(numSamples * trafficLights.size());
      numVehPerLinePerTimeInterval.resize(numSamples * trafficLights.size());
      size_t sizeAcc = accSpeedPerLinePerTimeInterval.size() * sizeof(float);
      if (firstInitialization)
      {
        gpuErrchk(cudaMalloc((void **) &accSpeedPerLinePerTimeInterval_d, sizeAcc));   // Allocate array on device
      }


      if (firstInitialization) {
        gpuErrchk(cudaMalloc((void **) &numVehPerLinePerTimeInterval_d, sizeAcc));   // Allocate array on device
      }
      
      gpuErrchk(cudaMemset(&accSpeedPerLinePerTimeInterval_d[0], 0, sizeAcc));
      gpuErrchk(cudaMemset(&numVehPerLinePerTimeInterval_d[0], 0, sizeAcc));
      accSpeedPerLinePerTimeInterval_d_size = sizeAcc;
      numVehPerLinePerTimeInterval_d_size = sizeAcc;
    }  
  }
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);
    printMemoryUsage();
  }
}

void b18updateStructuresCUDA(std::vector<LC::B18TrafficVehicle>& trafficVehicleVec,std::vector<uint> &indexPathVec,std::vector<LC::B18EdgeData>& edgesData){
  std::cout<< ">> b18updateStructuresCUDA" << std::endl;
  //indexPathVec
  cudaStream_t streams[ngpus];
  size_t sizeIn = indexPathVec.size() * sizeof(uint);
  size_t sizeD = edgesData.size() * sizeof(LC::B18EdgeData);
  size_t size = trafficVehicleVec.size() * sizeof(LC::B18TrafficVehicle);
  num_people_gpu = int(trafficVehicleVec.size() / ngpus);
  std::vector<std::vector<LC::B18TrafficVehicle>> partitioned(ngpus);
  for (int p = 0; p < (int)trafficVehicleVec.size(); ++p) {
    int targetPartition = num_people_gpu == 0 ? ngpus - 1 : p / num_people_gpu;
    if (targetPartition >= ngpus) targetPartition = ngpus - 1;
    partitioned[targetPartition].push_back(trafficVehicleVec[p]);
  }
  for(int i=0; i < ngpus; i++){
    cudaSetDevice(i);
    cudaStreamCreate( &streams[i] );
    // copy index path vector 
    cudaFree(indexPathVec_d[i]);
    indexPathVec_d_size = indexPathVec.size();
    gpuErrchk(cudaMalloc((void **) &indexPathVec_d[i], sizeIn));
    gpuErrchk(cudaMemcpyAsync(indexPathVec_d[i], indexPathVec.data(), sizeIn, cudaMemcpyHostToDevice, streams[i]));
    // copy edge data
    cudaFree(edgesData_d[i]);
    gpuErrchk(cudaMalloc((void **) &edgesData_d[i], sizeD));
    gpuErrchk(cudaMemcpyAsync(edgesData_d[i], edgesData.data(), sizeD, cudaMemcpyHostToDevice, streams[i]));
    // copy traffic person vector
    freeVehicleSoA(vehicleStates[i]);
    vehicleStates[i] = allocVehicleSoA(partitioned[i].size());
    uploadVehiclesToSoA(vehicleStates[i], partitioned[i]);
    size_gpu_part[i] =
        partitioned[i].size() * sizeof(LC::B18TrafficVehicle);
  }
  printMemoryUsage();
}
void b18updateStructuresCUDA_n(const std::vector<int>& vertexIdToPar,std::vector<LC::B18TrafficVehicle>& trafficVehicleVec,std::vector<uint> &indexPathVec,std::vector<LC::B18EdgeData> edgesData_n[],std::vector<personPath> allPathsInVertexes){
  std::cout<< ">> b18updateStructuresCUDA" << std::endl;
  //indexPathVec
  cudaStream_t *streams = new cudaStream_t[ngpus];
  size_t sizeIn = indexPathVec.size() * sizeof(uint);
  std::vector<std::vector<LC::B18TrafficVehicle>> partitioned(ngpus);
  std::vector<const personPath*> pathByPerson(trafficVehicleVec.size(), nullptr);
  for (const personPath & aPersonPath: allPathsInVertexes) {
    if (aPersonPath.person_id < pathByPerson.size()) {
      pathByPerson[aPersonPath.person_id] = &aPersonPath;
    }
  }
  for (size_t person_id = 0; person_id < trafficVehicleVec.size(); ++person_id) {
    const LC::B18TrafficVehicle &vehicle = trafficVehicleVec[person_id];
    const personPath* path = pathByPerson[person_id];
    int partitionVertex = static_cast<int>(vehicle.init_intersection);
    int nextVertex = -1;
    if (path != nullptr && !path->pathInVertexes.empty()) {
      size_t edgeOffset = 0;
      if (vehicle.active == 1 &&
          vehicle.indexPathInit != INIT_EDGE_INDEX_NOT_SET &&
          vehicle.indexPathCurr >= vehicle.indexPathInit) {
        edgeOffset = vehicle.indexPathCurr - vehicle.indexPathInit;
      }
      if (edgeOffset + 1 < path->pathInVertexes.size()) {
        partitionVertex = static_cast<int>(path->pathInVertexes[edgeOffset]);
        nextVertex = static_cast<int>(path->pathInVertexes[edgeOffset + 1]);
      } else {
        partitionVertex = static_cast<int>(path->pathInVertexes.front());
      }
    }
    if (partitionVertex < 0 ||
        static_cast<size_t>(partitionVertex) >= vertexIdToPar.size()) {
      partitionVertex = static_cast<int>(vehicle.init_intersection);
    }
    const int initPar = vertexIdToPar[partitionVertex];
    partitioned[initPar].push_back(vehicle);
    if (nextVertex >= 0 && static_cast<size_t>(nextVertex) < vertexIdToPar.size()) {
      const int secondPar = vertexIdToPar[nextVertex];
      if (initPar != secondPar) {
        partitioned[secondPar].push_back(vehicle);
      }
    }
  }
  for(int i=0; i < ngpus; i++){
    cudaSetDevice(i);
    cudaStreamCreate( &streams[i] );
    // copy index path vector 
    cudaFree(indexPathVec_d[i]);
    indexPathVec_d_size = indexPathVec.size();
    gpuErrchk(cudaMalloc((void **) &indexPathVec_d[i], sizeIn));
    gpuErrchk(cudaMemcpyAsync(indexPathVec_d[i], indexPathVec.data(), sizeIn, cudaMemcpyHostToDevice, streams[i]));
    // copy edge data
    cudaFree(edgesData_d[i]);
    size_t sizeD = edgesData_n[i].size() * sizeof(LC::B18EdgeData);
    gpuErrchk(cudaMalloc((void **) &edgesData_d[i], sizeD));
    gpuErrchk(cudaMemcpyAsync(edgesData_d[i], edgesData_n[i].data(), sizeD, cudaMemcpyHostToDevice, streams[i]));
  }
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);
    freeVehicleSoA(vehicleStates[i]);
    vehicleStates[i] = allocVehicleSoA(partitioned[i].size());
    uploadVehiclesToSoA(vehicleStates[i], partitioned[i]);
    size_gpu_part[i] =
        partitioned[i].size() * sizeof(LC::B18TrafficVehicle);
    std::cout << "Vehicles on gpu " << i << ": " << partitioned[i].size()
              << std::endl;
  }
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);
    gpuErrchk(cudaStreamSynchronize(streams[i]));
    gpuErrchk(cudaStreamDestroy(streams[i]));
  }
    printMemoryUsage();
    cudaError_t error = cudaGetLastError();
    printf("CUDA error: %s\n", cudaGetErrorString(error));
    delete[] streams;
}

void b18FinishCUDA(void) {
  cudaFree(liveVizVehicles_d);
  cudaFree(liveVizCount_d);
  liveVizVehicles_d = nullptr;
  liveVizCount_d = nullptr;
  liveVizCapacity = 0;
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    if (gpuStreams) cudaStreamDestroy(gpuStreams[i]);
    cudaFree(indexPathVec_d[i]);
    cudaFree(edgesData_d[i]);
    cudaFree(laneMap_d[i]);
    cudaFree(intersections_d[i]);
    cudaFree(trafficLights_d[i]);
    cudaFree(vertexIdToPar_d[i]);
    cudaFree(vehicleToCopy_d[i]);
    cudaFree(copyCursor_d[i]);
    cudaFree(vehicleToRemove_d[i]);
    cudaFree(removeCursor_d[i]);
    cudaFree(ghostLaneBuffer_d[i]);
    cudaFree(ghostLaneCursor_d[i]);
    cudaFree(laneToUpdateIndex_d[i]);
    cudaFree(laneToUpdateValues_d[i]);
    cudaFree(laneMapDirty_d[i]);
    cudaFree(laneMapDirtyCount_d[i]);
    cudaFree(laneIdMapper_d[i]);
    freeVehicleSoA(vehicleStates[i]);
    delete[] laneIdMapper[i];
  }
  cudaFree(accSpeedPerLinePerTimeInterval_d);
  cudaFree(numVehPerLinePerTimeInterval_d);

  delete[] indexPathVec_d;
  delete[] edgesData_d;
  delete[] edgesData_d_size;
  delete[] laneMap_d;
  delete[] laneMap_d_size;
  delete[] laneMap_d_gpus;
  delete[] trafficLights_d_size;
  delete[] size_gpu_part;
  delete[] laneIdMapper;
  delete[] laneIdMapper_d;
  delete[] vertexIdToPar_d;
  delete[] mapToReadShift_n;
  delete[] mapToWriteShift_n;
  delete[] halfLaneMap_n;
  delete[] vehicleToCopy_d;
  delete[] copyCursor_d;
  delete[] vehicleToRemove_d;
  delete[] removeCursor_d;
  delete[] copyCursor;
  delete[] removeCursor;
  delete[] ghostLaneBuffer_d;
  delete[] ghostLaneCursor_d;
  delete[] ghostLaneCursor;
  delete[] laneToUpdateIndex_d;
  delete[] laneToUpdateValues_d;
  delete[] laneMapDirty_d;
  delete[] laneMapDirtyCount_d;
  delete[] intersections_d;
  delete[] trafficLights_d;
  delete[] vehicleStates;
  vehicleStates = nullptr;
  delete[] gpuStreams;
  gpuStreams = nullptr;
}
void b18GetEdgeDataCUDA(std::vector<std::vector<LC::B18EdgeData>>& edgesDataByGpu) {
  edgesDataByGpu.resize(ngpus);
  for (int i = 0; i < ngpus; ++i) {
    cudaSetDevice(i);
    gpuErrchk(cudaStreamSynchronize(gpuStreams[i]));
    edgesDataByGpu[i].resize(edgesData_d_size[i]);
    if (edgesData_d_size[i] > 0) {
      const size_t bytes = static_cast<size_t>(edgesData_d_size[i]) *
                           sizeof(LC::B18EdgeData);
      gpuErrchk(cudaMemcpy(edgesDataByGpu[i].data(), edgesData_d[i], bytes,
                           cudaMemcpyDeviceToHost));
    }
  }
}

void b18GetDataCUDA(std::vector<LC::B18TrafficVehicle>& trafficVehicleVec, std::vector<LC::B18EdgeData> &edgesData) {
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    gpuErrchk(cudaStreamSynchronize(gpuStreams[i]));
  }

  // Gather vehicles from all GPU partitions back to host
  int totalVehicles = 0;
  for (int i = 0; i < ngpus; i++) {
    totalVehicles += static_cast<int>(vehicleStates[i].size);
  }

  trafficVehicleVec.resize(totalVehicles);
  int cursor = 0;
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    const int count = static_cast<int>(vehicleStates[i].size);
    downloadVehiclesFromSoA(vehicleStates[i], 0, count,
                            trafficVehicleVec.data() + cursor);
    cursor += count;
  }

  // Sort by ID then deduplicate ghost copies in O(n log n) using
  // std::unique instead of the O(n^2) erase-in-loop pattern
  std::sort(trafficVehicleVec.begin(), trafficVehicleVec.end(),
      [](const LC::B18TrafficVehicle &a, const LC::B18TrafficVehicle &b) {
        return a.id < b.id;
      });

  auto newEnd = std::unique(trafficVehicleVec.begin(), trafficVehicleVec.end(),
      [](const LC::B18TrafficVehicle &a, const LC::B18TrafficVehicle &b) {
        return a.id == b.id;
      });
  trafficVehicleVec.erase(newEnd, trafficVehicleVec.end());
}

void b18GetLiveVizDataCUDA(std::vector<LC::LiveVizVehicle>& vehicles) {
  if (ngpus == 1) {
    cudaSetDevice(0);
    const uint numPeople = static_cast<uint>(vehicleStates[0].size);
    if (!liveVizCount_d) {
      gpuErrchk(cudaMalloc(&liveVizCount_d, sizeof(uint)));
    }
    if (numPeople > liveVizCapacity) {
      if (liveVizVehicles_d) cudaFree(liveVizVehicles_d);
      gpuErrchk(cudaMalloc(&liveVizVehicles_d,
                           numPeople * sizeof(LC::LiveVizVehicle)));
      liveVizCapacity = numPeople;
    }
    if (numPeople == 0) {
      vehicles.clear();
      return;
    }

    gpuErrchk(cudaMemsetAsync(liveVizCount_d, 0, sizeof(uint), gpuStreams[0]));
    kernel_compactLiveViz<<<(numPeople + 255) / 256, 256, 0, gpuStreams[0]>>>(
        vehicleStates[0], numPeople, liveVizVehicles_d, liveVizCount_d);
    gpuErrchk(cudaPeekAtLastError());

    uint count = 0;
    vehicles.resize(numPeople);
    gpuErrchk(cudaMemcpyAsync(vehicles.data(), liveVizVehicles_d,
                              numPeople * sizeof(LC::LiveVizVehicle),
                              cudaMemcpyDeviceToHost, gpuStreams[0]));
    gpuErrchk(cudaMemcpyAsync(&count, liveVizCount_d, sizeof(uint),
                              cudaMemcpyDeviceToHost, gpuStreams[0]));
    gpuErrchk(cudaStreamSynchronize(gpuStreams[0]));
    vehicles.resize(count);
    return;
  }

  // Multi-GPU keeps the existing full gather so ghost copies are deduplicated.
  std::vector<LC::B18TrafficVehicle> full;
  std::vector<LC::B18EdgeData> unusedEdges;
  b18GetDataCUDA(full, unusedEdges);
  vehicles.clear();
  for (const LC::B18TrafficVehicle &v : full) {
    if (v.active != 1) continue;
    vehicles.push_back({static_cast<int32_t>(v.id), v.indexPathCurr,
                        v.posInLaneM, v.v});
  }
}


 // Inline helper for lane map reads. We rely on __restrict__ qualifiers on
 // the kernel parameters to hint the compiler that read/write regions don't
 // alias, enabling hardware-level caching optimizations.
 __device__ __forceinline__ uchar ldg_lane(const uchar* laneMap, uint pos) {
   return laneMap[pos];
 }

 __device__ void calculateGapsLC(
   uint mapToReadShift,
   const uchar* __restrict__ laneMap,
   uchar trafficLightState,
   uint laneToCheck,
   ushort numLinesEdge,
   float posInMToCheck,
   float length,
   uchar &v_a,
   uchar &v_b,
   float &gap_a,
   float &gap_b,
   uint laneMap_d_size) {

   ushort numOfCells = ceil(length);
   ushort initShift = ceil(posInMToCheck);
   uchar laneChar;
   bool found = false;

   // CHECK FORWARD — scan ahead for the nearest vehicle
   for (ushort b = initShift - 1; (b < numOfCells) && (!found); b++) {
     const uint posToSample = mapToReadShift +
      kMaxMapWidthM * (laneToCheck +
      (((int) (b / kMaxMapWidthM)) * numLinesEdge)) + b % kMaxMapWidthM;
     assert(posToSample < laneMap_d_size);
     laneChar = ldg_lane(laneMap, posToSample);

     if (laneChar != 0xFF) {
       gap_a = ((float) b - initShift);
       v_a = laneChar;
       found = true;
       break;
     }
   }

   if (!found) {
     if (trafficLightState == 0x00) {
       gap_a = gap_b = 1000.0f;
       v_a = v_b = 0xFF;
       return;
     }
   }

   if (!found) {
     gap_a = 1000.0f;
   }

   // CHECK BACKWARDS — scan behind for the nearest vehicle
   found = false;
   for (int b = initShift + 1; (b >= 0) && (!found); b--) {
     const uint posToSample = mapToReadShift +
      kMaxMapWidthM * (laneToCheck +
      (((int) (b / kMaxMapWidthM)) * numLinesEdge)) + b % kMaxMapWidthM;
     assert(posToSample < laneMap_d_size);
     laneChar = ldg_lane(laneMap, posToSample);
     if (laneChar != 0xFF) {
       gap_b = ((float) initShift - b);
       v_b = laneChar;
       found = true;
       break;
     }
   }

   if (!found) {
     gap_b = 1000.0f;
   }
  }//

__device__ void calculateLaneCarShouldBe(
  uint curEdgeLane,
  uint nextEdge,
  LC::B18IntersectionData* intersections,
  uint edgeNextInters,
  ushort edgeNumLanes,
  ushort &initOKLanes,
  ushort &endOKLanes) {

  initOKLanes = 0;
  endOKLanes = edgeNumLanes;
  bool currentEdgeFound = false;
  bool exitFound = false;
  ushort numExitToTake = 0;
  ushort numExists = 0;

  for (int eN = intersections[edgeNextInters].totalInOutEdges - 1; eN >= 0; eN--) {  // clockwise
    uint procEdge = intersections[edgeNextInters].edge[eN];

    if ((procEdge & kMaskLaneMap) == curEdgeLane) { //current edge 0xFFFFF
      currentEdgeFound = true;
      if (!exitFound) {
        numExitToTake = 0;
      }
      continue;
    }

    if ((procEdge & kMaskInEdge) == 0x0) { //out edge 0x800000
      numExists++;
      if (currentEdgeFound) {
        numExitToTake++;
      }
      if (!currentEdgeFound && !exitFound) {
        numExitToTake++;
      }
    }
    if ((procEdge & kMaskInEdge) == nextEdge) {
      exitFound = true;
      currentEdgeFound = false;
    }
  }

  if (edgeNumLanes == 0) {
    printf("ERRRROR\n");
  }

  switch (edgeNumLanes) {
    /// ONE LANE
    case 1:
      initOKLanes = 0;
      endOKLanes = 1;
      break;

    /// TWO LANE
    case 2:
      switch (numExists) {
      case 1:
      case 2://all okay
        initOKLanes = 0;
        endOKLanes = 2;
        break;

      case 3:
        if (numExitToTake > 2) { //left
          initOKLanes = 0;
          endOKLanes = 1;
          break;
        }

        initOKLanes = 1;
        endOKLanes = 2;
        break;

      default:
        if (numExitToTake >= numExists - 1) {
          initOKLanes = 0;
          endOKLanes = 1;
          break;
        }

        initOKLanes = 1;
        endOKLanes = 2;
        break;
      }

      break;

      /// THREE LANE
    case 3:
      switch (numExists) {
      case 1:
      case 2://all okay
        initOKLanes = 0;
        endOKLanes = 3;
        break;

      case 3:
        if (numExitToTake > 2) { //left
          initOKLanes = 0;
          endOKLanes = 1;
          break;
        }

        initOKLanes = 1;
        endOKLanes = 3;
        break;

      default:
        if (numExitToTake >= numExists - 1) {
          initOKLanes = 0;
          endOKLanes = 1;
          break;
        }

        initOKLanes = 1;
        endOKLanes = 2;
        break;
      }

      break;

    case 4:
      switch (numExists) {
      case 1:
      case 2://all okay
        initOKLanes = 0;
        endOKLanes = 4;
        break;

      case 3:
        if (numExitToTake == 1) { //right
          initOKLanes = 3;
          endOKLanes = 4;
        }

        if (numExitToTake > 3) { //left
          initOKLanes = 0;
          endOKLanes = 1;
          break;
        }

        initOKLanes = 1;
        endOKLanes = 4;
        break;

      default:
        if (numExitToTake == 1) { //right
          initOKLanes = edgeNumLanes - 1;
          endOKLanes = edgeNumLanes;
        }

        if (numExitToTake >= numExists - 2) {
          initOKLanes = 0;
          endOKLanes = 2;
          break;
        }

        initOKLanes = 1; //also lane 2
        endOKLanes = edgeNumLanes;
      }

      break;

    default:
      switch (numExists) {
      case 1:
      case 2://all okay
        initOKLanes = 0;
        endOKLanes = edgeNumLanes;
        break;

      case 3:
        if (numExitToTake == 1) { //right
          initOKLanes = edgeNumLanes - 1;
          endOKLanes = edgeNumLanes;
        }

        if (numExitToTake > edgeNumLanes - 2) { //left
          initOKLanes = 0;
          endOKLanes = 2;
          break;
        }

        initOKLanes = 1;
        endOKLanes = edgeNumLanes;
        break;

      default:
        if (numExitToTake < 2) { //right
          initOKLanes = edgeNumLanes - 2;
          endOKLanes = edgeNumLanes;
        }

        if (numExitToTake >= numExists - 2) {
          initOKLanes = 0;
          endOKLanes = 2;
          break;
        }

        initOKLanes = 1; //also lane 2
        endOKLanes = edgeNumLanes - 1;
      }

      break;
  }
}

__device__ float meters_per_second_to_miles_per_hour(float meters_per_second) {
  return meters_per_second * 2.2369362920544;
}

__device__ const float calculateCOStep(float personVelocity) {
  // Formula comes from the paper "Designing Large-Scale Interactive Traffic Animations for Urban Modeling"
  // Section 4.4 Traffic Indicators
  const float personVelocityMPH = meters_per_second_to_miles_per_hour(personVelocity);
  return -0.064 + 0.0056 * personVelocityMPH + 0.00026 * (personVelocityMPH - 50.0f) * (personVelocityMPH - 50.0f);
}

__device__ const float calculateGasConsumption(const float a, const float v) {
  // Formula comes from the paper "Architecture for Modular Microsimulation of Real Estate Markets and Transportation"
  // Section 6.3.4 Vehicle energy consumption and pollution estimates formula (9)
  const float Pea = a > 0.0f ? (0.472f*1.680f*a*a*v) : 0.0f;
  return 0.666f + 0.072f*(0.269f*v + 0.000672f*(v*v*v) + 0.0171f*(v*v) + 1.680f*a*v + Pea);
}
__device__ void getLaneIdToLaneIdInGpuValue(int* keys, int* values,int wholeLaneMap_size, int key, int &result) {
    for (int i = 0; i < wholeLaneMap_size; ++i) {
        if (keys[i] == key) {
            result = values[i];
            return;
        }
    }
}

/**
 * Performs an atomic compare-and-swap operation on a single unsigned char.
 *
 * Because the CUDA atomicCAS function only supports operations on unsigned ints, this function manipulates the memory 
 * to perform the equivalent operation on an unsigned char. It does so by aligning the target unsigned char within an 
 * unsigned int boundary, preparing a masked version of the original unsigned int, and then performing the atomicCAS 
 * operation on the unsigned int. The specific byte within the unsigned int is targeted for the compare-and-swap based 
 * on its offset from the aligned address. Since two cars cannot be adjacent to each other, there will only be one car
 * in an int, so this method is feasible.
 *
 * @param address Pointer to the unsigned char to be compared and swapped.
 * @param old The value to compare against the unsigned char at the specified address.
 * @param new_val The new value to write to the address if the comparison is successful.
 *
 * @return Returns 1 (true) if the replacement was successful, 0 (false) otherwise.
 */
__device__ unsigned int atomicCASUchar(unsigned char* address, unsigned char old, unsigned char new_val) {
    unsigned int* base_address = (unsigned int*)((size_t)address & ~3);// 4-byte align
    unsigned int long_old = *base_address;
    unsigned int shift = ((size_t)address & 3) * 8; // get offset to base_address, multiply by 8(1 byte = 8 bits)
    unsigned int long_old_replaced = (long_old & ~(0xFFU << shift)) | (old << shift);//  the target byte of long_old is replaced by old
    unsigned int long_new = (long_old & ~(0xFFU << shift)) | (new_val << shift);//  the target byte of long_old is replaced by new_val

    unsigned int long_old_val = atomicCAS(base_address, long_old_replaced, long_new);
    unsigned char old_byte = (long_old_val >> shift) & 0xFF; // Extract the byte that was in the position of the unsigned char from the value returned by atomicCAS to check if it was indeed old.
    return old_byte == old;
}

__device__ __forceinline__ void markLaneDirty(uint pos, uint *dirtyList, uint *dirtyCount, uint dirtyCapacity) {
    uint idx = atomicAdd(dirtyCount, 1);
    if (idx < dirtyCapacity) dirtyList[idx] = pos;
}

__global__ void kernel_compactLiveViz(
    LC::VehicleSoA vehicles,
    uint numPeople,
    LC::LiveVizVehicle * __restrict__ out,
    uint * __restrict__ count) {
  const uint i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= numPeople) return;
  if (vehicles.active[i] != 1) return;
  const uint slot = atomicAdd(count, 1u);
  out[slot] = {static_cast<int32_t>(vehicles.id[i]), vehicles.indexPathCurr[i],
               vehicles.posInLaneM[i], vehicles.v[i]};
}

__global__ void clearDirtyLaneMap(uchar *laneMap, const uint *dirtyList, const uint *dirtyCount) {
    uint n = *dirtyCount;
    for (uint i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        laneMap[dirtyList[i]] = 0xFF;
    }
}

 // Kernel that executes on the CUDA device
__global__ void kernel_trafficSimulation(
  int gpuIndex,
  int numPeople,
  float currentTime,
  uint mapToReadShift,
  uint mapToWriteShift,
  LC::VehicleSoA vehicles,
  const uint * __restrict__ indexPathVec,
  uint indexPathVec_d_size,
  LC::B18EdgeData * __restrict__ edgesData,
  uint edgesData_d_size,
  uchar * __restrict__ laneMap,
  uint laneMap_d_size,
  const uint * __restrict__ laneMapper,
  LC::B18IntersectionData *intersections,
  uchar *trafficLights,
  uint trafficLights_d_size,
  float deltaTime,
  const parameters simParameters,
  const int * __restrict__ vertexIdToPar_d,
  uint* vehicleToCopy,
  uint* vehicleToremove,
  uint* copyCursor,
  uint* removeCursor,
  uint* ghostLaneBuffer,
  uint* ghostLaneCursor,
  uint* laneMapDirtyList,
  uint* laneMapDirtyCount,
  uint laneMapDirtyCapacity
  )
  {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= numPeople) return; //CUDA check (inside margins)
  assert( numPeople > p);
  if (vehicles.active[p] == 2) return; // trip finished
  if (vehicles.time_departure[p] > currentTime) return; //1.1 just continue waiting
  // check that the current path index does not exceed the size of the path index vector
  assert(vehicles.indexPathCurr[p] < indexPathVec_d_size);
  if (indexPathVec[vehicles.indexPathCurr[p]] == END_OF_PATH) {
    float elapsed_s = (vehicles.end_time_on_prev_edge[p] - vehicles.start_time_on_prev_edge[p]); //multiply by delta_time to get seconds elapsed (not half seconds)
    if(vehicles.prevEdge[p] >= edgesData_d_size){
      printf("prevEdge %d is bigger than edgesData size %d\n", vehicles.prevEdge[p], edgesData_d_size);
    }
    assert(vehicles.prevEdge[p] < edgesData_d_size);
    if (vehicles.window_flag[p] < 64) {
      if (vehicles.window_flag[p] == 0) {
          vehicles.curEdge[p] = vehicles.prevEdge[p];
          vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s - vehicles.time_departure[p];
          vehicles.window_flag[p]++;
      } else {
          if (vehicles.curEdge[p]  != vehicles.prevEdge[p]) {
          vehicles.curEdge[p] = vehicles.prevEdge[p];
          vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s;
          vehicles.window_flag[p]++;
        }
      }
    }

    vehicles.active[p] = 2; //finished
    return;
  }
  // set up next edge info
  uint indexCurrentEdge = vehicles.indexPathCurr[p];
  assert(indexCurrentEdge < indexPathVec_d_size);
  uint currentEdge = indexPathVec[indexCurrentEdge];
  uint currentEdge_d=-1;
  currentEdge_d=laneMapper[currentEdge];
  // FIXME-YIBO: to verify its not updated before declaration in the original code
  bool isUAM = edgesData[currentEdge_d].maxSpeedMperSec < 0; // 0.44704 * 50
  if(isUAM){
    vehicles.v[p] = edgesData[currentEdge].maxSpeedMperSec * -1;
    intersections[edgesData[currentEdge_d].nextIntersMapped].isVertiport = true;
    intersections[edgesData[currentEdge_d].prevIntersMapped].isVertiport = true;
  }

  //2.1. check if person should still wait or should start
  if (vehicles.active[p] == 0) {
    //1.2 find first edge
    assert(vehicles.indexPathInit[p] != INIT_EDGE_INDEX_NOT_SET);
    vehicles.indexPathCurr[p] = vehicles.indexPathInit[p]; // reset index.
    uint indexFirstEdge = vehicles.indexPathCurr[p];
    indexCurrentEdge = vehicles.indexPathCurr[p];
    currentEdge = indexPathVec[indexCurrentEdge];
    currentEdge_d=laneMapper[currentEdge];
    isUAM = edgesData[currentEdge_d].maxSpeedMperSec < 0;
    if(isUAM) {
      printf("UAM, %f, %d\n",edgesData[currentEdge_d].maxSpeedMperSec, p);
      intersections[edgesData[currentEdge_d].nextIntersMapped].isVertiport = true;
      intersections[edgesData[currentEdge_d].prevIntersMapped].isVertiport = true;  
    }

    assert(indexFirstEdge < indexPathVec_d_size);
    // firstEdge convert to LaneIndex
    uint firstEdge = indexPathVec[indexFirstEdge];
    uint firstEdge_d = -1;
    if(firstEdge != END_OF_PATH){
      firstEdge_d=laneMapper[firstEdge];
      // getLaneIdToLaneIdInGpuValue(laneIdToLaneIdInGpu_d_keys, laneIdToLaneIdInGpu_d_values, wholeLaneMap_size,firstEdge,firstEdge_d); // turn overall edgeId(laneId) to edge(lane) index in edgesData[i]
      // if(firstEdge_d==-1){
      //   printf("%d %d %f %d: %u\n",p, gpuIndex,currentTime,vehicles.id[p],firstEdge);
      // }
      assert(firstEdge_d!=-1);
    }
    
    vehicles.last_time_simulated[p] = currentTime;
    
    if (firstEdge == END_OF_PATH) {
      float elapsed_s = (vehicles.end_time_on_prev_edge[p] - vehicles.start_time_on_prev_edge[p]); //multiply by delta_time to get seconds elapsed (not half seconds)
      if(vehicles.prevEdge[p] >= edgesData_d_size){
        printf("prevEdge %d is bigger than edgesData size %d\n", vehicles.prevEdge[p], edgesData_d_size);
      }
      assert(vehicles.prevEdge[p] < edgesData_d_size);
      if (vehicles.window_flag[p] < 64) {
        if (vehicles.window_flag[p] == 0) {
            vehicles.curEdge[p] = vehicles.prevEdge[p];
            vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s - vehicles.time_departure[p];
            vehicles.window_flag[p]++;
        } else {
            if (vehicles.curEdge[p]  != vehicles.prevEdge[p]) {
            vehicles.curEdge[p] = vehicles.prevEdge[p];
            vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s;
            vehicles.window_flag[p]++;
          }
        }
      }  
      vehicles.active[p] = 2;
      return;
    }

    if (firstEdge_d >= edgesData_d_size) {
      printf("firstEdge %d is bigger than edgesData size %d\n", firstEdge, edgesData_d_size);
    }
    assert(firstEdge_d < edgesData_d_size);

    if(vertexIdToPar_d[edgesData[firstEdge_d].nextInters]!=gpuIndex){
      uint cursor = atomicAdd(removeCursor,1);
      vehicleToremove[cursor]=p;
      return;
    }
    //1.4 try to place it in middle of edge
    ushort numOfCells = ceil(edgesData[firstEdge_d].length);
    ushort initShift = (ushort) (0.5f * numOfCells); //number of cells it should be placed (half of road)

    uchar laneChar;
    bool placed = false;

    ushort numCellsEmptyToBePlaced = simParameters.s_0;
    ushort countEmptyCells = 0;
    for (ushort b = initShift; (b < numOfCells) && (!placed); b++) {
      ushort lN = edgesData[firstEdge_d].numLines - 1; //just right lane
      int laneMapPosition = mapToReadShift + kMaxMapWidthM * (firstEdge_d + lN) + b;
      assert(laneMapPosition < laneMap_d_size);
      laneChar = laneMap[laneMapPosition]; //get byte of edge (proper line)
      if (laneChar != 0xFF) {
        countEmptyCells = 0;
        continue;
      }
      countEmptyCells++;// ensure there is enough room to place the car
      if (countEmptyCells < numCellsEmptyToBePlaced) {
        continue;
      }
      vehicles.numOfLaneInEdge[p] = lN;
      vehicles.posInLaneM[p] = b; //m
      uchar vInMpS = (uchar) (vehicles.v[p] * 3); //speed in m/s *3 (to keep more precision
      int laneMapPosition2 = mapToWriteShift + kMaxMapWidthM * (firstEdge_d + lN) + b;
      assert(laneMapPosition2 < laneMap_d_size);
      uchar ifUpdate = atomicCASUchar(&laneMap[laneMapPosition2], -1, vInMpS); // if target position is empty, update vlue;
      if (ifUpdate){// update successfully
        placed = true;
        markLaneDirty(laneMapPosition2, laneMapDirtyList, laneMapDirtyCount, laneMapDirtyCapacity);
        int initPar=vertexIdToPar_d[vehicles.init_intersection[p]];
        if(initPar!=gpuIndex){// if on ghost edge, copy lane data to init par
          int cursor = atomicAdd(ghostLaneCursor,4);
          ghostLaneBuffer[cursor]=initPar;// target gpu index
          ghostLaneBuffer[cursor+1]=laneMapPosition2-firstEdge_d*kMaxMapWidthM-mapToWriteShift;// lane position
          ghostLaneBuffer[cursor+2]=firstEdge;// to be mapped to firstEdge_d in another gpu
          ghostLaneBuffer[cursor+3]=vInMpS;// target value
        }
        break;
      }
      else{// conflict, keep waiting
      // printf("not placed: %u \n",laneMap[laneMapPosition2]);
      }
      // laneMap[laneMapPosition2] = vInMpS;
      // placed = true;
      // break;
      
    }
    if (!placed) { //not posible to start now
      
      return;
    }
    if(isUAM){
      assert(currentEdge_d + vehicles.numOfLaneInEdge[p] < trafficLights_d_size);
      uchar trafficLightState = trafficLights[currentEdge_d + vehicles.numOfLaneInEdge[p]];

      if (trafficLightState != 0x00) { //0 ready to go, 1 wait
        printf("UAM not ready to go\n");
        return;
      }

      vehicles.v[p] = edgesData[currentEdge_d].maxSpeedMperSec * -1;

      // update traffic light to 1
      trafficLights[currentEdge_d + vehicles.numOfLaneInEdge[p]] = 0x01;
      printf("UAM ready to go, change traffic light\n");
      intersections[edgesData[currentEdge_d].prevIntersMapped].nextEvent = currentTime + 90.0f;
    }
    else{
      vehicles.v[p] = 0;
    }
    vehicles.LC_stateofLaneChanging[p] = 0;

    //1.5 active car
    vehicles.active[p] = 1;
    vehicles.isInIntersection[p] = 0;
    vehicles.num_steps[p] = 1;
    vehicles.co[p] = 0.0f;
    vehicles.gas[p] = 0.0f;
    
    assert(vehicles.indexPathCurr[p] + 1 < indexPathVec_d_size);
    if (indexPathVec[vehicles.indexPathCurr[p] + 1] != END_OF_PATH) {
      vehicles.LC_initOKLanes[p] = 0xFF;
      vehicles.LC_endOKLanes[p] = 0xFF;
    }
    vehicles.path_length_gpu[p] = 0;

    vehicles.prevEdge[p] = firstEdge;
    vehicles.start_time_on_prev_edge[p] = currentTime;
    return;
  }
  // if(vehicles.id[p]==0){
  //   printf("%hu %f %f %f \n",vehicles.num_steps[p],vehicles.v[p],currentTime,vehicles.last_time_simulated[p]);
  // }
  bool ifPassIntersection=false;
  vehicles.currentEdge[p]=currentEdge;
  if(vehicles.id[p]==410){
  }
  // getLaneIdToLaneIdInGpuValue(laneIdToLaneIdInGpu_d_keys, laneIdToLaneIdInGpu_d_values, wholeLaneMap_size,currentEdge,currentEdge_d); //get edge index in edgesData_d
  if(currentEdge_d==-1){
    printf("gpu %d: %d %u %d %u\n",gpuIndex, vehicles.id[p],currentEdge,indexCurrentEdge,vehicles.prevEdge[p]);
  }
  assert(currentEdge_d!=-1);
  assert(currentEdge_d < edgesData_d_size);
  
  uint indexNextEdge = vehicles.indexPathCurr[p] + 1;
  assert(indexNextEdge < indexPathVec_d_size);
  uint nextEdge = indexPathVec[indexNextEdge];
  uint nextEdge_d=-1;
  
  
  // if(nextEdge == END_OF_PATH )nextEdge_d=END_OF_PATH;
  if(vertexIdToPar_d[edgesData[currentEdge_d].nextInters]!=gpuIndex){
    uint cursor = atomicAdd(removeCursor,1);
    vehicleToremove[cursor]=p;
    return;
  }
  if(nextEdge != END_OF_PATH ){
    nextEdge_d=laneMapper[nextEdge];
  }
  else {
    nextEdge_d=END_OF_PATH;
  }
  assert(nextEdge_d < edgesData_d_size || nextEdge == END_OF_PATH);

  uint prevEdge = vehicles.prevEdge[p];
  uint prevEdge_d=-1;
  prevEdge_d=laneMapper[prevEdge];
  // getLaneIdToLaneIdInGpuValue(laneIdToLaneIdInGpu_d_keys, laneIdToLaneIdInGpu_d_values, wholeLaneMap_size,prevEdge,prevEdge_d); 
  if(prevEdge_d!=-1){
    // printf("@@@@%d %u",prevEdge,vehicles.init_intersection[p]);
    assert(prevEdge_d < edgesData_d_size);
  }
  

  if (nextEdge != END_OF_PATH) {
    vehicles.LC_initOKLanes[p] = 0xFF;
    vehicles.LC_endOKLanes[p] = 0xFF;
  }

  //2. it is moving
  vehicles.num_steps[p]++;
  vehicles.last_time_simulated[p] = fmaxf(currentTime, vehicles.last_time_simulated[p]);

  //2.1 try to move
  float numMToMove;
  bool nextVehicleIsATrafficLight = false;
  

  //when we're on a new edge for the first time
  if (currentEdge == vehicles.nextEdge[p]) {
    vehicles.end_time_on_prev_edge[p] = currentTime - deltaTime;
    float elapsed_s = (vehicles.end_time_on_prev_edge[p] - vehicles.start_time_on_prev_edge[p]); //multiply by delta_time to get seconds elapsed (not half seconds)
    if(vehicles.prevEdge[p] >= edgesData_d_size){
      printf("prevEdge %d is bigger than edgesData size %d\n", vehicles.prevEdge[p], edgesData_d_size);
    }
    assert(vehicles.prevEdge[p] < edgesData_d_size);
    if (vehicles.window_flag[p] < 64) {
      if (vehicles.window_flag[p] == 0) {
          vehicles.curEdge[p] = vehicles.prevEdge[p];
          vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s - vehicles.time_departure[p];
          vehicles.window_flag[p]++;
      } else {
          if (vehicles.curEdge[p]  != vehicles.prevEdge[p]) {
          vehicles.curEdge[p] = vehicles.prevEdge[p];
          vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s;
          vehicles.window_flag[p]++;
        }
      }
    }

    // We filter whenever elapsed_s == 0, which means the time granularity was not enough to measure the speed
    // We also filter whenever 0 > elapsed_s > 5, because it causes manual_v to turn extraordinarily high
    if(prevEdge_d!=-1){
      assert(prevEdge_d< edgesData_d_size);
      if (elapsed_s > MINIMUM_NUMBER_OF_CARS_TO_MEASURE_SPEED) {
        vehicles.manual_v[p] = edgesData[prevEdge_d].length / elapsed_s;
        edgesData[prevEdge_d].curr_iter_num_cars += 1;
        edgesData[prevEdge_d].curr_cum_vel += vehicles.manual_v[p];
      }
    }
    

    vehicles.start_time_on_prev_edge[p] = currentTime;
    vehicles.prevEdge[p] = currentEdge;
  }
  vehicles.nextEdge[p] = nextEdge;
  
  
  // www.vwi.tu-dresden.de/~treiber/MicroApplet/IDM.html
  // IDM
  float thirdTerm = 0;
  // 2.1.1 Find front car
  int numCellsCheck = max(30.0f, vehicles.v[p] * deltaTime * 2); //30 or double of the speed*time
  if(isUAM) numCellsCheck /= 2;
  
  // a) SAME LINE (BEFORE SIGNALING)
  bool found = false;
  bool noFirstInLaneBeforeSign = false; //use for stop control (just let 1st to pass) TODO(pavan): I DON'T GET THIS
  bool noFirstInLaneAfterSign = false; //use for stop control (just let 1st to pass)
  float s;
  float delta_v;
  uchar laneChar;
  ushort byteInLine = (ushort) floor(vehicles.posInLaneM[p]);
  ushort numOfCells = ceil((edgesData[currentEdge_d].length - intersectionClearance)); //intersectionClearance hardcoded to 7.8f - why?

  for (ushort b = byteInLine + 1; (b < numOfCells) && (!found) && (numCellsCheck > 0); b++, numCellsCheck--) {
    assert(vehicles.indexPathCurr[p] < indexPathVec_d_size);
    const uint posToSample = mapToReadShift +
      kMaxMapWidthM * (currentEdge_d +
      (((int) (byteInLine / kMaxMapWidthM)) * edgesData[currentEdge_d].numLines) +
      vehicles.numOfLaneInEdge[p]) + b % kMaxMapWidthM;
    assert(posToSample < laneMap_d_size);
    laneChar = ldg_lane(laneMap, posToSample);

    if (laneChar != 0xFF) {
      s = ((float) (b - byteInLine));
      delta_v = vehicles.v[p] - (laneChar / 3.0f);
      found = true;
      noFirstInLaneBeforeSign = true;
      break;
    }
  }

  // Red traffic lights act as a stopped obstacle at the stop line.
  if (!isUAM && !found && nextEdge != END_OF_PATH &&
      byteInLine < numOfCells && numCellsCheck > 0 &&
      trafficLights[currentEdge_d + vehicles.numOfLaneInEdge[p]] == 0x00) {
    s = static_cast<float>(numOfCells - byteInLine);
    delta_v = vehicles.v[p];
    nextVehicleIsATrafficLight = true;
    found = true;
  }

  // NEXT LINE
  // e) MOVING ALONG IN THE NEXT EDGE
  if (!found && numCellsCheck > 0) { //check if in next line
    if ((nextEdge != END_OF_PATH) &&
      (edgesData[currentEdge_d].nextInters !=
        vehicles.end_intersection[p])) { // we haven't arrived to destination (check next line)
      ushort nextEdgeLaneToBe = vehicles.numOfLaneInEdge[p]; //same lane

      //printf("vehicles.numOfLaneInEdge[p] %u\n",vehicles.numOfLaneInEdge[p]);
      assert(nextEdge_d < edgesData_d_size);
      if (nextEdgeLaneToBe >= edgesData[nextEdge_d].numLines) {
        nextEdgeLaneToBe = edgesData[nextEdge_d].numLines - 1; //change line if there are less roads
      }

      //printf("2vehicles.numOfLaneInEdge[p] %u\n",vehicles.numOfLaneInEdge[p]);
      ushort numOfCells = ceil(edgesData[nextEdge_d].length);

      for (ushort b = 0; (b < numOfCells) && (!found) && (numCellsCheck > 0); b++, numCellsCheck--) {
        const uint posToSample = mapToReadShift + kMaxMapWidthM * (nextEdge_d + nextEdgeLaneToBe) + b;
        assert(posToSample < laneMap_d_size);
        laneChar = ldg_lane(laneMap, posToSample);

        if (laneChar != 0xFF) {
          s = ((float) (b));
          delta_v = vehicles.v[p] - (laneChar / 3.0f);
          found = true;
          break;
        }
      }
    }
    
  }

  float s_star;
  if (!isUAM && found && (delta_v > 0 || (delta_v==0 &&vehicles.v[p]==0))) { //car in front and slower than us
    // 2.1.2 calculate dv_dt
    // The following operation is taken from Designing Large-Scale Interactive Traffic Animations for Urban Modeling
    // Section 4.3.1. Car-Following Model formula (2)
    s_star = simParameters.s_0 + max(0.0f,
      (vehicles.v[p] * vehicles.T[p] + (vehicles.v[p] *
      delta_v) / (2 * sqrtf(vehicles.a[p] * vehicles.b[p]))));
    thirdTerm = powf(((s_star) / (s)), 2);
  }

  // The following operation is taken from Designing Large-Scale Interactive Traffic Animations for Urban Modeling
  // Section 4.3.1. Car-Following Model formula (1)
  // And also Architecture for Modular Microsimulation of Real Estate Markets and Transportation
  // Section 6.3.2 Per-vehicle and traffic control simulation formula (7)
  float dv_dt = vehicles.a[p] * (1.0f - std::pow((
    vehicles.v[p] / edgesData[currentEdge_d].maxSpeedMperSec), 4) - thirdTerm);

  // 2.1.3 update values
  if(!isUAM) {
    numMToMove = max(0.0f, vehicles.v[p] * deltaTime + 0.5f * (dv_dt) * deltaTime * deltaTime);
    vehicles.v[p] += dv_dt * deltaTime;
  }
  else{
    numMToMove = max(0.0f, vehicles.v[p] * deltaTime);
  }
  if (!isUAM && vehicles.v[p] < 0) {
    vehicles.v[p] = 0;
    dv_dt = 0.0f;
  }
  vehicles.cum_v[p] += vehicles.v[p];
  // ignore temporarily
  if (!isUAM && calculatePollution && ((float(currentTime) == int(currentTime)))) { // enabled and each second (assuming deltaTime 0.5f)
    const float coStep = calculateCOStep(vehicles.v[p]);
    if (coStep > 0) {
      vehicles.co[p] += coStep;
    }
    vehicles.gas[p] += calculateGasConsumption(dv_dt, vehicles.v[p]);
  }

  if (vehicles.v[p] == 0) { //if not moving not do anything else
    ushort posInLineCells = (ushort) (vehicles.posInLaneM[p]);
    const uint posToSample = mapToWriteShift +
      kMaxMapWidthM * (currentEdge_d +
      (((int) (posInLineCells / kMaxMapWidthM)) * edgesData[currentEdge_d].numLines) +
      vehicles.numOfLaneInEdge[p]) +
      posInLineCells % kMaxMapWidthM;
    assert(posToSample < laneMap_d_size);
    if(laneMap[posToSample]!=0){
      // when we get here, the car's next intersection must be in current gpu, because we have access to nextEdge here
        int prePar=vertexIdToPar_d[edgesData[currentEdge_d].prevInters];
        int nextPar=vertexIdToPar_d[edgesData[currentEdge_d].nextInters];
        if(prePar!=nextPar && nextPar==gpuIndex){// if on ghost edge, copy lane data to pre par. Because pre par does not have this car any more
          uint cursor = atomicAdd(ghostLaneCursor,4);
          ghostLaneBuffer[cursor]=prePar;// target gpu index
          ghostLaneBuffer[cursor+1]=posToSample-currentEdge_d*kMaxMapWidthM-mapToWriteShift;// lane position
          ghostLaneBuffer[cursor+2]=currentEdge;// to be mapped to firstEdge_d in another gpu
          ghostLaneBuffer[cursor+3]=0;// target value
        }
    }
    laneMap[posToSample] = 0;
    markLaneDirty(posToSample, laneMapDirtyList, laneMapDirtyCount, laneMapDirtyCapacity);
    return;
  }

  // COLOR
  vehicles.color[p] = p << 8;

  // STOP (check if it is a stop if it can go through)
  float posInLaneM_previous = vehicles.posInLaneM[p];
  vehicles.posInLaneM[p] = vehicles.posInLaneM[p] + numMToMove;

  unsigned short LC_stateofLaneChanging_previous = vehicles.LC_stateofLaneChanging[p];
  unsigned short numOfLaneInEdge_previous = vehicles.numOfLaneInEdge[p];
  //2.2 close to intersection
  //2.2 check if change intersection
  if (vehicles.posInLaneM[p] > edgesData[currentEdge_d].length && nextEdge != END_OF_PATH) { //seem to reach intersection

      // find front car in next edge
      found = false;
      float s;
      float delta_v;
      uchar laneChar;
      ushort numOfCells = ceil((edgesData[nextEdge_d].length - intersectionClearance)); //intersectionClearance hardcoded to 7.8f - why?
      ushort nextEdgeLaneToBe = vehicles.numOfLaneInEdge[p];
      if (nextEdgeLaneToBe >= edgesData[nextEdge_d].numLines) {
        nextEdgeLaneToBe = edgesData[nextEdge_d].numLines - 1; //change line if there are less roads
      }
      for (ushort b = 0; (b < numOfCells) && (!found) && (numCellsCheck > 0); b++, numCellsCheck--)  {
        const uint posNextLane = mapToReadShift + kMaxMapWidthM * (nextEdge_d + nextEdgeLaneToBe) + b; 
        // ShiftRead + WIDTH * (width number * # lanes + # laneInEdge) + b  TODO(pavan): WHAT IS THIS?
        assert(posNextLane < laneMap_d_size);
        laneChar = laneMap[posNextLane];
        if (laneChar != 0xFF) { // there is a car between the intersection and target position in the next edge
          s = ((float) (edgesData[currentEdge_d].length - posInLaneM_previous + b)); //m
          delta_v = vehicles.v[p] - (laneChar / 3.0f); //laneChar is in 3*ms (to save space in array)
          found = true;
          noFirstInLaneBeforeSign = true; 
          break;
        }
      }
      float s_star;
      if (!isUAM && found && (delta_v > 0 || (delta_v==0 &&vehicles.v[p]==0))) { //car in front and slower than us
        s_star = simParameters.s_0 + max(0.0f,
          (vehicles.v[p] * vehicles.T[p] + (vehicles.v[p] *
          delta_v) / (2 * sqrtf(vehicles.a[p] * vehicles.b[p]))));
        thirdTerm = powf(((s_star) / (s)), 2);
      }
      float dv_dt = vehicles.a[p] * (1.0f - std::pow((
        vehicles.v[p] / edgesData[nextEdge_d].maxSpeedMperSec), 4) - thirdTerm);
      numMToMove = max(0.0f, vehicles.v[p] * deltaTime + 0.5f * (dv_dt) * deltaTime * deltaTime);
      if(!isUAM) numMToMove /= 2;
      vehicles.v[p] += dv_dt * deltaTime;
      if (!isUAM && vehicles.v[p] < 0) {
        vehicles.v[p] = 0;
        dv_dt = 0.0f;
      }
      vehicles.cum_v[p] += vehicles.v[p];
      vehicles.posInLaneM[p] = posInLaneM_previous + numMToMove;
      if(vehicles.posInLaneM[p] < edgesData[currentEdge_d].length){ // not reach intersection
        ifPassIntersection = false;
        // printf("%d: found front vehicle on edge %u, slow down [%f]\n",vehicles.id[p], nextEdge_d, currentTime);
        return;
      }
  }
  if (vehicles.posInLaneM[p] > edgesData[currentEdge_d].length) { //really reach intersection

    ifPassIntersection=true;
    numMToMove = vehicles.posInLaneM[p] - edgesData[currentEdge_d].length;
    vehicles.posInLaneM[p] = numMToMove;
    vehicles.dist_traveled[p] += edgesData[currentEdge_d].length;
    vehicles.path_length_gpu[p]++;

    //2.2.1 find next edge
    assert(indexCurrentEdge < indexPathVec_d_size);
    assert(currentEdge_d < edgesData_d_size);

    vehicles.LC_stateofLaneChanging[p] = 0;
    //2.1 check if end
    if (nextEdge != END_OF_PATH) {
      assert(nextEdge_d < edgesData_d_size);
      if (vehicles.numOfLaneInEdge[p] >= edgesData[nextEdge_d].numLines) {
        vehicles.numOfLaneInEdge[p] = edgesData[nextEdge_d].numLines - 1; //change line if there are less roads
      }

      //TODO: Test if the following line is doing the conversion wrong
      uchar vInMpS = (uchar) (vehicles.v[p] * 3); //speed in m/s to fit in uchar
      ushort posInLineCells = (ushort) (vehicles.posInLaneM[p]);
      const uint posToSample = mapToWriteShift + kMaxMapWidthM *
                              (nextEdge_d + (((int) (posInLineCells / kMaxMapWidthM)) *
                              edgesData[nextEdge_d].numLines) + vehicles.numOfLaneInEdge[p]) +
                              posInLineCells % kMaxMapWidthM;  // note the last % should not happen

      assert(posToSample < laneMap_d_size);

      uchar ifUpdate = atomicCASUchar(&laneMap[posToSample], -1, vInMpS); // if target position is empty, update value
      if (ifUpdate){// update successfully
        markLaneDirty(posToSample, laneMapDirtyList, laneMapDirtyCount, laneMapDirtyCapacity);
        int prePar=vertexIdToPar_d[edgesData[nextEdge_d].prevInters];
        int nextPar=vertexIdToPar_d[edgesData[nextEdge_d].nextInters];
        assert(prePar==gpuIndex);
        if(prePar!=nextPar){// if on ghost edge, copy lane data to next par.
          uint cursor = atomicAdd(ghostLaneCursor,4);
          ghostLaneBuffer[cursor]=nextPar;// target gpu index
          ghostLaneBuffer[cursor+1]=posToSample-nextEdge_d*kMaxMapWidthM-mapToWriteShift;// lane position
          ghostLaneBuffer[cursor+2]=nextEdge;// to be mapped to firstEdge_d in another gpu
          ghostLaneBuffer[cursor+3]=vInMpS;// target value
        }
      }
      else{ // backtracking
      // printf("%d: found vehicle on edge %u in target position, keep still [%f]\n",vehicles.id[p], nextEdge_d, currentTime);
        vehicles.cum_v[p] -= vehicles.v[p];
        if(!isUAM) vehicles.v[p] -= dv_dt * deltaTime;
        vehicles.posInLaneM[p] = posInLaneM_previous;
        vehicles.dist_traveled[p] -= edgesData[currentEdge_d].length;
        vehicles.path_length_gpu[p]--;
        vehicles.LC_stateofLaneChanging[p] = LC_stateofLaneChanging_previous;
        vehicles.numOfLaneInEdge[p] = numOfLaneInEdge_previous;
        return;
      }
      // laneMap[posToSample] = vInMpS;

      vehicles.LC_initOKLanes[p] = 0xFF;
      vehicles.LC_endOKLanes[p] = 0xFF;
    } else {
      float elapsed_s = (vehicles.end_time_on_prev_edge[p] - vehicles.start_time_on_prev_edge[p]); //multiply by delta_time to get seconds elapsed (not half seconds)
      if(vehicles.prevEdge[p] >= edgesData_d_size){
        printf("prevEdge %d is bigger than edgesData size %d\n", vehicles.prevEdge[p], edgesData_d_size);
      }
      assert(vehicles.prevEdge[p] < edgesData_d_size);
      if (vehicles.window_flag[p] < 64) {
        if (vehicles.window_flag[p] == 0) {
            vehicles.curEdge[p] = vehicles.prevEdge[p];
            vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s - vehicles.time_departure[p];
            vehicles.window_flag[p]++;
        } else {
            if (vehicles.curEdge[p]  != vehicles.prevEdge[p]) {
            vehicles.curEdge[p] = vehicles.prevEdge[p];
            vehicles.travel_time[p][vehicles.window_flag[p]] = elapsed_s;
            vehicles.window_flag[p]++;
          }
        }
      }  
      vehicles.active[p] = 2;
    }
    vehicles.indexPathCurr[p]++;
    vehicles.LC_stateofLaneChanging[p] = 0;
 

  } else { //does not reach an intersection
    assert(indexCurrentEdge < indexPathVec_d_size);
    assert(indexNextEdge < indexPathVec_d_size);
    assert(currentEdge_d < edgesData_d_size);
    assert(nextEdge_d < edgesData_d_size || nextEdge == END_OF_PATH);

    // LANE CHANGING (happens when we are not reached the intersection)
    if (!isUAM && vehicles.v[p] > 3.0f && vehicles.num_steps[p] % 5 == 0) {
      //at least 10km/h to try to change lane
      //just check every (5 steps) 5 seconds

      // next thing is not a traffic light
      // skip if there is one lane (avoid to do this)
      // skip if it is the last edge
      if (!nextVehicleIsATrafficLight &&
        edgesData[currentEdge_d].numLines > 1 && nextEdge != END_OF_PATH) {
        ////////////////////////////////////////////////////
        // LC 1 update lane changing status
        if (vehicles.LC_stateofLaneChanging[p] == 0) {
          // 2.2-exp((x-1)^2)
          float x = vehicles.posInLaneM[p] / edgesData[currentEdge_d].length;

          if (x > 0.4f) { //just after 40% of the road
            float probabiltyMandatoryState = 2.2 - exp((x - 1) * (x - 1));

            //if (((float) qrand() / RAND_MAX) < probabiltyMandatoryState) {
            if ((((int) (x * 100) % 100) / 100.0f) < probabiltyMandatoryState) { // pseudo random number
              vehicles.LC_stateofLaneChanging[p] = 1;
            }
          }

        }

        // LC 2 NOT MANDATORY STATE
        if (vehicles.LC_stateofLaneChanging[p] == 0) {
          // discretionary change: v slower than the current road limit and deccelerating and moving
          if (!isUAM && (vehicles.v[p] < (edgesData[currentEdge_d].maxSpeedMperSec * 0.7f)) &&
            (dv_dt < 0) && vehicles.v[p] > 3.0f) {

            bool leftLane = vehicles.numOfLaneInEdge[p] >
              0; //at least one lane on the left
            bool rightLane = vehicles.numOfLaneInEdge[p] <
              edgesData[currentEdge_d].numLines - 1; //at least one lane

            if (leftLane && rightLane) {
              if (int(vehicles.v[p]) % 2 == 0) { // pseudo random
                leftLane = false;
              } else {
                rightLane = false;
              }
            }
            ushort laneToCheck;
            if (leftLane) {
              laneToCheck = vehicles.numOfLaneInEdge[p] - 1;
            } else {
              laneToCheck = vehicles.numOfLaneInEdge[p] + 1;
            }

            uchar v_a, v_b;
            float gap_a, gap_b;

            assert(currentEdge_d + vehicles.numOfLaneInEdge[p] < trafficLights_d_size);
            uchar trafficLightState = trafficLights[currentEdge_d + vehicles.numOfLaneInEdge[p]];
            calculateGapsLC(mapToReadShift, laneMap, trafficLightState,
              currentEdge_d + laneToCheck, edgesData[currentEdge_d].numLines,
              vehicles.posInLaneM[p],
              edgesData[currentEdge_d].length, v_a, v_b, gap_a, gap_b, laneMap_d_size);

            if (gap_a == 1000.0f && gap_b == 1000.0f) { //lag and lead car very far
              vehicles.numOfLaneInEdge[p] = laneToCheck; // CHANGE LINE

            } else { // NOT ALONE
              float b1A = 0.05f, b2A = 0.15f;
              float b1B = 0.15f, b2B = 0.40f;
              // simParameters.s_0-> critical lead gap
              float g_na_D, g_bn_D;
              bool acceptLC = true;

              if (gap_a != 1000.0f) {
                g_na_D = max(simParameters.s_0, simParameters.s_0 + b1A * vehicles.v[p] + b2A *
                  (vehicles.v[p] - v_a * 3.0f));

                if (gap_a < g_na_D) { //gap smaller than critical gap
                  acceptLC = false;
                }
              }

              if (acceptLC && gap_b != 1000.0f) {
                g_bn_D = max(simParameters.s_0, simParameters.s_0 + b1B * v_b * 3.0f + b2B * (v_b * 3.0f - vehicles.v[p]));

                if (gap_b < g_bn_D) { //gap smaller than critical gap
                  acceptLC = false;
                }
              }

              if (acceptLC) {
                vehicles.numOfLaneInEdge[p] = laneToCheck; // CHANGE LINE
              }
            }
          }


        }// Discretionary

        // LC 3 *MANDATORY* STATE
        if (vehicles.LC_stateofLaneChanging[p] == 1) {
          // LC 3.1 Calculate the correct lanes
          if (vehicles.LC_endOKLanes[p] == 0xFF) {
            calculateLaneCarShouldBe(currentEdge_d, nextEdge_d, intersections,
              edgesData[currentEdge_d].nextIntersMapped,
              edgesData[currentEdge_d].numLines,
              vehicles.LC_initOKLanes[p], vehicles.LC_endOKLanes[p]);

            if (vehicles.LC_initOKLanes[p] == 0 &&
              vehicles.LC_endOKLanes[p] == 0) {
            }
          }

          bool leftLane = false, rightLane = false;

          // LC 3.2 CORRECT LANES--> DICRETIONARY LC WITHIN
          if (vehicles.numOfLaneInEdge[p] >= vehicles.LC_initOKLanes[p] &&
            vehicles.numOfLaneInEdge[p] < vehicles.LC_endOKLanes[p]) {
            // for discretionary it should be under some circustances
            if (!isUAM && (vehicles.v[p] < (edgesData[currentEdge_d].maxSpeedMperSec * 0.7f)) &&
              (dv_dt < 0) && vehicles.v[p] > 3.0f) {
              leftLane =
                (vehicles.numOfLaneInEdge[p] > 0) && //at least one lane on the left
                (vehicles.numOfLaneInEdge[p] - 1 >= vehicles.LC_initOKLanes[p])
                &&
                (vehicles.numOfLaneInEdge[p] - 1 < vehicles.LC_endOKLanes[p]);
              rightLane =
                (vehicles.numOfLaneInEdge[p] <
                  edgesData[currentEdge_d].numLines - 1) &&
                //at least one lane
                (vehicles.numOfLaneInEdge[p] + 1 >= vehicles.LC_initOKLanes[p])
                &&
                (vehicles.numOfLaneInEdge[p] + 1 < vehicles.LC_endOKLanes[p]);
            }
          } else {
            // LC 3.3 INCORRECT LANES--> MANDATORY LC
            if (vehicles.numOfLaneInEdge[p] < vehicles.LC_initOKLanes[p]) {
              rightLane = true;
            } else {
              leftLane = true;
            }

            if (rightLane &&
              vehicles.numOfLaneInEdge[p] + 1 >= edgesData[currentEdge_d].numLines) {
              printf("ERROR: RT laneToCheck>=edgeNumLanes\n");
            }

            if (leftLane && vehicles.numOfLaneInEdge[p] == 0) {
              printf("ERROR %u: LT laneToCheck>=edgeNumLanes OK %u-%u NE %u\n",
                p, vehicles.LC_initOKLanes[p], vehicles.LC_endOKLanes[p],
                currentEdge_d);
            }
          }

          if (leftLane || rightLane) {

            // choose lane (if necessary)
            if (leftLane && rightLane) {
              if ((int) (vehicles.posInLaneM[p]) % 2 == 0) { //pseudo random
                leftLane = false;
              } else {
                rightLane = false;
              }
            }
            ushort laneToCheck;
            if (leftLane) {
              laneToCheck = vehicles.numOfLaneInEdge[p] - 1;
            } else {
              laneToCheck = vehicles.numOfLaneInEdge[p] + 1;
            }

            if (laneToCheck >= edgesData[currentEdge_d].numLines) {
              printf("ERROR: laneToCheck>=edgesData[currentEdge].numLines %u %u\n",
                laneToCheck, edgesData[currentEdge_d].numLines);
            }

            uchar v_a, v_b;
            float gap_a, gap_b;
            assert(currentEdge_d + vehicles.numOfLaneInEdge[p] < trafficLights_d_size);
            uchar trafficLightState = trafficLights[currentEdge_d + vehicles.numOfLaneInEdge[p]];
            calculateGapsLC(mapToReadShift, laneMap, trafficLightState,
              currentEdge_d + laneToCheck, edgesData[currentEdge_d].numLines,
              vehicles.posInLaneM[p],
              edgesData[currentEdge_d].length, v_a, v_b, gap_a, gap_b, laneMap_d_size);

            if (gap_a == 1000.0f && gap_b == 1000.0f) { //lag and lead car very far
              vehicles.numOfLaneInEdge[p] = laneToCheck; // CHANGE LINE
            } else { // NOT ALONE
              float b1A = 0.05f, b2A = 0.15f;
              float b1B = 0.15f, b2B = 0.40f;
              float gamma = 0.000025;
              // simParameters.s_0-> critical lead gap
              float distEnd = edgesData[currentEdge_d].length - vehicles.posInLaneM[p];
              float expTerm = (1 - exp(-gamma * distEnd * distEnd));

              float g_na_M, g_bn_M;
              bool acceptLC = true;

              if (gap_a != 1000.0f) {
                g_na_M = max(simParameters.s_0, simParameters.s_0 + (b1A * vehicles.v[p] + b2A *
                  (vehicles.v[p] - v_a * 3.0f)));

                if (gap_a < g_na_M) { //gap smaller than critical gap
                  acceptLC = false;
                }
              }

              if (acceptLC && gap_b != 1000.0f) {
                g_bn_M = max(simParameters.s_0, simParameters.s_0 + (b1B * v_b * 3.0f + b2B * (v_b * 3.0f -
                  vehicles.v[p])));

                if (gap_b < g_bn_M) { //gap smaller than critical gap
                  acceptLC = false;
                }
              }

              if (acceptLC) {
                vehicles.numOfLaneInEdge[p] = laneToCheck; // CHANGE LINE
              }
            }
          }
        }// Mandatory
      }//at least two lanes and not stopped by traffic light
    }

    uchar vInMpS = (uchar) (vehicles.v[p] * 3); //speed in m/s to fit in uchar
    ushort posInLineCells = (ushort) (vehicles.posInLaneM[p]);
    const uint posToSample = mapToWriteShift +
      kMaxMapWidthM * (currentEdge_d + (((int) (posInLineCells / kMaxMapWidthM)) *
      edgesData[currentEdge_d].numLines) +
      vehicles.numOfLaneInEdge[p]) +
      posInLineCells % kMaxMapWidthM;
    assert(posToSample < laneMap_d_size);

    uchar ifUpdate = atomicCASUchar(&laneMap[posToSample], -1, vInMpS); // if target position is empty, update value
      if (ifUpdate){// update successfully
        markLaneDirty(posToSample, laneMapDirtyList, laneMapDirtyCount, laneMapDirtyCapacity);
         // when we get here, the car's next intersection must be in current gpu, because we have access to nextEdge here
        int prePar=vertexIdToPar_d[edgesData[currentEdge_d].prevInters];
        int nextPar=vertexIdToPar_d[edgesData[currentEdge_d].nextInters];
        assert(nextPar==gpuIndex);
        if(prePar!=nextPar){// if on ghost edge, copy lane data to pre par. Because pre par does not have this car any more
          assert(prePar!=-1);
          uint cursor = atomicAdd(ghostLaneCursor,4);
          ghostLaneBuffer[cursor]=prePar;// target gpu index
          ghostLaneBuffer[cursor+1]=posToSample-currentEdge_d*kMaxMapWidthM-mapToWriteShift;// lane position
          ghostLaneBuffer[cursor+2]=currentEdge;// to be mapped to currentEdge_d in another gpu
          ghostLaneBuffer[cursor+3]=vInMpS;// target value
        }
      }
      else{ // backtracking
        // printf("%d: found vehicle on edge %u in target position, keep still [%f]\n",vehicles.id[p], currentEdge_d, currentTime);
        vehicles.cum_v[p] -= vehicles.v[p];
        if(!isUAM) vehicles.v[p] -= dv_dt * deltaTime;
        vehicles.posInLaneM[p] = posInLaneM_previous;
        vehicles.dist_traveled[p] -= edgesData[currentEdge_d].length;
        vehicles.path_length_gpu[p]--;
        vehicles.LC_stateofLaneChanging[p] = LC_stateofLaneChanging_previous;
        vehicles.numOfLaneInEdge[p] = numOfLaneInEdge_previous;
        return;
      }

  }



  if(vertexIdToPar_d[edgesData[currentEdge_d].nextInters]!=gpuIndex){
    uint cursor = atomicAdd(removeCursor,1);
    vehicleToremove[cursor]=p;
    return;
  }
  
  if(ifPassIntersection && nextEdge!=END_OF_PATH){
    //when entering ghost zone, prepare to copy
      int targetGpuIndex=vertexIdToPar_d[edgesData[nextEdge_d].nextInters];
      if(targetGpuIndex!=gpuIndex){
      uint cursor = atomicAdd(copyCursor,2);
      vehicleToCopy[cursor]=p;
      vehicleToCopy[cursor+1]=targetGpuIndex;
    
    }
  }
  
  
    
}


__device__ void setIntersectionApproachLightGPU(
    LC::B18IntersectionData &inter,
    int incomingIndex,
    uchar state,
    uchar *trafficLights) {
  const int edgeSlot = inter.incomingEdgeIndex[incomingIndex];
  const uint packed = inter.edge[edgeSlot];
  const uint edgeBase = packed & kMaskLaneMap;
  const uchar numLines = static_cast<uchar>(packed >> 24);
  for (int lane = 0; lane < numLines; ++lane) {
    if (state == 0xFF && inter.isVertiport) {
      const bool padAvailable = inter.vertiportCurrentOccupancy <
                                inter.vertiportPadCapacity;
      trafficLights[edgeBase + lane] = padAvailable ? 0xFF : 0x00;
      if (padAvailable) {
        inter.vertiportCurrentOccupancy++;
        inter.vertiportQueueLength =
            max(static_cast<int>(inter.vertiportQueueLength) - 1, 0);
      }
    } else {
      trafficLights[edgeBase + lane] = state;
    }
  }
}

__device__ void detectIntersectionApproachGPU(
    const LC::B18IntersectionData &inter,
    int incomingIndex,
    const LC::B18EdgeData *edgesData,
    const uchar *laneMap,
    uint mapToReadShift,
    bool &presence,
    bool &stopped) {
  presence = false;
  stopped = false;
  const uint packed = inter.edge[inter.incomingEdgeIndex[incomingIndex]];
  const uint edgeBase = packed & kMaskLaneMap;
  const uchar numLines = static_cast<uchar>(packed >> 24);
  if (numLines == 0) return;
  const int cells = static_cast<int>(ceilf(edgesData[edgeBase].length));
  const int startCell = cells > kControlDetectDistanceM
                        ? cells - kControlDetectDistanceM : 0;
  for (int pos = startCell; pos < cells; ++pos) {
    const int chunk = pos / kMaxMapWidthM;
    const int within = pos % kMaxMapWidthM;
    for (int lane = 0; lane < numLines; ++lane) {
      const uint index = mapToReadShift + kMaxMapWidthM *
          (edgeBase + chunk * static_cast<uint>(numLines) + lane) + within;
      const uchar value = laneMap[index];
      if (value != 0xFF) {
        presence = true;
        if (value == 0) stopped = true;
      }
    }
  }
}

__global__ void kernel_intersectionOneSimulation(
      uint numIntersections,
      float currentTime,
      LC::B18IntersectionData *intersections,
      uchar *trafficLights,
      const LC::B18EdgeData *edgesData,
      const uchar *laneMap,
      uint mapToReadShift) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<int>(numIntersections)) return;
  LC::B18IntersectionData &inter = intersections[i];

  // Vertiport capacity management: release pads after turnover time
  if (inter.isVertiport && inter.vertiportCurrentOccupancy > 0) {
    if (currentTime - inter.vertiportLastDepartureTime >= inter.vertiportTurnoverTimeSec) {
      inter.vertiportCurrentOccupancy--;
      inter.vertiportLastDepartureTime = currentTime;
    }
  }

  if (inter.totalInOutEdges == 0 || inter.incomingCount == 0) return;
  const int n = inter.incomingCount;

  if (inter.controlType == kControlSignalized) {
    if (currentTime > inter.nextEvent) {
      for (int k = 0; k < n; ++k)
        setIntersectionApproachLightGPU(inter, k, 0x00, trafficLights);
      inter.state = static_cast<ushort>((inter.state + 1) % n);
      setIntersectionApproachLightGPU(inter, inter.state, 0xFF, trafficLights);
      inter.activeIncoming = static_cast<uchar>(inter.state);
      inter.nextEvent = currentTime + kIntersectionEventSeconds;
    }
    return;
  }

  bool presence[kMaxIntersectionEdges];
  bool stopped[kMaxIntersectionEdges];
  for (int k = 0; k < kMaxIntersectionEdges; ++k) {
    presence[k] = false;
    stopped[k] = false;
  }
  for (int k = 0; k < n; ++k) {
    detectIntersectionApproachGPU(inter, k, edgesData, laneMap,
                                  mapToReadShift, presence[k], stopped[k]);
  }

  int chosen = -1;
  const int active = inter.activeIncoming;
  if (inter.controlType == kControlStop) {
    if (active < n && presence[active]) {
      chosen = active;
    } else {
      int minPriority = 255;
      for (int k = 0; k < n; ++k) {
        if (!presence[k] || !stopped[k]) continue;
        const int p = inter.edgePriority[inter.incomingEdgeIndex[k]];
        if (p < minPriority) minPriority = p;
      }
      for (int offset = 0; offset < n; ++offset) {
        const int k = (inter.state + offset) % n;
        if (presence[k] && stopped[k] &&
            inter.edgePriority[inter.incomingEdgeIndex[k]] == minPriority) {
          chosen = k;
          break;
        }
      }
      if (chosen >= 0)
        inter.state = static_cast<ushort>((chosen + 1) % n);
    }
  } else {
    int minPriority = 255;
    int presentCount = 0;
    for (int k = 0; k < n; ++k) {
      if (!presence[k]) continue;
      ++presentCount;
      const int p = inter.edgePriority[inter.incomingEdgeIndex[k]];
      if (p < minPriority) minPriority = p;
    }
    if (presentCount == 0) {
      inter.activeIncoming = kNoActiveIncoming;
      for (int k = 0; k < n; ++k)
        setIntersectionApproachLightGPU(inter, k, 0xFF, trafficLights);
      return;
    }
    if (active < n && presence[active] &&
        inter.edgePriority[inter.incomingEdgeIndex[active]] == minPriority) {
      chosen = active;
    } else {
      for (int offset = 0; offset < n; ++offset) {
        const int k = (inter.state + offset) % n;
        if (presence[k] &&
            inter.edgePriority[inter.incomingEdgeIndex[k]] == minPriority) {
          chosen = k;
          break;
        }
      }
      if (chosen >= 0)
        inter.state = static_cast<ushort>((chosen + 1) % n);
    }
  }

  if (chosen < 0) {
    inter.activeIncoming = kNoActiveIncoming;
    for (int k = 0; k < n; ++k)
      setIntersectionApproachLightGPU(inter, k, 0x00, trafficLights);
    return;
  }
  inter.activeIncoming = static_cast<uchar>(chosen);
  for (int k = 0; k < n; ++k) {
    setIntersectionApproachLightGPU(inter, k, k == chosen ? 0xFF : 0x00,
                                    trafficLights);
  }
}

// Kernel that executes on the CUDA device
__global__ void kernel_sampleTraffic(
  int numPeople,
  LC::VehicleSoA vehicles,
  uint *indexPathVec,
  int indexPathVec_d_size,
  float *accSpeedPerLinePerTimeInterval,
  uint accSpeedPerLinePerTimeInterval_d_size,
  float *numVehPerLinePerTimeInterval,
  uint numVehPerLinePerTimeInterval_d_size,
  uint offset)
  {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= numPeople) {
    //CUDA check (inside margins)
    return;
  }

  if (vehicles.active[p] == 1 && vehicles.indexPathCurr[p] != END_OF_PATH) {
    assert(vehicles.indexPathCurr[p] < indexPathVec_d_size);
    int edgeNum = indexPathVec[vehicles.indexPathCurr[p]];

    assert(edgeNum + offset < accSpeedPerLinePerTimeInterval_d_size);
    accSpeedPerLinePerTimeInterval[edgeNum + offset] += vehicles.v[p] / 3.0f;

    assert(edgeNum + offset < numVehPerLinePerTimeInterval_d_size);
    numVehPerLinePerTimeInterval[edgeNum + offset]++;
  }
}
__global__ void kernel_resetPeople(
  int numPeople,
  LC::VehicleSoA vehicles) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < numPeople) {//CUDA check (inside margins)
    vehicles.active[p] = 0;
  }
}

void b18GetSampleTrafficCUDA(std::vector<float>& accSpeedPerLinePerTimeInterval, std::vector<float>& numVehPerLinePerTimeInterval) {
  // copy back people
  size_t size = accSpeedPerLinePerTimeInterval.size() * sizeof(float);
  cudaMemcpy(accSpeedPerLinePerTimeInterval.data(), accSpeedPerLinePerTimeInterval_d, size, cudaMemcpyDeviceToHost);

  size_t sizeI = numVehPerLinePerTimeInterval.size() * sizeof(uchar);
  cudaMemcpy(numVehPerLinePerTimeInterval.data(), numVehPerLinePerTimeInterval_d, sizeI, cudaMemcpyDeviceToHost);
}

void b18ResetPeopleLanesCUDA(uint numPeople) {
  (void)numPeople;
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);
    const uint n = static_cast<uint>(vehicleStates[i].size);
    if (n > 0) {
      kernel_resetPeople << < (n + 1023) / 1024, 1024 >> > (n, vehicleStates[i]);
      gpuErrchk(cudaPeekAtLastError());
    }
    gpuErrchk(cudaMemset(&laneMap_d[i][0], -1, halfLaneMap_n[i]*sizeof(unsigned char)));
    gpuErrchk(cudaMemset(&laneMap_d[i][halfLaneMap_n[i]], -1, halfLaneMap_n[i]*sizeof(unsigned char)));
    gpuErrchk(cudaMemset(laneMapDirtyCount_d[i], 0, 2*sizeof(uint)));
  }
}
// check whether the current index is in indices
struct is_in_indices {
    int *indices;
    int size;

    is_in_indices(int *_indices, int _size) : indices(_indices), size(_size) {}

    __device__ bool operator()(const int i) {
        int left = 0;
        int right = size - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (indices[mid] == i) {
                return true;
            } else if (indices[mid] < i) {
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        return false;
    }
};
void copy_task(int i, int j, std::vector<int>& indicesToCopy,int targetLoc){
  if(indicesToCopy.empty()) return;
  std::sort(indicesToCopy.begin(), indicesToCopy.end());
  const int count = static_cast<int>(indicesToCopy.size());
  const size_t bytes = static_cast<size_t>(count) * sizeof(LC::B18TrafficVehicle);
  gpuErrchk(cudaSetDevice(i));
  int *indices_d = nullptr;
  LC::B18TrafficVehicle *output_d = nullptr;
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&indices_d), count * sizeof(int)));
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&output_d), bytes));
  gpuErrchk(cudaMemcpy(indices_d, indicesToCopy.data(), count * sizeof(int),
                       cudaMemcpyHostToDevice));
  gatherSoAVehicles<<<(count + 255) / 256, 256>>>(
      vehicleStates[i], indices_d, output_d, count);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());

  gpuErrchk(cudaSetDevice(j));
  LC::B18TrafficVehicle *target_d = nullptr;
  gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&target_d), bytes));
  gpuErrchk(cudaMemcpyPeer(target_d, j, output_d, i, bytes));
  copyAoSVehiclesToSoA<<<(count + 255) / 256, 256>>>(
      vehicleStates[j], target_d, count, targetLoc);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());
  gpuErrchk(cudaFree(target_d));

  gpuErrchk(cudaSetDevice(i));
  gpuErrchk(cudaFree(output_d));
  gpuErrchk(cudaFree(indices_d));
}
void remove_task(int i, std::vector<int>& ToRemove) {
    gpuErrchk(cudaSetDevice(i));
    if (ToRemove.empty()) return;
    assert(std::adjacent_find(ToRemove.begin(), ToRemove.end()) == ToRemove.end());
    std::sort(ToRemove.begin(), ToRemove.end());
    const int oldSize = static_cast<int>(vehicleStates[i].size);
    assert(ToRemove.back() < oldSize);
    std::vector<int> indices_from;
    std::vector<int> indices_to;
    int currentIndOfIndices = 0;
    for (int j = oldSize - 1; j >= 0; j--) {
      if (currentIndOfIndices >= (int)ToRemove.size() ||
          j < ToRemove[currentIndOfIndices]) {
        break;
      }
      if (std::find(ToRemove.begin(), ToRemove.end(), j) == ToRemove.end()) {
        indices_to.push_back(ToRemove[currentIndOfIndices]);
        indices_from.push_back(j);
        currentIndOfIndices++;
      }
    }
    if (!indices_from.empty()) {
      const int n = static_cast<int>(indices_from.size());
      int *from_d = nullptr;
      int *to_d = nullptr;
      LC::B18TrafficVehicle *stage_d = nullptr;
      gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&from_d), n * sizeof(int)));
      gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&to_d), n * sizeof(int)));
      gpuErrchk(cudaMalloc(reinterpret_cast<void **>(&stage_d),
                           n * sizeof(LC::B18TrafficVehicle)));
      gpuErrchk(cudaMemcpy(from_d, indices_from.data(), n * sizeof(int),
                           cudaMemcpyHostToDevice));
      gpuErrchk(cudaMemcpy(to_d, indices_to.data(), n * sizeof(int),
                           cudaMemcpyHostToDevice));
      gatherSoAVehicles<<<(n + 255) / 256, 256>>>(
          vehicleStates[i], from_d, stage_d, n);
      gpuErrchk(cudaPeekAtLastError());
      scatterSoAVehicles<<<(n + 255) / 256, 256>>>(
          vehicleStates[i], stage_d, to_d, n);
      gpuErrchk(cudaPeekAtLastError());
      gpuErrchk(cudaDeviceSynchronize());
      gpuErrchk(cudaFree(from_d));
      gpuErrchk(cudaFree(to_d));
      gpuErrchk(cudaFree(stage_d));
    }
    resizeVehicleSoA(vehicleStates[i],
                     static_cast<size_t>(oldSize) - ToRemove.size());
}
__global__ void updateLaneMap(uchar *laneMap, uint size, uint laneMap_d_size,
    uint *updateLaneIndex, uint *updateLaneValues,
    uint *laneMapDirtyList, uint *laneMapDirtyCount, uint laneMapDirtyCapacity) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if(index<size){
      assert(updateLaneValues[index] >= 0 && updateLaneValues[index] <= 255);
      assert(updateLaneIndex[index]<laneMap_d_size);
      laneMap[updateLaneIndex[index]] = static_cast<uint8_t>(updateLaneValues[index]);
      markLaneDirty(updateLaneIndex[index], laneMapDirtyList, laneMapDirtyCount, laneMapDirtyCapacity);
    }
    
}
void b18SimulateTrafficCUDA(float currentTime,
  uint numPeople,
  uint numIntersections_n[],
  float deltaTime,
  const parameters simParameters,
  int numBlocks,
  int threadsPerBlock,
  bool updateIntersections) {
  intersectionBench.startMeasuring();

  // Phase 1: Async double-buffer flip + lane map clear (all GPUs in parallel)
  // Using persistent per-GPU streams allows all memsets to execute concurrently.
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    uint halfIndex;
    if (readFirstMapC) {
      mapToReadShift_n[i] = 0;
      mapToWriteShift_n[i] = halfLaneMap_n[i];
      halfIndex = 1;
    } else {
      mapToReadShift_n[i] = halfLaneMap_n[i];
      mapToWriteShift_n[i] = 0;
      halfIndex = 0;
    }
    uint *dirtyList = laneMapDirty_d[i] + (size_t)halfIndex * laneMapDirtyCapacity;
    uint *dirtyCount = laneMapDirtyCount_d[i] + halfIndex;
    clearDirtyLaneMap<<<256, 256, 0, gpuStreams[i]>>>(laneMap_d[i], dirtyList, dirtyCount);
    gpuErrchk(cudaMemsetAsync(dirtyCount, 0, sizeof(uint), gpuStreams[i]));
  }
  readFirstMapC = !readFirstMapC;

  // Phase 2: Intersection signal update (launched on per-GPU streams, overlaps with memset).
  // Static traffic lights only change every kIntersectionEventSeconds, so skip the
  // whole launch between events when no UAM/vertiport edges are present.
  if (updateIntersections) {
    for (int i = 0; i < ngpus; i++) {
      cudaSetDevice(i);
      if (numIntersections_n[i] > 0) {
        kernel_intersectionOneSimulation<<<(numIntersections_n[i] + 511) / 512, 512,
                                            0, gpuStreams[i]>>>(
            numIntersections_n[i], currentTime, intersections_d[i], trafficLights_d[i],
            edgesData_d[i], laneMap_d[i], mapToReadShift_n[i]);
        gpuErrchk(cudaPeekAtLastError());
      }
    }
  }
  intersectionBench.stopMeasuring();

  peopleBench.startMeasuring();

  // Phase 3: Traffic simulation kernel on per-GPU streams (all GPUs run concurrently)
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    int numPeople_gpu = static_cast<int>(vehicleStates[i].size);
    if (numPeople_gpu == 0) continue;
    kernel_trafficSimulation<<<(numPeople_gpu + threadsPerBlock - 1) / threadsPerBlock,
                               threadsPerBlock, 0, gpuStreams[i]>>>(
        i, numPeople_gpu, currentTime, mapToReadShift_n[i], mapToWriteShift_n[i],
        vehicleStates[i], indexPathVec_d[i], indexPathVec_d_size,
        edgesData_d[i], edgesData_d_size[i], laneMap_d[i], laneMap_d_size[i],
        laneIdMapper_d[i], intersections_d[i], trafficLights_d[i],
        trafficLights_d_size[i], deltaTime, simParameters, vertexIdToPar_d[i],
        vehicleToCopy_d[i], vehicleToRemove_d[i], copyCursor_d[i],
        removeCursor_d[i], ghostLaneBuffer_d[i], ghostLaneCursor_d[i],
        laneMapDirty_d[i] + (size_t)(mapToWriteShift_n[i] == 0 ? 0 : 1) * laneMapDirtyCapacity,
        laneMapDirtyCount_d[i] + (mapToWriteShift_n[i] == 0 ? 0 : 1),
        laneMapDirtyCapacity);
    gpuErrchk(cudaPeekAtLastError());
  }

  if (ngpus == 1) {
    peopleBench.stopMeasuring();
    return;
  }

  // Barrier: wait for all simulation kernels before reading back cursors
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    gpuErrchk(cudaStreamSynchronize(gpuStreams[i]));
  }

  // Phase 4: Read back migration cursors and ghost-lane data from all GPUs
  std::vector<std::vector<int>> ToCopy(ngpus);
  std::vector<std::vector<int>> ToRemove(ngpus);
  std::vector<std::vector<int>> ghostLaneBuf(ngpus);
  std::vector<int> currentLoc(ngpus);
  int totalMigrations = 0;
  int totalLaneUpdates = 0;

  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    currentLoc[i] = static_cast<int>(vehicleStates[i].size);
    gpuErrchk(cudaMemcpy(&copyCursor[i], copyCursor_d[i], sizeof(uint), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(&removeCursor[i], removeCursor_d[i], sizeof(uint), cudaMemcpyDeviceToHost));
    gpuErrchk(cudaMemcpy(&ghostLaneCursor[i], ghostLaneCursor_d[i], sizeof(uint), cudaMemcpyDeviceToHost));

    if (copyCursor[i] > 0) {
      ToCopy[i].resize(copyCursor[i]);
      gpuErrchk(cudaMemcpy(ToCopy[i].data(), vehicleToCopy_d[i],
                            copyCursor[i] * sizeof(uint), cudaMemcpyDeviceToHost));
    }
    if (removeCursor[i] > 0) {
      ToRemove[i].resize(removeCursor[i]);
      gpuErrchk(cudaMemcpy(ToRemove[i].data(), vehicleToRemove_d[i],
                            removeCursor[i] * sizeof(uint), cudaMemcpyDeviceToHost));
    }
    if (ghostLaneCursor[i] > 0) {
      ghostLaneBuf[i].resize(ghostLaneCursor[i]);
      gpuErrchk(cudaMemcpy(ghostLaneBuf[i].data(), ghostLaneBuffer_d[i],
                            ghostLaneCursor[i] * sizeof(uint), cudaMemcpyDeviceToHost));
    }
    totalMigrations += copyCursor[i] / 2 + removeCursor[i];
    totalLaneUpdates += ghostLaneCursor[i] / 4;
  }

  // Phase 5: Apply ghost-zone lane updates across partitions
  if (totalLaneUpdates > 0) {
    std::vector<std::vector<int>> laneUpdateIdx(ngpus);
    std::vector<std::vector<int>> laneUpdateVal(ngpus);

    for (int i = 0; i < ngpus; i++) {
      for (int j = 0; j < (int)ghostLaneCursor[i]; j += 4) {
        int targetGpu = ghostLaneBuf[i][j];
        int laneOffset = ghostLaneBuf[i][j + 1];
        uint globalEdge = ghostLaneBuf[i][j + 2];
        int value = ghostLaneBuf[i][j + 3];
        int targetPos = laneOffset + laneIdMapper[targetGpu][globalEdge] * kMaxMapWidthM
                        + mapToWriteShift_n[targetGpu];
        laneUpdateIdx[targetGpu].push_back(targetPos);
        laneUpdateVal[targetGpu].push_back(value);
      }
    }

    for (int i = 0; i < ngpus; i++) {
      uint updateSize = laneUpdateIdx[i].size();
      if (updateSize == 0) continue;
      cudaSetDevice(i);
      gpuErrchk(cudaMemcpy(laneToUpdateIndex_d[i], laneUpdateIdx[i].data(),
                            updateSize * sizeof(uint), cudaMemcpyHostToDevice));
      gpuErrchk(cudaMemcpy(laneToUpdateValues_d[i], laneUpdateVal[i].data(),
                            updateSize * sizeof(uint), cudaMemcpyHostToDevice));
      uint halfIndex = (mapToWriteShift_n[i] == 0) ? 0 : 1;
      updateLaneMap<<<(updateSize + threadsPerBlock - 1) / threadsPerBlock, threadsPerBlock>>>(
          laneMap_d[i], updateSize, laneMap_d_size[i],
          laneToUpdateIndex_d[i], laneToUpdateValues_d[i],
          laneMapDirty_d[i] + (size_t)halfIndex * laneMapDirtyCapacity,
          laneMapDirtyCount_d[i] + halfIndex,
          laneMapDirtyCapacity);
      gpuErrchk(cudaPeekAtLastError());
    }
  }

  // Phase 6: Vehicle migration across GPU partitions
  if (totalMigrations > 0) {
    // Build per-pair copy lists: indicesToCopy[src * ngpus + dst]
    std::vector<std::vector<int>> indicesToCopy(ngpus * ngpus);
    std::vector<int> targetLoc(ngpus * ngpus, -1);

    for (int i = 0; i < ngpus; i++) {
      for (int j = 0; j < ngpus; j++) {
        if (i == j) continue;
        targetLoc[i * ngpus + j] = currentLoc[j];
        for (int k = 0; k < (int)copyCursor[i]; k += 2) {
          if (ToCopy[i][k + 1] == j) {
            indicesToCopy[i * ngpus + j].push_back(ToCopy[i][k]);
          }
        }
        currentLoc[j] += indicesToCopy[i * ngpus + j].size();
      }
    }

    // Resize destination vectors to accommodate incoming vehicles
    for (int i = 0; i < ngpus; i++) {
      cudaSetDevice(i);
      resizeVehicleSoA(vehicleStates[i], currentLoc[i]);
    }

    // Perform cross-GPU copies in parallel (one thread per src-dst pair)
    std::vector<std::thread> copyThreads;
    for (int i = 0; i < ngpus; i++) {
      for (int j = 0; j < ngpus; j++) {
        if (i == j) continue;
        if (indicesToCopy[i * ngpus + j].empty()) continue;
        copyThreads.emplace_back(copy_task, i, j,
            std::ref(indicesToCopy[i * ngpus + j]), targetLoc[i * ngpus + j]);
      }
    }
    for (auto &t : copyThreads) t.join();

    // Remove migrated-out vehicles from their source GPUs
    std::vector<std::thread> removeThreads;
    for (int i = 0; i < ngpus; i++) {
      if (!ToRemove[i].empty()) {
        removeThreads.emplace_back(remove_task, i, std::ref(ToRemove[i]));
      }
    }
    for (auto &t : removeThreads) t.join();
  }

  // Phase 7: Reset device-side cursors for next time step
  for (int i = 0; i < ngpus; i++) {
    cudaSetDevice(i);
    gpuErrchk(cudaMemset(copyCursor_d[i], 0, sizeof(uint)));
    gpuErrchk(cudaMemset(removeCursor_d[i], 0, sizeof(uint)));
    gpuErrchk(cudaMemset(ghostLaneCursor_d[i], 0, sizeof(uint)));
  }

  peopleBench.stopMeasuring();
}
