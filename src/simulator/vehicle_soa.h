#ifndef LPSIM_VEHICLE_SOA_H
#define LPSIM_VEHICLE_SOA_H

#include <cstddef>

namespace LC {

struct VehicleSoA {
  int *id;
  unsigned int *init_intersection;
  unsigned int *end_intersection;
  unsigned int *window_flag;
  float *time_departure;
  float *dist_traveled;
  float *last_time_simulated;

  unsigned short *active;
  unsigned short *numOfLaneInEdge;

  float *posInLaneM;

  unsigned short *edgeNumLanes;
  unsigned int *edgeNextInters;
  float *length;
  float *maxSpeedMperSec;

  unsigned short *nextEdgeNumLanes;
  unsigned short *nextEdgeNextInters;
  float *nextEdgeLength;
  float *nextEdgemaxSpeedMperSec;

  float (*travel_time)[64];

  unsigned int *indexPathInit;
  unsigned int *indexPathCurr;
  unsigned int *path_length_cpu;
  unsigned int *path_length_gpu;

  unsigned int *currentEdge;
  unsigned int *nextEdge;
  unsigned int *prevEdge;
  unsigned int *curEdge;
  float *start_time_on_prev_edge;
  float *end_time_on_prev_edge;
  float *manual_v;

  unsigned short *num_steps;
  unsigned int *color;
  float *co;
  float *gas;

  float *v;
  float *a;
  float *b;
  float *T;
  float *cum_v;

  unsigned short *LC_initOKLanes;
  unsigned short *LC_endOKLanes;
  unsigned short *LC_stateofLaneChanging;

  int *isInIntersection;

  size_t size;
  size_t capacity;
};

}

#endif
