#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef ALIGNMENT
  #define ALIGNMENT 16
#endif
#define ALIGN_OFFSET(offset, align) ((offset + (align - 1)) & (~(align - 1)))
#define LEN(x) (sizeof(x)/sizeof(x[0]))

//=====================
// 
//  Arena
// 
//=====================

typedef struct {
  void *base;
  size_t offset;
  size_t capacity;
} Arena;

Arena arena_init(size_t capacity){
  Arena a = {0};
  a.base = malloc(capacity);
  a.capacity = capacity;
  return a;
}

void arena_destroy(Arena *a){
  free(a->base);
}

void *arena_alloc(Arena *a, size_t size){
  a->offset = ALIGN_OFFSET(a->offset, ALIGNMENT);
  if(a->offset + size > a->capacity){
    fprintf(stderr, "Could not allocate memory\n");
    return NULL;
  }
  void *addr  = (char*)a->base + a->offset;
  a->offset += size;
  return addr;
}

size_t arena_save(Arena *a){
  return a->offset;
}

void arena_restore(Arena *a, size_t offset){
  a->offset = offset;
}

//=====================
// 
//  PINN
// 
//=====================

typedef struct {
  int inputs;
  int outputs;

  // Pointers to layer weight offsets
  float * d_W;
  float * d_b;

  // Memory for this layer's forward and backward passes
  float *d_Z;  // Z = Wx + b
  float *d_A;  // A = activation(Z)

  // Gradients for backprop
  float *d_dZ;
  float *d_dA;

} Layer;

typedef struct {
  int num_layers;
  int total_params;  // All weights and biases across all layers
  int batch_size;

  // Memory pools (all parameters, flattened)
  float *d_params;
  float *d_grads;

  // Adam optimizer-specific parameters
  float *d_m;
  float *d_v;

  // Topology
  Layer *layers; // This stays on the host

} PINN;

/**
 * Uniformly samples a number from [-limit, limit]
 */
float rand_uniform_symmetric(float limit){
  float r = ((float)rand() / RAND_MAX); // Between 0 and 1

  return r * 2.0f * limit - limit;
}


void init_network(Arena *a, PINN *nn, int *num_neurons, int num_layers, int batch_size){
  nn->num_layers   = num_layers;
  nn->batch_size   = batch_size;
  nn->total_params = 0;

  int total_activations = 0;
  for(size_t i = 0; i < nn->num_layers; i++){
    int inputs = num_neurons[i];
    int outputs = num_neurons[i+1];

    int num_weights   =  inputs * outputs;
    int num_biases    =  outputs;
    nn->total_params  += num_weights + num_biases;
    total_activations += outputs * batch_size;
  }

  // Allocate memory pools on the GPU

    // --> Parameters and Adam

  cudaMalloc(&nn->d_params, nn->total_params * sizeof(float));
  cudaMalloc(&nn->d_grads,  nn->total_params * sizeof(float));
  cudaMalloc(&nn->d_m,      nn->total_params * sizeof(float));
  cudaMalloc(&nn->d_v,      nn->total_params * sizeof(float));

    // --> Forward/backward passes

  float *d_Z, *d_A, *d_dZ, *d_dA;
  cudaMalloc(&d_Z,  total_activations * sizeof(float));
  cudaMalloc(&d_A,  total_activations * sizeof(float));
  cudaMalloc(&d_dZ, total_activations * sizeof(float));
  cudaMalloc(&d_dA, total_activations * sizeof(float));

  // Zeroing gradients and Adam parameters

  cudaMemset(nn->d_grads, 0, nn->total_params * sizeof(float));
  cudaMemset(nn->d_m,     0, nn->total_params * sizeof(float));
  cudaMemset(nn->d_v,     0, nn->total_params * sizeof(float));

  // Allocating Layers (in host)

  nn->layers = (Layer*) arena_alloc(a, num_layers * sizeof(Layer));
  float *temp_params = (float*) malloc(nn->total_params * sizeof(float));

  int current_param = 0;
  int current_act = 0;
  for(size_t i = 0; i < num_layers; i++){
    Layer *layer = &nn->layers[i];

    int inputs      = num_neurons[i];
    int outputs     = num_neurons[i+1];
    layer->inputs   = inputs;
    layer->outputs  = outputs;

    int num_weights = inputs * outputs;
    int num_biases  = outputs;

    // Parameter offsets
    layer->d_W      = nn->d_params + current_param;
    layer->d_b      = nn->d_params + current_param + num_weights;

    // Activation offsets
    layer->d_Z  = d_Z  + current_act;
    layer->d_A  = d_A  + current_act;
    layer->d_dZ = d_dZ + current_act;
    layer->d_dA = d_dA + current_act;

    // Xavier initialization

    float limit = sqrtf(6.0f / ((float) inputs + outputs));
    for(size_t i = 0; i < num_weights; i++){
      temp_params[current_param + i] = rand_uniform_symmetric(limit);
    }
    for(size_t i = 0; i < num_biases; i++){
      temp_params[current_param + num_weights + i] = 0.0f;
    }

    current_param += num_weights + num_biases;
    current_act   += outputs * batch_size;
  }

  cudaMemcpy(nn->d_params, temp_params, nn->total_params * sizeof(float), cudaMemcpyHostToDevice);
  free(temp_params);
}

//=====================
// 
//  MLP
// 
//=====================

__global__ void dense_forward(float *W,
    float *X,
    float *b,
    float *Z,
    int inputs,
    int outputs,
    int batch_size){

  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  // Z = W * x + b
  // Shape(W) = (outputs, inputs)
  // Shape(X) = (inputs, batch_size)
  if(row < outputs && col < batch_size){
    float dot = 0.0f;
    for(size_t k = 0; k < inputs; k++){
      float w = W[row * inputs + k];
      float x = X[k * batch_size + col];
      dot += w * x;
    }
    dot += b[row];
    Z[row * batch_size + col] = dot;
  }
}

__global__ void tanh_forward(
    float *Z,
    float *A,
    int N){

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < N){
    A[idx] = tanhf(Z[idx]);
  }
}

void apply_dense_forward(Layer *layer, float *d_X, int batch_size){
  dim3 block(16,16);
  dim3 grid(
      (batch_size + block.x - 1) / block.x,
      (layer->outputs + block.y - 1) / block.y
      );
  dense_forward<<<grid, block>>>(layer->d_W,
      d_X,
      layer->d_b,
      layer->d_Z,
      layer->inputs,
      layer->outputs,
      batch_size);
  cudaDeviceSynchronize();
}

void apply_tanh_forward(Layer *layer, int batch_size){
  int N = layer->outputs * batch_size;
  int threads = 256;
  int blocks = (N + threads - 1) / threads;
  tanh_forward<<<blocks, threads>>>(layer->d_Z, layer->d_A, N);
  cudaDeviceSynchronize();
}



int main() {

  Arena a = arena_init(1024 * 1024); // 1MB

  PINN nn; 

  // Topology
  int num_neurons[4] = {1, 32, 32, 2};
  int batch_size = 32;
  init_network(&a, &nn, num_neurons, LEN(num_neurons), batch_size);

  // ==========================================
  //   Throwaway Test: Forward Pass Layer 0
  // ==========================================

  // 1. Create dummy input data on host (e.g., z-coordinates from 0.0 to 3.1)
  float h_X[32]; 
  for(int i = 0; i < batch_size; i++){
    h_X[i] = (float)i / 10.0f; 
  }

  // 2. Allocate and copy input to device
  // Layer 0 inputs = 1. So total size is (1 * batch_size)
  float *d_X;
  cudaMalloc((void**)&d_X, batch_size * sizeof(float)); 
  cudaMemcpy(d_X, h_X, batch_size * sizeof(float), cudaMemcpyHostToDevice);

  // 3. Run the forward pass for the FIRST layer
  printf("Launching CUDA kernel...\n");
  apply_dense_forward(&nn.layers[0], d_X, batch_size);
  apply_tanh_forward(&nn.layers[0], batch_size);

  // 4. Fetch the results (Z) back to host
  // Layer 0 has 32 outputs. Z shape is (outputs, batch_size) -> 32 * 32 = 1024 floats
  int z_size = nn.layers[0].outputs * batch_size;
  float *h_Z = (float*)malloc(z_size * sizeof(float));
  cudaMemcpy(h_Z, nn.layers[0].d_Z, z_size * sizeof(float), cudaMemcpyDeviceToHost);

  // 5. Print a few values to prove it worked
  // Remember: h_Z is stored as row-major Z[row * batch_size + col]
  printf("Success! Here is pre-activation Z for the first 3 neurons at z=0.0 (col 0):\n");
  for(int row = 0; row < 3; row++) {
    printf("Neuron %d: %f\n", row, h_Z[row * batch_size + 0]); 
  }

  printf("\nAnd at z=3.1 (col 31):\n");
  for(int row = 0; row < 3; row++) {
    printf("Neuron %d: %f\n", row, h_Z[row * batch_size + 31]); 
  }

  // Cleanup
  free(h_Z);
  cudaFree(d_X);
  arena_destroy(&a);

  return 0;
}
