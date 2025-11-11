//
// Created by Lyu You on 2024/10/16
// Email: 121090404@link.cuhk.edu.cn
//
// GPU Radix Sort with Onesweep Algorithm
//

#include <openacc.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include "../utils.hpp"

#define BASE 256
#define BASE_BITS 8
#define NUM_GANGS 1024

void radixSort(std::vector<int> &vec) {
    int n = vec.size();
    int *data = vec.data();
    int *output = new int[n];
    
    // 全局直方图和 digit 起始位置
    int *global_hist = new int[BASE];
    int *digit_starts = new int[BASE];

#pragma acc data copy(data[0:n]) create(output[0:n], global_hist[0:BASE], digit_starts[0:BASE])
    {
        for (int shift = 0; shift < 32; shift += BASE_BITS) {
            
            // ========== 步骤 1：Global Histogram ==========
#pragma acc parallel loop
            for (int i = 0; i < BASE; i++)
                global_hist[i] = 0;

#pragma acc parallel loop gang
            for (int gang = 0; gang < NUM_GANGS; gang++) {
                int local_hist[BASE];
                
                for (int i = 0; i < BASE; i++) {
                    local_hist[i] = 0;
                }
                
                int chunk_size = (n + NUM_GANGS - 1) / NUM_GANGS;
                int gang_start = gang * chunk_size;
                int gang_end = (gang_start + chunk_size < n) ? (gang_start + chunk_size) : n;
                
                for (int i = gang_start; i < gang_end; i++) {
                    int digit = (data[i] >> shift) & (BASE - 1);
                    local_hist[digit]++;
                }
                
                for (int i = 0; i < BASE; i++) {
#pragma acc atomic update
                    global_hist[i] += local_hist[i];
                }
            }

            // ========== 步骤 2：Exclusive Prefix Sum ==========
#pragma acc update self(global_hist[0:BASE])
            
            digit_starts[0] = 0;
            for (int i = 1; i < BASE; i++) {
                digit_starts[i] = digit_starts[i-1] + global_hist[i-1];
            }
            
#pragma acc update device(digit_starts[0:BASE])

            // ========== 步骤 3：Onesweep Scatter ==========
#pragma acc parallel loop gang
            for (int gang = 0; gang < NUM_GANGS; gang++) {
                int chunk_size = (n + NUM_GANGS - 1) / NUM_GANGS;
                int gang_start = gang * chunk_size;
                int gang_end = (gang_start + chunk_size < n) ? (gang_start + chunk_size) : n;
                
                int local_hist[BASE];
                for (int i = 0; i < BASE; i++) {
                    local_hist[i] = 0;
                }
                
                // 第一遍：统计局部频次
                for (int i = gang_start; i < gang_end; i++) {
                    int digit = (data[i] >> shift) & (BASE - 1);
                    local_hist[digit]++;
                }
                
                // 原子获取全局偏移
                int local_offsets[BASE];
                for (int d = 0; d < BASE; d++) {
                    if (local_hist[d] > 0) {
#pragma acc atomic capture
                        {
                            local_offsets[d] = digit_starts[d];
                            digit_starts[d] += local_hist[d];
                        }
                    }
                }
                
                // 重置计数器
                for (int i = 0; i < BASE; i++) {
                    local_hist[i] = 0;
                }
                
                // 第二遍：Scatter
                for (int i = gang_start; i < gang_end; i++) {
                    int value = data[i];
                    int digit = (value >> shift) & (BASE - 1);
                    int pos = local_offsets[digit] + local_hist[digit];
                    local_hist[digit]++;
                    output[pos] = value;
                }
            }

            // ========== 步骤 4：拷贝回原数组 ==========
#pragma acc parallel loop
            for (int i = 0; i < n; i++)
                data[i] = output[i];
        }
    }

    delete[] output;
    delete[] global_hist;
    delete[] digit_starts;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable vector_size\n"
            );
    }

    const int size = atoi(argv[1]);
    const int seed = 4005;

    std::vector<int> vec = createUniformVec(size, seed);
    std::vector<int> vec_clone = vec;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    radixSort(vec);
    auto end_time = std::chrono::high_resolution_clock::now();
    
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Radix Sort Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSortResult(vec_clone, vec);
    return 0;
}