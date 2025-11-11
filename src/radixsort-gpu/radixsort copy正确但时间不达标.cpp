//
// Created by Lyu You on 2024/10/16
// Email: 121090404@link.cuhk.edu.cn
//
// Sequential Radix Sort
//

#include <openacc.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include "../utils.hpp"


#define BASE 512
#define BASE_BITS 8
#define BLOCK_SIZE 256
#define NUM_BLOCKS 1024

void radixSort(std::vector<int> &vec) {
    int n = vec.size();
    int *data = vec.data();
    int *temp = new int[n];
    
    // 块级别的直方图: [block_id * BASE + digit]
    int *block_histograms = new int[NUM_BLOCKS * BASE];
    // 每个块的扫描结果
    int *block_scans = new int[NUM_BLOCKS * BASE];

#pragma acc data copy(data[0:n]) create(temp[0:n], block_histograms[0:NUM_BLOCKS*BASE], block_scans[0:NUM_BLOCKS*BASE])
    {
        for (int shift = 0; shift < 32; shift += BASE_BITS) {
            
            // === Phase 1: Local Histogram ===
            // 每个block计算自己范围内的histogram
#pragma acc parallel loop gang
            for (int bid = 0; bid < NUM_BLOCKS; bid++) {
                // 初始化该块的histogram
                for (int d = 0; d < BASE; d++) {
                    block_histograms[bid * BASE + d] = 0;
                }
                
                // 计算范围
                int block_start = bid * BLOCK_SIZE;
                int block_end = (bid + 1) * BLOCK_SIZE;
                if (block_end > n) block_end = n;
                
                // 统计histogram
                for (int i = block_start; i < block_end; i++) {
                    int digit = (data[i] >> shift) & (BASE - 1);
                    block_histograms[bid * BASE + digit]++;
                }
            }
            
            // === Phase 2: Global Scan ===
            // 在CPU上执行（更简单且高效）
#pragma acc update self(block_histograms[0:NUM_BLOCKS*BASE])
            
            // 对每个digit，扫描所有block的计数
            for (int digit = 0; digit < BASE; digit++) {
                int sum = 0;
                for (int bid = 0; bid < NUM_BLOCKS; bid++) {
                    block_scans[bid * BASE + digit] = sum;
                    sum += block_histograms[bid * BASE + digit];
                }
            }
            
#pragma acc update device(block_scans[0:NUM_BLOCKS*BASE])
            
            // === Phase 3: Local Scatter ===
            // 每个block scatter自己的元素
#pragma acc parallel loop gang
            for (int bid = 0; bid < NUM_BLOCKS; bid++) {
                int block_start = bid * BLOCK_SIZE;
                int block_end = (bid + 1) * BLOCK_SIZE;
                if (block_end > n) block_end = n;
                
                // 局部偏移量（该block内每个digit的写入位置）
                int local_offsets[BASE];
                for (int d = 0; d < BASE; d++) {
                    local_offsets[d] = block_scans[bid * BASE + d];
                }
                
                // Scatter
                for (int i = block_start; i < block_end; i++) {
                    int value = data[i];
                    int digit = (value >> shift) & (BASE - 1);
                    int pos = local_offsets[digit]++;
                    temp[pos] = value;
                }
            }
            
            // === Phase 4: Copy Back ===
#pragma acc parallel loop gang vector
            for (int i = 0; i < n; i++) {
                data[i] = temp[i];
            }
        }
    }

    delete[] temp;
    delete[] block_histograms;
    delete[] block_scans;
}

int main(int argc, char** argv) {
    // Verify input argument format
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