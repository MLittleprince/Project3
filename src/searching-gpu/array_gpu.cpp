//
// Created by Mengkang Li on 2025/10/27.
//
// Parallel Binary Search for Data Array on GPU
//

#include <iostream>
#include <vector>
#include "../utils.hpp"

// Batch size for cache optimization
constexpr int BATCH_SIZE = 16;

// Binary Search - finds the FIRST occurrence using std::lower_bound logic
// This version eliminates branch divergence using branchless programming
#pragma acc routine seq
void binarySearch(const int* vec, int size, int bits, const int* targets, int i, int* results) {
    // Process a batch of searches to improve cache locality
    #pragma unroll 4
    for (int batch_idx = 0; batch_idx < BATCH_SIZE; batch_idx++) {
        int target_idx = i + batch_idx;
        if (target_idx >= size) continue;
        
        register int target = targets[target_idx];
        register int left = 0;
        register int right = size;
        
        // Binary search using std::lower_bound logic
        // Find the first position where vec[pos] >= target
        // Iterate for exactly 'bits' times to avoid branch divergence
        #pragma unroll 8
        for (int bit = 0; bit < bits + 1; bit++) {
            register int mid = (left + right) >> 1;
            
            // Branchless: if (vec[mid] < target) left = mid + 1; else right = mid;
            int condition = (mid < size) && (vec[mid] < target);
            int new_left = mid + 1;
            int new_right = mid;
            
            left = condition * new_left + (1 - condition) * left;
            right = condition * right + (1 - condition) * new_right;
        }
        
        // left now points to the first element >= target
        // Check if it's actually equal to target
        int result = -1;
        if (left < size && vec[left] == target) {
            result = left;
        }
        
        results[target_idx] = result;
    }
}

std::vector<int> binarySearchArray(const std::vector<int>& vec, 
                                    const std::vector<int>& search_targets) {
    int n = vec.size();
    int nbits = 31 - __builtin_clz(n); // Calculate log2(n) for fixed iterations
    int search_size = search_targets.size();
    std::vector<int> results(search_size, -1);
    
    // Get raw pointers for GPU
    const int* vec_ptr = vec.data();
    const int* targets_ptr = search_targets.data();
    int* results_ptr = results.data();
    
    // Calculate number of batches
    int num_batches = (search_size + BATCH_SIZE - 1) / BATCH_SIZE;
    
    // Copy data to GPU and perform parallel search
    #pragma acc data copyin(vec_ptr[0:n], targets_ptr[0:search_size]) \
                     copyout(results_ptr[0:search_size])
    {
        // Use parallel loop for GPU execution
        #pragma acc parallel loop
        for (int gang_id = 0; gang_id < num_batches; gang_id++) {
            int batch_start = gang_id * BATCH_SIZE;
            
            // Only process if within bounds
            if (batch_start < search_size) {
                binarySearch(vec_ptr, n, nbits, targets_ptr, batch_start, results_ptr);
            }
        }
    }
    
    return results;
}

int main(int argc, char** argv) {
    // Verify input argument format
    if (argc != 2) {
        throw std::invalid_argument(
            "Invalid argument, should be: ./executable vector_size\n"
            );
    }
    const int size = atoi(argv[1]);
    
    std::vector<int> vec = createUniformVec(size);
    std::sort(vec.begin(), vec.end());
    
    const int search_size = size / 10;
    std::vector<int> search_targets(search_size);
    
    std::mt19937 gen(CSC4005_SEED);
    std::uniform_int_distribution<> dis(0, size - 1);
    
    for (int i = 0; i < search_size; i++) {
        int idx = dis(gen);
        search_targets[i] = vec[idx];
    }
    std::sort(search_targets.begin(), search_targets.end());
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<int> results = binarySearchArray(vec, search_targets);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);
    
    std::cout << "Parallel Array Binary Search Complete!" << std::endl;
    std::cout << "Execution Time: " << elapsed_time.count() << " milliseconds"
              << std::endl;
    
    checkSearchResult(vec, search_targets, results);
    
    return 0;
}